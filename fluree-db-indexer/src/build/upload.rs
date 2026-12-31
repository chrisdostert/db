//! CAS upload primitives and index artifact upload.
//!
//! Contains low-level helpers for writing content to a `ContentStore`
//! (`upload_dict_blob`, `upload_dict_file`), [`Uploads`], which writes many side
//! by side, and `upload_indexes_to_cas` for index branches and leaves.

use std::collections::VecDeque;

use futures::future::BoxFuture;
use futures::stream::{FuturesOrdered, StreamExt};

use fluree_db_binary_index::RunSortOrder;
use fluree_db_core::tracking::Tracker;
use fluree_db_core::{ContentId, ContentKind, ContentStore, GraphId};

use crate::error::{IndexerError, Result};
use crate::fuel::charge_extra_leaflets;

use super::types::UploadedIndexes;

/// The most bytes [`Uploads`] holds in flight, or one artifact larger than it.
const UPLOAD_BYTES: usize = 32 * 1024 * 1024;

/// The most artifacts [`Uploads`] has in flight.
const UPLOAD_WIDTH: usize = 64;

/// Writes going to storage side by side, their results in the order they were
/// pushed. An index of any size has dozens of small artifacts, and one after
/// another each waits a round trip; bounding the bytes in flight lets those go
/// together without holding many large ones in memory.
///
/// Artifacts are content-addressed and nothing reads them before the root that
/// names them is written, so the order they land in does not matter.
pub(crate) struct Uploads<'a, T> {
    flying: FuturesOrdered<BoxFuture<'a, Result<T>>>,
    sizes: VecDeque<usize>,
    bytes: usize,
    done: Vec<T>,
}

impl<'a, T: Send + 'a> Uploads<'a, T> {
    pub(crate) fn new() -> Self {
        Self {
            flying: FuturesOrdered::new(),
            sizes: VecDeque::new(),
            bytes: 0,
            done: Vec::new(),
        }
    }

    /// Start `upload`, of `bytes`, once there is room for it.
    pub(crate) async fn push(
        &mut self,
        bytes: usize,
        upload: impl std::future::Future<Output = Result<T>> + Send + 'a,
    ) -> Result<()> {
        while !self.flying.is_empty()
            && (self.bytes + bytes > UPLOAD_BYTES || self.flying.len() >= UPLOAD_WIDTH)
        {
            self.next().await?;
        }
        self.bytes += bytes;
        self.sizes.push_back(bytes);
        self.flying.push_back(Box::pin(upload));
        Ok(())
    }

    async fn next(&mut self) -> Result<()> {
        if let Some(uploaded) = self.flying.next().await {
            self.bytes -= self.sizes.pop_front().unwrap_or(0);
            self.done.push(uploaded?);
        }
        Ok(())
    }

    /// Every upload's result, in the order pushed.
    pub(crate) async fn finish(mut self) -> Result<Vec<T>> {
        while !self.flying.is_empty() {
            self.next().await?;
        }
        Ok(self.done)
    }
}

impl<'a> Uploads<'a, ContentId> {
    /// Write `bytes` as `kind`.
    pub(crate) async fn put(
        &mut self,
        cs: &'a dyn ContentStore,
        kind: ContentKind,
        bytes: Vec<u8>,
    ) -> Result<()> {
        self.push(bytes.len(), async move {
            cs.put(kind, &bytes)
                .await
                .map_err(|e| IndexerError::StorageWrite(e.to_string()))
        })
        .await
    }
}

/// Write the artifact built at `path` under its own `cid`.
async fn upload_file(cs: &dyn ContentStore, cid: &ContentId, path: &std::path::Path) -> Result<()> {
    let bytes = tokio::fs::read(path)
        .await
        .map_err(|e| IndexerError::StorageRead(format!("read {}: {}", path.display(), e)))?;
    cs.put_with_id(cid, &bytes)
        .await
        .map_err(|e| IndexerError::StorageWrite(e.to_string()))
}

/// The size of the artifact at `path`.
async fn file_len(path: &std::path::Path) -> Result<usize> {
    let meta = tokio::fs::metadata(path)
        .await
        .map_err(|e| IndexerError::StorageRead(format!("stat {}: {}", path.display(), e)))?;
    Ok(meta.len() as usize)
}

/// Upload a single dict blob (already in memory) to the content store and return its CID.
///
/// The base per-write fuel is charged by [`crate::fuel::MeteredContentStore`]
/// when `cs` is the metered wrapper; this helper does not need a tracker.
pub(crate) async fn upload_dict_blob(
    cs: &dyn ContentStore,
    dict: fluree_db_core::DictKind,
    bytes: &[u8],
    msg: &'static str,
) -> Result<ContentId> {
    let kind = ContentKind::DictBlob { dict };
    let cid = cs
        .put(kind, bytes)
        .await
        .map_err(|e| IndexerError::StorageWrite(e.to_string()))?;
    tracing::debug!(cid = %cid, bytes = bytes.len(), "{msg}");
    Ok(cid)
}

/// Upload `chunks` of `p_id`'s NumBig arena, in handle order.
pub(crate) async fn upload_numbig_chunks(
    cs: &dyn ContentStore,
    p_id: u32,
    chunks: &[fluree_db_binary_index::arena::numbig::NumBigChunk],
    msg: &'static str,
) -> Result<Vec<fluree_db_binary_index::NumBigChunkRef>> {
    let mut refs = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        let cid = upload_dict_blob(
            cs,
            fluree_db_core::DictKind::NumBig { p_id },
            &chunk.bytes,
            msg,
        )
        .await?;
        refs.push(fluree_db_binary_index::NumBigChunkRef {
            cid,
            entries: chunk.entries,
        });
    }
    Ok(refs)
}

/// Read a dict artifact file from disk and upload it to the content store.
pub(crate) async fn upload_dict_file(
    cs: &dyn ContentStore,
    path: &std::path::Path,
    dict: fluree_db_core::DictKind,
    msg: &'static str,
) -> Result<ContentId> {
    let bytes = tokio::fs::read(path)
        .await
        .map_err(|e| IndexerError::StorageRead(format!("read {}: {}", path.display(), e)))?;
    let cid = upload_dict_blob(cs, dict, &bytes, msg).await?;
    tracing::debug!(path = %path.display(), "dict artifact source path");
    Ok(cid)
}

/// Upload index artifacts (FLI3 leaves, FHS1 sidecars, FBR3 branches) to the content store.
///
/// Default graph (g_id=0) collects inline `LeafEntry` for root embedding.
/// Named graphs upload branch manifests and return branch CIDs.
///
/// The base per-write fuel for every CAS write is charged by
/// [`crate::fuel::MeteredContentStore`] when `cs` is the metered wrapper.
/// The `tracker` param is used here only for the additional per-leaflet
/// charge on FLI3 leaf writes (passthrough leaflets are not charged because
/// no zstd encoding work was performed).
pub(crate) async fn upload_indexes_to_cas(
    cs: &dyn ContentStore,
    tracker: &Tracker,
    build_result: &crate::BuildResult,
) -> Result<UploadedIndexes> {
    use fluree_db_binary_index::format::branch::LeafEntry;
    use fluree_db_binary_index::format::index_root::NamedGraphRouting;
    use std::collections::BTreeMap;

    let mut default_orders: Vec<(RunSortOrder, Vec<LeafEntry>)> = Vec::new();
    let mut named_map: BTreeMap<GraphId, Vec<(RunSortOrder, ContentId)>> = BTreeMap::new();
    let mut pool_orders: Vec<(RunSortOrder, ContentId)> = Vec::new();
    let mut pool_members: Vec<fluree_db_binary_index::PoolMember> = Vec::new();

    let mut uploads = Uploads::new();

    for (order, order_result) in &build_result.order_results {
        for graph in &order_result.graphs {
            let g_id = graph.g_id;
            let is_default_graph = g_id == 0 && !order.is_pooled();

            // Upload leaf blobs + sidecar blobs.
            for leaf_info in &graph.leaf_infos {
                // Guard: sidecar_cid and sidecar_path must agree.
                match (&leaf_info.sidecar_cid, &leaf_info.sidecar_path) {
                    (Some(_), None) => {
                        return Err(IndexerError::StorageWrite(
                            "leaf has sidecar_cid but no sidecar_path".into(),
                        ));
                    }
                    (None, Some(_)) => {
                        return Err(IndexerError::StorageWrite(
                            "leaf has sidecar_path but no sidecar_cid".into(),
                        ));
                    }
                    _ => {}
                }

                // A leaf's sidecar first, then the leaf that references it.
                let sidecar = leaf_info
                    .sidecar_cid
                    .as_ref()
                    .zip(leaf_info.sidecar_path.as_ref());
                let mut bytes = file_len(&leaf_info.leaf_path).await?;
                if let Some((_, path)) = sidecar {
                    bytes += file_len(path).await?;
                }
                uploads
                    .push(bytes, async move {
                        if let Some((cid, path)) = sidecar {
                            upload_file(cs, cid, path).await?;
                        }
                        upload_file(cs, &leaf_info.leaf_cid, &leaf_info.leaf_path).await
                    })
                    .await?;
                charge_extra_leaflets(tracker, leaf_info.re_encoded_leaflet_count)?;
            }

            // Upload branch manifest for named graphs.
            let uploaded_branch_cid = if !is_default_graph {
                uploads
                    .push(
                        file_len(&graph.branch_path).await?,
                        upload_file(cs, &graph.branch_cid, &graph.branch_path),
                    )
                    .await?;
                Some(graph.branch_cid.clone())
            } else {
                None
            };

            if is_default_graph {
                default_orders.push((*order, graph.leaf_entries.clone()));
            } else if order.is_pooled() {
                let branch_cid = uploaded_branch_cid.expect("pooled tree must have branch CID");
                pool_orders.push((*order, branch_cid));
                pool_members.extend_from_slice(&graph.pool_members);
            } else {
                let branch_cid = uploaded_branch_cid.expect("named graph must have branch CID");
                named_map
                    .entry(g_id)
                    .or_default()
                    .push((*order, branch_cid));
            }
        }
    }

    uploads.finish().await?;

    let named_graphs: Vec<NamedGraphRouting> = named_map
        .into_iter()
        .map(|(g_id, orders)| NamedGraphRouting { g_id, orders })
        .collect();

    Ok(UploadedIndexes {
        default_graph_orders: default_orders,
        named_graphs,
        pool_orders,
        pool_members,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    /// Push `sizes`, each upload taking a round trip, the earlier ones longer;
    /// give back the results and the most uploads and bytes ever in flight.
    async fn upload(sizes: &[usize]) -> (Vec<usize>, usize, usize) {
        let (count, bytes) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let (most, most_bytes) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let (count, bytes, most_seen, most_bytes_seen) = (&count, &bytes, &most, &most_bytes);
        let mut uploads = Uploads::new();
        for (i, &size) in sizes.iter().enumerate() {
            let trip = Duration::from_millis((sizes.len() - i) as u64);
            uploads
                .push(size, async move {
                    most_seen.fetch_max(count.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                    most_bytes_seen.fetch_max(
                        bytes.fetch_add(size, Ordering::SeqCst) + size,
                        Ordering::SeqCst,
                    );
                    tokio::time::sleep(trip).await;
                    count.fetch_sub(1, Ordering::SeqCst);
                    bytes.fetch_sub(size, Ordering::SeqCst);
                    Ok(i)
                })
                .await
                .unwrap();
        }
        let done = uploads.finish().await.unwrap();
        (
            done,
            most.load(Ordering::SeqCst),
            most_bytes.load(Ordering::SeqCst),
        )
    }

    #[tokio::test(start_paused = true)]
    async fn small_uploads_go_together_and_large_ones_by_their_bytes() {
        let (done, most, _) = upload(&[10; 40]).await;
        assert_eq!(done, (0..40).collect::<Vec<_>>());
        assert_eq!(most, 40);

        let (done, most, _) = upload(&[10; 200]).await;
        assert_eq!(done, (0..200).collect::<Vec<_>>());
        assert_eq!(most, UPLOAD_WIDTH);

        let (done, _, most_bytes) = upload(&[UPLOAD_BYTES / 3; 9]).await;
        assert_eq!(done.len(), 9);
        assert!(most_bytes <= UPLOAD_BYTES);

        // One larger than the bound goes alone.
        let (done, most, _) = upload(&[UPLOAD_BYTES * 2; 3]).await;
        assert_eq!((done.len(), most), (3, 1));
    }

    #[tokio::test]
    async fn an_upload_that_fails_fails_them_all() {
        let mut uploads = Uploads::new();
        for i in 0..3 {
            uploads
                .push(1, async move {
                    match i {
                        1 => Err(IndexerError::StorageWrite("refused".into())),
                        _ => Ok(i),
                    }
                })
                .await
                .unwrap();
        }
        assert!(uploads.finish().await.is_err());
    }
}
