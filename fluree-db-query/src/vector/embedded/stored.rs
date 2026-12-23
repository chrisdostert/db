//! An index's files: what changed is written, never what did not.
//!
//! The head ([`Head`], JSON) names the index's segments, oldest first; a
//! segment is some documents' vectors, and the documents gone since the ones
//! before it. An update writes one, merged with those before it no larger
//! than itself twice over, so there are never many, and a vector is written
//! again only as often as the index doubles. Once the updates since are half
//! the index, it is written whole, a new line of files.
//!
//! An index held in memory ([`VectorIndex`]) reads only the segments newer
//! than it ([`newer`]): each has the updates it covers, numbered along its
//! line, and made in order, over any it has already, they leave what the last
//! of them says.
//!
//! A head also names the files it, and those before it, no longer need, and
//! since when: one still reading an older head has [`RETIRED_FOR`] to be done
//! before a later save releases them. Every file is its writer's alone (it
//! has a name of its own in it), so releasing one takes nothing from another.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use fluree_db_core::clock::SystemTime;
use fluree_db_core::{ContentId, ContentKind, ContentStore};
use futures::{future::BoxFuture, stream, stream::BoxStream, StreamExt, TryStreamExt};
use serde::{Deserialize, Serialize};

use super::error::{Result, VectorError};
use super::index::{
    ChangesOf, VectorChanges, VectorIndex, VectorIndexMetadata, VectorPropertyDeps,
};
use crate::bm25::index::GraphSourceWatermark;

/// The files' format.
const FORMAT: u32 = 2;
/// The most documents in a segment of an index written whole.
const SEGMENT: usize = 16_384;
/// Segments read or written at a time.
const AT_ONCE: usize = 8;

/// How long a file is kept once no head needs it.
const RETIRED_FOR: Duration = Duration::from_secs(600);

/// What an index's id names.
#[derive(Debug, Serialize, Deserialize)]
struct Head {
    format: u32,
    metadata: VectorIndexMetadata,
    watermark: GraphSourceWatermark,
    property_deps: VectorPropertyDeps,
    line: String,
    segments: Vec<Segment>,
    retired: Vec<Retired>,
    /// This file's own name.
    name: String,
}

/// A file no longer needed, and since when (ms).
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Retired {
    id: ContentId,
    at: u64,
}

/// A file of documents, and the updates of its line it covers.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Segment {
    id: ContentId,
    from: u64,
    to: u64,
    documents: usize,
}

/// The files that hold an index as it is.
#[derive(Debug, Clone)]
pub(crate) struct Saved {
    head: ContentId,
    line: String,
    segments: Vec<Segment>,
    retired: Vec<Retired>,
}

/// An index as it will be, written: published, it is made so
/// ([`VectorIndex::saved`]).
#[derive(Debug)]
pub struct Stored {
    /// The files written for it, the head last.
    pub written: Vec<ContentId>,
    saved: Saved,
    watermark: GraphSourceWatermark,
}

impl Stored {
    /// The index's id.
    pub fn head(&self) -> &ContentId {
        &self.saved.head
    }
}

/// What a newer head has that an index in memory has not.
#[derive(Debug)]
pub struct Newer {
    saved: Saved,
    watermark: GraphSourceWatermark,
    changes: Vec<VectorChanges>,
}

fn updates(segments: &[Segment]) -> u64 {
    segments.last().map_or(0, |s| s.to)
}

impl VectorIndex {
    /// Write what `changes` leaves of this index, at `watermark`. The index
    /// itself is as it was. One built anew names the head it is `over`, whose
    /// files it retires.
    pub async fn save(
        &self,
        changes: &VectorChanges,
        watermark: GraphSourceWatermark,
        over: Option<&ContentId>,
        store: &dyn ContentStore,
    ) -> Result<Stored> {
        self.save_at(changes, watermark, over, store, now()).await
    }

    async fn save_at(
        &self,
        changes: &VectorChanges,
        watermark: GraphSourceWatermark,
        over: Option<&ContentId>,
        store: &dyn ContentStore,
        now: u64,
    ) -> Result<Stored> {
        let before = match (&self.saved, over) {
            (Some(saved), _) => Some(saved.clone()),
            (None, Some(over)) => Some(match read_head(store, over).await {
                Ok(head) => saved_of(over, head),
                // Built anew to replace one that cannot be read.
                Err(VectorError::InvalidFormat(_)) => Saved {
                    head: over.clone(),
                    line: String::new(),
                    segments: vec![],
                    retired: vec![],
                },
                Err(e) => return Err(e),
            }),
            (None, None) => None,
        };
        let mut written = vec![];
        let base = |segment: &&Segment| segment.to == 0;
        let since = |s: &Saved| -> usize {
            s.segments
                .iter()
                .skip_while(|s| base(s))
                .map(|s| s.documents)
                .sum()
        };
        let (line, segments) = match &self.saved {
            Some(saved) if 2 * (since(saved) + changes.len()) <= self.len() => {
                let mut segments = saved.segments.clone();
                if !changes.is_empty() {
                    let to = updates(&segments) + 1;
                    let mut from = to;
                    let mut merged: BTreeMap<_, _> = changes
                        .of
                        .iter()
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect();
                    while let Some(before) =
                        segments.pop_if(|s| s.to > 0 && s.documents <= 2 * merged.len())
                    {
                        let older = read(store, &before.id, self.dimensions()).await?;
                        from = before.from;
                        for (document, vector) in older.of {
                            merged.entry(document).or_insert(vector);
                        }
                    }
                    let documents = merged
                        .iter()
                        .map(|((l, i), v)| ((&**l, &**i), v.as_deref()));
                    let id = write(store, documents).await?;
                    written.push(id.clone());
                    segments.push(Segment {
                        id,
                        from,
                        to,
                        documents: merged.len(),
                    });
                }
                (saved.line.clone(), segments)
            }
            _ => {
                let changed = &changes.of;
                let kept = self.documents().filter(|((ledger, iri), _)| {
                    // Nothing changes in an index first written, or built anew.
                    changed.is_empty()
                        || !changed.contains_key(&(Arc::from(*ledger), Arc::from(*iri)))
                });
                let new = changed
                    .iter()
                    .filter_map(|((l, i), v)| Some(((&**l, &**i), v.as_deref()?)));
                let all: Vec<_> = kept.chain(new).collect();
                let mut writes: Vec<BoxFuture<'_, Result<Segment>>> = vec![];
                for part in all.chunks(SEGMENT) {
                    writes.push(Box::pin(async move {
                        let id = write(store, part.iter().map(|(d, v)| (*d, Some(*v)))).await?;
                        Ok(Segment {
                            id,
                            from: 0,
                            to: 0,
                            documents: part.len(),
                        })
                    }));
                }
                let segments: Vec<Segment> =
                    stream::iter(writes).buffered(AT_ONCE).try_collect().await?;
                written.extend(segments.iter().map(|s| s.id.clone()));
                (uuid::Uuid::new_v4().to_string(), segments)
            }
        };
        let mut retired = vec![];
        if let Some(before) = before {
            let (due, later) = before
                .retired
                .into_iter()
                .partition::<Vec<_>, _>(|r| r.at + RETIRED_FOR.as_millis() as u64 <= now);
            retired = later;
            // They stay named by the head until this one takes its place: one
            // not released now is by a later save.
            let due: Vec<ContentId> = due.into_iter().map(|r| r.id).collect();
            for (id, e) in store.release_many(&due).await {
                tracing::warn!(%id, error = %e, "A vector index's old file is not released");
                retired.push(Retired { id, at: now });
            }
            let replaced = before
                .segments
                .into_iter()
                .map(|s| s.id)
                .filter(|id| !segments.iter().any(|s| s.id == *id))
                .chain([before.head]);
            retired.extend(replaced.map(|id| Retired { id, at: now }));
        }
        let mut metadata = self.metadata.clone();
        metadata.vector_count = self.len();
        for ((ledger, iri), vector) in &changes.of {
            match (self.contains(ledger, iri), vector) {
                (false, Some(_)) => metadata.vector_count += 1,
                (true, None) => metadata.vector_count -= 1,
                _ => {}
            }
        }
        let head = Head {
            format: FORMAT,
            metadata,
            watermark: watermark.clone(),
            property_deps: self.property_deps.clone(),
            line: line.clone(),
            segments: segments.clone(),
            retired: retired.clone(),
            name: uuid::Uuid::new_v4().to_string(),
        };
        let bytes =
            serde_json::to_vec(&head).map_err(|e| VectorError::SerializeError(e.to_string()))?;
        let id = store
            .put(ContentKind::IndexRoot, &bytes)
            .await
            .map_err(storage)?;
        written.push(id.clone());
        Ok(Stored {
            written,
            saved: Saved {
                head: id,
                line,
                segments,
                retired,
            },
            watermark,
        })
    }

    /// Make this index what `stored`, written of it and `changes`, says.
    pub fn saved(&mut self, stored: Stored, changes: VectorChanges) {
        self.apply(changes);
        self.watermark = stored.watermark;
        self.saved = Some(stored.saved);
    }

    /// The id of the head it is as of, once it has been written.
    pub fn head(&self) -> Option<&ContentId> {
        self.saved.as_ref().map(|s| &s.head)
    }

    /// Take up what a newer head has.
    pub fn catch_up(&mut self, newer: Newer) {
        for changes in newer.changes {
            self.apply(changes);
        }
        self.watermark = newer.watermark;
        self.saved = Some(newer.saved);
    }

    /// The index `head` names.
    pub async fn load(store: &dyn ContentStore, id: &ContentId) -> Result<Self> {
        let head = read_head(store, id).await?;
        let dimensions = head.metadata.dimensions;
        let mut index = Self::new(dimensions, head.metadata.metric)?;
        let mut parts = read_all(store, &head.segments, dimensions);
        while let Some(part) = parts.next().await {
            index.apply(part?);
        }
        if index.len() != head.metadata.vector_count {
            return Err(VectorError::InvalidFormat(format!(
                "{} vectors, not the {} its head counts",
                index.len(),
                head.metadata.vector_count
            )));
        }
        index.watermark = head.watermark.clone();
        index.property_deps = head.property_deps.clone();
        index.saved = Some(saved_of(id, head));
        Ok(index)
    }

    /// What the head `id` has that this index has not; none when it is no
    /// later head of the same line, and the index is to be loaded.
    pub async fn newer(&self, store: &dyn ContentStore, id: &ContentId) -> Result<Option<Newer>> {
        let Some(have) = &self.saved else {
            return Ok(None);
        };
        let head = read_head(store, id).await?;
        let has = updates(&have.segments);
        if head.line != have.line || updates(&head.segments) < has {
            return Ok(None);
        }
        let dimensions = self.dimensions();
        let since = head.segments.partition_point(|s| s.to <= has);
        let changes = read_all(store, &head.segments[since..], dimensions)
            .try_collect()
            .await?;
        Ok(Some(Newer {
            watermark: head.watermark.clone(),
            saved: saved_of(id, head),
            changes,
        }))
    }
}

/// The segments the head `id` names, each a [`ContentKind::GraphSourceSnapshot`].
pub async fn segments_of(store: &dyn ContentStore, id: &ContentId) -> Result<Vec<ContentId>> {
    Ok(read_head(store, id)
        .await?
        .segments
        .into_iter()
        .map(|s| s.id)
        .collect())
}

/// Every file the head `id` names, itself among them: what is released when
/// its index is dropped.
pub async fn every_file_of(store: &dyn ContentStore, id: &ContentId) -> Result<Vec<ContentId>> {
    let head = read_head(store, id).await?;
    let segments = head.segments.into_iter().map(|s| s.id);
    let retired = head.retired.into_iter().map(|r| r.id);
    Ok(segments.chain(retired).chain([id.clone()]).collect())
}

fn saved_of(id: &ContentId, head: Head) -> Saved {
    Saved {
        head: id.clone(),
        line: head.line,
        segments: head.segments,
        retired: head.retired,
    }
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

fn storage(e: fluree_db_core::Error) -> VectorError {
    VectorError::Storage(e.to_string())
}

async fn read_head(store: &dyn ContentStore, id: &ContentId) -> Result<Head> {
    let bytes = store.get(id).await.map_err(storage)?;
    let head: Head = serde_json::from_slice(&bytes)
        .map_err(|e| VectorError::InvalidFormat(format!("head: {e}")))?;
    if head.format != FORMAT {
        return Err(VectorError::InvalidFormat(format!(
            "format {}, not {FORMAT}",
            head.format
        )));
    }
    Ok(head)
}

/// A segment's documents: those with a vector, in its vectors' order, and those gone.
#[derive(Default, Serialize, Deserialize)]
struct Documents<'a> {
    /// This file's own name.
    name: String,
    #[serde(borrow)]
    held: Vec<(&'a str, &'a str)>,
    #[serde(borrow)]
    gone: Vec<(&'a str, &'a str)>,
}

/// Write a segment: its [`Documents`]' length (u32) and theirs, then every
/// vector, little-endian.
async fn write<'a>(
    store: &dyn ContentStore,
    documents: impl Iterator<Item = ((&'a str, &'a str), Option<&'a [f32]>)>,
) -> Result<ContentId> {
    let mut all = Documents {
        name: uuid::Uuid::new_v4().to_string(),
        ..Documents::default()
    };
    let mut vectors = vec![];
    for (document, vector) in documents {
        match vector {
            Some(vector) => {
                all.held.push(document);
                vectors.extend(vector.iter().flat_map(|x| x.to_le_bytes()));
            }
            None => all.gone.push(document),
        }
    }
    let all = postcard::to_allocvec(&all)?;
    let length =
        u32::try_from(all.len()).map_err(|e| VectorError::SerializeError(e.to_string()))?;
    let mut bytes = Vec::with_capacity(4 + all.len() + vectors.len());
    bytes.extend_from_slice(&length.to_le_bytes());
    bytes.extend_from_slice(&all);
    bytes.extend_from_slice(&vectors);
    store
        .put(ContentKind::GraphSourceSnapshot, &bytes)
        .await
        .map_err(storage)
}

/// Each of `segments`, in order, several read at a time.
fn read_all<'a>(
    store: &'a dyn ContentStore,
    segments: &[Segment],
    dimensions: usize,
) -> BoxStream<'a, Result<VectorChanges>> {
    let mut reads: Vec<BoxFuture<'a, Result<VectorChanges>>> = vec![];
    for id in segments.iter().map(|s| s.id.clone()) {
        reads.push(Box::pin(async move { read(store, &id, dimensions).await }));
    }
    stream::iter(reads).buffered(AT_ONCE).boxed()
}

async fn read(
    store: &dyn ContentStore,
    id: &ContentId,
    dimensions: usize,
) -> Result<VectorChanges> {
    let bytes = store.get(id).await.map_err(storage)?;
    let torn = || VectorError::InvalidFormat(format!("segment {id} is torn"));
    let (length, rest) = bytes.split_first_chunk::<4>().ok_or_else(torn)?;
    let (documents, vectors) = rest
        .split_at_checked(u32::from_le_bytes(*length) as usize)
        .ok_or_else(torn)?;
    let Documents { held, gone, .. } = postcard::from_bytes(documents)?;
    if vectors.len() != held.len() * dimensions * 4 {
        return Err(torn());
    }
    // A segment's documents share their ledgers' names.
    let mut names: BTreeMap<&str, Arc<str>> = BTreeMap::new();
    let mut named = |(ledger, iri)| {
        (
            names
                .entry(ledger)
                .or_insert_with(|| Arc::from(ledger))
                .clone(),
            Arc::from(iri),
        )
    };
    let mut of: ChangesOf = gone.into_iter().map(|d| (named(d), None)).collect();
    of.extend(
        held.into_iter()
            .zip(vectors.chunks_exact(dimensions * 4))
            .map(|(d, v)| {
                let vector = v
                    .chunks_exact(4)
                    .map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]]));
                (named(d), Some(vector.collect()))
            }),
    );
    Ok(VectorChanges { of })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vector::DistanceMetric;
    use fluree_db_core::MemoryContentStore;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    const D: usize = 16;

    fn all(index: &VectorIndex) -> BTreeMap<(String, String), Vec<f32>> {
        index
            .documents()
            .map(|((l, i), v)| ((l.to_string(), i.to_string()), v.to_vec()))
            .collect()
    }

    fn at(t: i64) -> GraphSourceWatermark {
        let mut w = GraphSourceWatermark::new();
        w.update("l:main", t);
        w
    }

    /// Many updates, of every kind: the files, an index that follows each
    /// head, one that follows some, and one that reads them afresh all hold
    /// what the writer does; and what is written is about what changed.
    #[tokio::test]
    async fn however_it_is_read_it_is_what_was_written() {
        let mut rng = StdRng::seed_from_u64(3);
        let store = MemoryContentStore::new();
        let mut index = VectorIndex::new(D, DistanceMetric::Cosine).unwrap();
        for i in 0..2_000 {
            let v: Vec<f32> = (0..D).map(|_| rng.gen_range(-1.0..1.0)).collect();
            index.add("l:main", &format!("d{i}"), &v).unwrap();
        }
        let none = VectorChanges::default();
        let stored = index.save(&none, at(0), None, &store).await.unwrap();
        index.saved(stored, none);
        let mut follows = VectorIndex::load(&store, index.head().unwrap())
            .await
            .unwrap();
        let mut seldom = VectorIndex::load(&store, index.head().unwrap())
            .await
            .unwrap();
        let mut ever = std::collections::HashSet::new();
        let (mut lines, mut documents, mut changed) = (1, 0, 0);
        for t in 1..=400 {
            let mut changes = VectorChanges::default();
            for _ in 0..rng.gen_range(0..12) {
                let iri: Arc<str> = Arc::from(format!("d{}", rng.gen_range(0..2_200)));
                let vector = (rng.gen_range(0..3) > 0).then(|| {
                    let v: Vec<f32> = (0..D).map(|_| rng.gen_range(-1.0..1.0)).collect();
                    index.as_compared(&v).unwrap()
                });
                changes.of.insert((Arc::from("l:main"), iri), vector);
            }
            changed += changes.len();
            let before = index.saved.clone().unwrap();
            let stored = index
                .save_at(&changes, at(t), None, &store, t as u64 * 60_000)
                .await
                .unwrap();
            lines += usize::from(stored.saved.line != before.line);
            documents += stored
                .saved
                .segments
                .iter()
                .filter(|s| stored.written.contains(&s.id))
                .map(|s| s.documents)
                .sum::<usize>();
            assert!(
                stored.saved.segments.len() <= 14,
                "{}",
                stored.saved.segments.len()
            );
            index.saved(stored, changes);
            // What the last ten minutes' heads name is there, and little else.
            let files = every_file_of(&store, index.head().unwrap()).await.unwrap();
            for id in &files {
                assert!(store.has(id).await.unwrap());
            }
            ever.extend(files.iter().cloned());
            let mut there = 0;
            for id in &ever {
                there += usize::from(store.has(id).await.unwrap());
            }
            assert_eq!(there, files.len());
            assert!(files.len() < 60, "{} files", files.len());

            let head = index.head().unwrap().clone();
            for reader in [Some(&mut follows), (t % 37 == 0).then_some(&mut seldom)]
                .into_iter()
                .flatten()
            {
                match reader.newer(&store, &head).await.unwrap() {
                    Some(newer) => reader.catch_up(newer),
                    None => *reader = VectorIndex::load(&store, &head).await.unwrap(),
                }
                assert_eq!(all(reader), all(&index), "at {t}");
                assert_eq!(reader.watermark.get("l:main"), Some(t));
                assert_eq!(reader.head(), Some(&head));
            }
        }
        let afresh = VectorIndex::load(&store, index.head().unwrap())
            .await
            .unwrap();
        assert_eq!(all(&afresh), all(&index));
        assert!((2..=4).contains(&lines), "written whole {lines} times");
        assert!(
            documents < 8 * changed,
            "{documents} written for {changed} changed"
        );
    }

    /// An index built anew under an index's name is another line: one that
    /// holds the first reads it whole.
    #[tokio::test]
    async fn an_index_built_anew_is_read_whole() {
        let store = MemoryContentStore::new();
        let none = VectorChanges::default();
        let mut ids = vec![];
        for documents in [&["a", "b"][..], &["a"][..]] {
            let mut index = VectorIndex::new(3, DistanceMetric::Dot).unwrap();
            for d in documents {
                index.add("l:main", d, &[1.0, 2.0, 3.0]).unwrap();
            }
            ids.push(
                index
                    .save(&none, at(1), None, &store)
                    .await
                    .unwrap()
                    .head()
                    .clone(),
            );
        }
        let first = VectorIndex::load(&store, &ids[0]).await.unwrap();
        assert!(first.newer(&store, &ids[1]).await.unwrap().is_none());
        assert_eq!(VectorIndex::load(&store, &ids[1]).await.unwrap().len(), 1);
        assert_eq!(segments_of(&store, &ids[0]).await.unwrap().len(), 1);
    }
}
