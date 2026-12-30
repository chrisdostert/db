//! An index's files: what changed is written, never what did not.
//!
//! The head ([`Head`], JSON) names the index's segments, oldest first; a
//! segment is some documents' vectors, and the documents gone since the ones
//! before it, [`SEGMENT`] at most: what bounds the memory it takes to read or
//! write an index of any size. An update writes one, merged with those before
//! it no larger than itself twice over while they fit one, so there are never
//! many small ones, and a vector is written again only a few times. Once most
//! of what the segments hold has been replaced or is gone, it is written
//! whole, a new line of files: one that only grows never is.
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
    ChangesOf, Document, VectorChanges, VectorIndex, VectorIndexMetadata, VectorPropertyDeps,
};
use crate::bm25::index::GraphSourceWatermark;

/// The files' format.
const FORMAT: u32 = 2;
/// The most documents in a segment.
const SEGMENT: usize = if cfg!(test) { 256 } else { 4_096 };
/// Segments read at a time. They are written one by one: a write costs the
/// processor (it is hashed, and hashed again as it is sent), so several share
/// what one would have, each holding its bytes for as long as they all take.
const AT_ONCE: usize = 8;
/// How often a segment's write is tried: an index may be hundreds of them, and
/// one that failed is not to cost the others.
const TRIES: usize = 3;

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
        let mut written = vec![];
        let saved = self.save_as(changes, &watermark, over, store, now, &mut written);
        match saved.await {
            Ok(saved) => Ok(Stored {
                written,
                saved,
                watermark,
            }),
            Err(e) => {
                // No head names them, so no later save releases them.
                for (id, e) in store.release_many(&written).await {
                    tracing::warn!(%id, error = %e, "A file of a vector index not saved is not released");
                }
                Err(e)
            }
        }
    }

    /// [`Self::save_at`], each file in `written` as it is.
    async fn save_as(
        &self,
        changes: &VectorChanges,
        watermark: &GraphSourceWatermark,
        over: Option<&ContentId>,
        store: &dyn ContentStore,
        now: u64,
        written: &mut Vec<ContentId>,
    ) -> Result<Saved> {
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
        let mut metadata = self.metadata.clone();
        metadata.vector_count = self.len();
        for ((ledger, iri), vector) in &changes.of {
            match (self.contains(ledger, iri), vector) {
                (false, Some(_)) => metadata.vector_count += 1,
                (true, None) => metadata.vector_count -= 1,
                _ => {}
            }
        }
        let holds = |s: &Saved| s.segments.iter().map(|s| s.documents).sum::<usize>();
        let (line, segments) = match &self.saved {
            Some(saved) if holds(saved) + changes.len() <= 2 * metadata.vector_count => {
                let mut segments = saved.segments.clone();
                let next = updates(&segments) + 1;
                let mut from = next;
                let mut before = vec![];
                let mut documents = changes.len();
                while let Some(segment) = segments.pop_if(|s| {
                    s.to > 0 && s.documents <= 2 * documents && s.documents + documents <= SEGMENT
                }) {
                    documents += segment.documents;
                    from = segment.from;
                    before.push(read(store, &segment.id, self.dimensions()).await?);
                }
                let mut merged = BTreeMap::new();
                for changes in before.iter().rev().chain([changes]) {
                    merged.extend(changes.of.iter().map(|(d, v)| (named(d), v.as_deref())));
                }
                let merged: Vec<_> = merged.into_iter().collect();
                let covers = |part| (if part == 0 { from } else { next + part }, next + part);
                segments.extend(write_all(store, &merged, covers, written).await?);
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
                    .filter_map(|(d, v)| Some((named(d), v.as_deref()?)));
                let all: Vec<_> = kept.chain(new).map(|(d, v)| (d, Some(v))).collect();
                let segments = write_all(store, &all, |_| (0, 0), written).await?;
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
        Ok(Saved {
            head: id,
            line,
            segments,
            retired,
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

fn named((ledger, iri): &Document) -> (&str, &str) {
    (ledger, iri)
}

/// A document's names, and its vector unless it is gone.
type Entry<'a> = ((&'a str, &'a str), Option<&'a [f32]>);

/// Write `documents` as segments, each in `written` once it is: the `n`th
/// covers the updates `covers(n)` says.
async fn write_all(
    store: &dyn ContentStore,
    documents: &[Entry<'_>],
    covers: impl Fn(u64) -> (u64, u64),
    written: &mut Vec<ContentId>,
) -> Result<Vec<Segment>> {
    let mut segments = vec![];
    for (n, part) in documents.chunks(SEGMENT).enumerate() {
        let (from, to) = covers(n as u64);
        let id = write(store, part).await?;
        written.push(id.clone());
        segments.push(Segment {
            id,
            from,
            to,
            documents: part.len(),
        });
    }
    Ok(segments)
}

/// Write a segment: its [`Documents`]' length (u32) and theirs, then every
/// vector, little-endian.
async fn write(store: &dyn ContentStore, documents: &[Entry<'_>]) -> Result<ContentId> {
    let vectors = || documents.iter().filter_map(|(_, v)| *v);
    let named = |held: bool| {
        let these = documents.iter().filter(move |(_, v)| v.is_some() == held);
        these.map(|(document, _)| *document).collect()
    };
    let all = postcard::to_allocvec(&Documents {
        name: uuid::Uuid::new_v4().to_string(),
        held: named(true),
        gone: named(false),
    })?;
    let length =
        u32::try_from(all.len()).map_err(|e| VectorError::SerializeError(e.to_string()))?;
    let numbers: usize = vectors().map(<[f32]>::len).sum();
    let mut bytes = Vec::with_capacity(4 + all.len() + 4 * numbers);
    bytes.extend_from_slice(&length.to_le_bytes());
    bytes.extend_from_slice(&all);
    for vector in vectors() {
        bytes.extend(vector.iter().flat_map(|x| x.to_le_bytes()));
    }
    let mut tries = 1;
    loop {
        match store.put(ContentKind::GraphSourceSnapshot, &bytes).await {
            Err(e) if tries < TRIES => {
                tracing::warn!(tries, error = %e, "A vector index's file is written again");
                tries += 1;
            }
            written => return written.map_err(storage),
        }
    }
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
            let segments = &stored.saved.segments;
            assert!(segments.iter().all(|s| s.documents <= SEGMENT));
            assert!(segments.len() <= 26, "{}", segments.len());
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

    /// Adding to an index leaves nothing of it to clear away: however many
    /// times over it grows, what is there is not written again.
    #[tokio::test]
    async fn an_index_that_only_grows_is_never_written_whole() {
        let store = MemoryContentStore::new();
        let mut index = VectorIndex::new(3, DistanceMetric::Dot).unwrap();
        let (mut lines, mut documents) = (std::collections::HashSet::new(), 0);
        for t in 0..400 {
            let of = (0..40).map(|i| {
                let document = (Arc::from("l:main"), Arc::from(format!("d{t}-{i}")));
                (document, Some(vec![t as f32, i as f32, 0.0]))
            });
            let changes = VectorChanges { of: of.collect() };
            let stored = index.save(&changes, at(t), None, &store).await.unwrap();
            lines.insert(stored.saved.line.clone());
            let new = |s: &&Segment| stored.written.contains(&s.id);
            let new = stored.saved.segments.iter().filter(new);
            documents += new.map(|s| s.documents).sum::<usize>();
            index.saved(stored, changes);
        }
        assert_eq!(lines.len(), 1);
        assert!(
            documents < 5 * index.len(),
            "{documents} written of {}",
            index.len()
        );
        let afresh = VectorIndex::load(&store, index.head().unwrap())
            .await
            .unwrap();
        assert_eq!(all(&afresh), all(&index));
    }

    /// A store whose writes fail when `fails` says so of how many came before.
    #[derive(Debug)]
    struct Failing {
        store: MemoryContentStore,
        writes: std::sync::atomic::AtomicUsize,
        fails: fn(usize) -> bool,
        put: std::sync::Mutex<Vec<ContentId>>,
    }

    #[async_trait::async_trait]
    impl ContentStore for Failing {
        async fn has(&self, id: &ContentId) -> fluree_db_core::Result<bool> {
            self.store.has(id).await
        }
        async fn get(
            &self,
            id: &ContentId,
        ) -> fluree_db_core::Result<fluree_db_core::ContentBytes> {
            self.store.get(id).await
        }
        async fn put(&self, kind: ContentKind, bytes: &[u8]) -> fluree_db_core::Result<ContentId> {
            let before = self
                .writes
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if (self.fails)(before) {
                return Err(fluree_db_core::Error::storage("timed out"));
            }
            let id = self.store.put(kind, bytes).await?;
            self.put.lock().unwrap().push(id.clone());
            Ok(id)
        }
        async fn put_with_id(&self, id: &ContentId, bytes: &[u8]) -> fluree_db_core::Result<()> {
            self.store.put_with_id(id, bytes).await
        }
        async fn release(&self, id: &ContentId) -> fluree_db_core::Result<()> {
            self.store.release(id).await
        }
    }

    /// A write that fails is made again, the rest kept; one that goes on
    /// failing fails the save, which leaves no file behind.
    #[tokio::test]
    async fn a_write_that_fails_costs_no_other() {
        let mut index = VectorIndex::new(3, DistanceMetric::Dot).unwrap();
        for i in 0..6 * SEGMENT {
            index
                .add("l:main", &format!("d{i}"), &[1.0, 2.0, 3.0])
                .unwrap();
        }
        let none = VectorChanges::default();
        let failing = |fails| Failing {
            store: MemoryContentStore::new(),
            writes: Default::default(),
            fails,
            put: Default::default(),
        };
        let store = failing(|n| n % 3 == 1);
        let stored = index.save(&none, at(0), None, &store).await.unwrap();
        assert_eq!(stored.written.len(), 6 + 1);
        let writes = store.writes.into_inner();
        assert!(writes <= 7 + 4, "{writes} writes of 7 files");
        let afresh = VectorIndex::load(&store.store, stored.head())
            .await
            .unwrap();
        assert_eq!(all(&afresh), all(&index));

        let store = failing(|n| n >= 4);
        index.save(&none, at(0), None, &store).await.unwrap_err();
        let put = store.put.into_inner().unwrap();
        assert_eq!(put.len(), 4);
        for id in &put {
            assert!(!store.store.has(id).await.unwrap());
        }
    }

    /// More changes at once than a segment holds are as many segments, and
    /// one that follows reads them all.
    #[tokio::test]
    async fn an_update_larger_than_a_segment_is_several() {
        let store = MemoryContentStore::new();
        let mut index = VectorIndex::new(3, DistanceMetric::Dot).unwrap();
        for i in 0..8 * SEGMENT {
            index
                .add("l:main", &format!("d{i}"), &[1.0, 2.0, 3.0])
                .unwrap();
        }
        let none = VectorChanges::default();
        let stored = index.save(&none, at(0), None, &store).await.unwrap();
        index.saved(stored, none);
        let mut follows = VectorIndex::load(&store, index.head().unwrap())
            .await
            .unwrap();
        for (t, new) in [(1, 10), (2, 2 * SEGMENT + 1), (3, 10)] {
            let of = (0..new).map(|i| {
                let document = (Arc::from("l:main"), Arc::from(format!("d{}", i * t)));
                (
                    document,
                    (i % 2 == 0).then(|| vec![t as f32, i as f32, 0.0]),
                )
            });
            let changes = VectorChanges { of: of.collect() };
            let stored = index
                .save(&changes, at(t as i64), None, &store)
                .await
                .unwrap();
            index.saved(stored, changes);
            let head = index.head().unwrap().clone();
            let newer = follows.newer(&store, &head).await.unwrap();
            follows.catch_up(newer.expect("the same line"));
            assert_eq!(all(&follows), all(&index));
            let afresh = VectorIndex::load(&store, &head).await.unwrap();
            assert_eq!(all(&afresh), all(&index));
        }
        let segments = &index.saved.as_ref().unwrap().segments;
        let updates: Vec<_> = segments.iter().skip(8).map(|s| (s.from, s.to)).collect();
        assert_eq!(updates, [(1, 1), (2, 2), (3, 3), (4, 5)]);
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
