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
//! A segment has its documents' names and their vectors' codes (`exact`)
//! first, a ninth of it, and its vectors in full after them. An index is
//! read by the first part: that is all a search needs to begin. The vectors
//! in full are read behind it ([`rows`]), and by a search, a save too, those
//! it needs before.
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
use futures::{future::BoxFuture, stream, stream::BoxStream, FutureExt, StreamExt, TryStreamExt};
use serde::{Deserialize, Serialize};

use super::error::{Result, VectorError};
use super::exact::{coded, round, File, Full, Rounded, Row, Vectors};
use super::index::{
    Built, ChangesOf, Document, VectorChanges, VectorIndex, VectorIndexMetadata, VectorPropertyDeps,
};
use crate::bm25::index::GraphSourceWatermark;

/// The files' format.
const FORMAT: u32 = 4;
/// The most documents in a segment.
const SEGMENT: usize = if cfg!(test) { 256 } else { 4_096 };
/// Segments read at a time. They are written one by one: a write costs the
/// processor (it is hashed, and hashed again as it is sent), so several share
/// what one would have, each holding its bytes for as long as they all take.
const AT_ONCE: usize = 8;
/// Runs of vectors in full read at a time: a search's are one vector each.
const ROWS_AT_ONCE: usize = 32;
/// Vectors in full this near each other in a file are read as one run.
const NEAR: u32 = 8;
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
    /// Where its vectors in full begin.
    vectors_at: u64,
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
    built: Built,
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
            (None, Some(over)) => Some(match read_any_head(store, over).await {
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
        if let Some(built) = &changes.built {
            metadata.built = built.clone();
        }
        for ((ledger, iri), vector) in &changes.of {
            match (self.contains(ledger, iri), vector) {
                (false, Some(_)) => metadata.vector_count += 1,
                (true, None) => metadata.vector_count -= 1,
                _ => {}
            }
        }
        let d = self.dimensions();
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
                    merged.extend(
                        changes
                            .of
                            .iter()
                            .map(|(d, v)| (named(d), v.as_deref().map(Full::Here))),
                    );
                }
                let merged: Vec<_> = merged.into_iter().collect();
                let covers = |part| (if part == 0 { from } else { next + part }, next + part);
                segments.extend(write_all(store, &merged, d, covers, written).await?);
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
                    .filter_map(|(d, v)| Some((named(d), Full::Here(v.as_deref()?))));
                let all: Vec<_> = kept.chain(new).map(|(d, v)| (d, Some(v))).collect();
                let segments = write_all(store, &all, d, |_| (0, 0), written).await?;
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
        self.metadata.built = newer.built;
        self.saved = Some(newer.saved);
    }

    /// The index `head` names, whole.
    pub async fn load(store: &dyn ContentStore, id: &ContentId) -> Result<Self> {
        let mut index = Self::open(store, id).await?;
        while let Some(wanted) = index.wanted(0) {
            let read = rows(store, &wanted.rows, index.dimensions()).await?;
            index.read(&wanted, Vectors::of(read, index.dimensions()));
        }
        Ok(index)
    }

    /// The index `head` names, as a search needs it to begin: where the store
    /// reads parts of a file, its vectors in full are not here yet
    /// ([`Self::wanted`]).
    pub(crate) async fn open(store: &dyn ContentStore, id: &ContentId) -> Result<Self> {
        let head = read_head(store, id).await?;
        let dimensions = head.metadata.dimensions;
        let mut index = Self::new(dimensions, head.metadata.metric)?;
        if store.supports_ranged_reads() {
            let mut parts = read_many(&head.segments, |s| read_front(store, s, dimensions));
            while let Some(part) = parts.next().await {
                part?.add_to(&mut index)?;
            }
        } else {
            let mut parts = read_all(store, &head.segments, dimensions);
            while let Some(part) = parts.next().await {
                index.apply(part?);
            }
        }
        if index.len() != head.metadata.vector_count {
            return Err(VectorError::InvalidFormat(format!(
                "{} vectors, not the {} its head counts",
                index.len(),
                head.metadata.vector_count
            )));
        }
        index.watermark = head.watermark.clone();
        index.metadata.built = head.metadata.built.clone();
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
            built: head.metadata.built.clone(),
            saved: saved_of(id, head),
            changes,
        }))
    }
}

/// The segments the head `id` names, each a [`ContentKind::GraphSourceSnapshot`].
pub async fn segments_of(store: &dyn ContentStore, id: &ContentId) -> Result<Vec<ContentId>> {
    Ok(read_any_head(store, id)
        .await?
        .segments
        .into_iter()
        .map(|s| s.id)
        .collect())
}

/// Every file the head `id` names, itself among them: what is released when
/// its index is dropped.
pub async fn every_file_of(store: &dyn ContentStore, id: &ContentId) -> Result<Vec<ContentId>> {
    let head = read_any_head(store, id).await?;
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

/// The head `id`, of whatever format: the files it names are its own.
async fn read_any_head(store: &dyn ContentStore, id: &ContentId) -> Result<Head> {
    let bytes = store.get(id).await.map_err(storage)?;
    serde_json::from_slice(&bytes).map_err(|e| VectorError::InvalidFormat(format!("head: {e}")))
}

/// The head `id`, whose files are read as this format has them.
async fn read_head(store: &dyn ContentStore, id: &ContentId) -> Result<Head> {
    let head = read_any_head(store, id).await?;
    if head.format != FORMAT {
        return Err(VectorError::InvalidFormat(format!(
            "format {}, not {FORMAT}",
            head.format
        )));
    }
    Ok(head)
}

/// Rounded, as a segment has it: three numbers.
const ROUNDED: usize = 12;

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
type Entry<'a, V = Full<&'a [f32]>> = ((&'a str, &'a str), Option<V>);

/// Write `documents` as segments, each in `written` once it is: the `n`th
/// covers the updates `covers(n)` says.
async fn write_all(
    store: &dyn ContentStore,
    documents: &[Entry<'_>],
    dimensions: usize,
    covers: impl Fn(u64) -> (u64, u64),
    written: &mut Vec<ContentId>,
) -> Result<Vec<Segment>> {
    let mut segments = vec![];
    for (n, part) in documents.chunks(SEGMENT).enumerate() {
        let (from, to) = covers(n as u64);
        let away: Vec<Row> = part
            .iter()
            .filter_map(|(_, vector)| match vector {
                Some(Full::Away(row)) => Some(row.clone()),
                _ => None,
            })
            .collect();
        let read = rows(store, &away, dimensions).await?;
        let mut read = read.chunks_exact(dimensions);
        let mut part_here = Vec::with_capacity(part.len());
        for (document, vector) in part {
            let vector = match vector {
                Some(Full::Here(vector)) => Some(*vector),
                Some(Full::Away(_)) => read.next(),
                None => None,
            };
            part_here.push((*document, vector));
        }
        let (id, vectors_at) = write(store, &part_here, dimensions).await?;
        written.push(id.clone());
        segments.push(Segment {
            id,
            from,
            to,
            documents: part.len(),
            vectors_at,
        });
    }
    Ok(segments)
}

/// Write a segment: its [`Documents`]' length (u32) and theirs; what each
/// vector's codes leave out ([`ROUNDED`]); every vector's codes; then every
/// vector in full. Little-endian. And where these last begin.
async fn write(
    store: &dyn ContentStore,
    documents: &[Entry<'_, &[f32]>],
    dimensions: usize,
) -> Result<(ContentId, u64)> {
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
    let held = vectors().count();
    let front = 4 + all.len() + held * (ROUNDED + coded(dimensions));
    let mut bytes = Vec::with_capacity(front + 4 * held * dimensions);
    bytes.extend_from_slice(&length.to_le_bytes());
    bytes.extend_from_slice(&all);
    let mut codes = vec![0u8; held * coded(dimensions)];
    for (vector, codes) in vectors().zip(codes.chunks_exact_mut(coded(dimensions))) {
        let its = round(vector, codes);
        bytes.extend(
            [its.scale, its.error, its.length]
                .map(f32::to_le_bytes)
                .concat(),
        );
    }
    bytes.extend_from_slice(&codes);
    debug_assert_eq!(bytes.len(), front);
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
            written => return Ok((written.map_err(storage)?, front as u64)),
        }
    }
}

/// What `read` answers of each of `segments`, in order, several at a time.
fn read_many<'a, T: Send + 'a>(
    segments: &[Segment],
    read: impl Fn(Segment) -> BoxFuture<'a, Result<T>>,
) -> BoxStream<'a, Result<T>> {
    let reads: Vec<_> = segments.iter().cloned().map(read).collect();
    stream::iter(reads).buffered(AT_ONCE).boxed()
}

/// Each of `segments` whole.
fn read_all<'a>(
    store: &'a dyn ContentStore,
    segments: &[Segment],
    dimensions: usize,
) -> BoxStream<'a, Result<VectorChanges>> {
    read_many(segments, |s| {
        async move { read(store, &s.id, dimensions).await }.boxed()
    })
}

fn torn(id: &ContentId) -> VectorError {
    VectorError::InvalidFormat(format!("segment {id} is torn"))
}

fn numbers(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    let each = bytes.chunks_exact(4);
    each.map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]]))
}

/// A segment's documents, and what follows them.
fn documents_of<'a>(id: &ContentId, bytes: &'a [u8]) -> Result<(Documents<'a>, &'a [u8])> {
    let (length, rest) = bytes.split_first_chunk::<4>().ok_or_else(|| torn(id))?;
    let (documents, rest) = rest
        .split_at_checked(u32::from_le_bytes(*length) as usize)
        .ok_or_else(|| torn(id))?;
    Ok((postcard::from_bytes(documents)?, rest))
}

/// A segment without its vectors in full: what `bytes` begins with.
struct Front {
    file: Arc<File>,
    bytes: Vec<u8>,
    dimensions: usize,
}

fn read_front(
    store: &dyn ContentStore,
    segment: Segment,
    dimensions: usize,
) -> BoxFuture<'_, Result<Front>> {
    async move {
        let front = store.get_range(&segment.id, 0..segment.vectors_at).await;
        Ok(Front {
            bytes: front.map_err(storage)?,
            file: Arc::new(File {
                id: segment.id,
                at: segment.vectors_at,
            }),
            dimensions,
        })
    }
    .boxed()
}

impl Front {
    /// Make `index` what this segment says, over those before it.
    fn add_to(&self, index: &mut VectorIndex) -> Result<()> {
        let (Documents { held, gone, .. }, rest) = documents_of(&self.file.id, &self.bytes)?;
        if rest.len() != held.len() * (ROUNDED + coded(self.dimensions)) {
            return Err(torn(&self.file.id));
        }
        for (ledger, iri) in gone {
            index.remove(ledger, iri);
        }
        let (rounded, codes) = rest.split_at(held.len() * ROUNDED);
        let its = numbers(rounded).collect::<Vec<_>>();
        let each = its
            .chunks_exact(3)
            .zip(codes.chunks_exact(coded(self.dimensions)));
        for ((row, document), (its, codes)) in (0..).zip(held).zip(each) {
            let file = self.file.clone();
            let rounded = Rounded {
                scale: its[0],
                error: its[1],
                length: its[2],
            };
            index.add_away(document, Row { file, row }, codes, rounded);
        }
        Ok(())
    }
}

/// The vectors in full at `rows`, end to end: those near each other in a file
/// in one read, several at a time.
pub(crate) async fn rows(
    store: &dyn ContentStore,
    rows: &[Row],
    dimensions: usize,
) -> Result<Vec<f32>> {
    let mut order: Vec<usize> = (0..rows.len()).collect();
    order.sort_unstable_by_key(|i| (Arc::as_ptr(&rows[*i].file), rows[*i].row));
    let near = |a: &usize, b: &usize| {
        let (a, b) = (&rows[*a], &rows[*b]);
        Arc::ptr_eq(&a.file, &b.file) && b.row - a.row <= NEAR
    };
    let size = dimensions * 4;
    let mut reads: Vec<BoxFuture<'_, _>> = vec![];
    for run in order.chunk_by(near) {
        let (first, last) = (&rows[run[0]], &rows[run[run.len() - 1]]);
        let from = first.file.at + u64::from(first.row) * size as u64;
        let to = first.file.at + (u64::from(last.row) + 1) * size as u64;
        reads.push(Box::pin(async move {
            let read = store.get_range(&first.file.id, from..to).await;
            read.map(|bytes| (run, bytes)).map_err(storage)
        }));
    }
    let mut vectors = vec![0.0; rows.len() * dimensions];
    let mut reads = stream::iter(reads).buffer_unordered(ROWS_AT_ONCE);
    while let Some((run, bytes)) = reads.try_next().await? {
        let first = &rows[run[0]];
        for i in run {
            let at = (rows[*i].row - first.row) as usize * size;
            let its = bytes
                .get(at..at + size)
                .ok_or_else(|| torn(&first.file.id))?;
            let to = &mut vectors[i * dimensions..][..dimensions];
            to.iter_mut().zip(numbers(its)).for_each(|(to, x)| *to = x);
        }
    }
    Ok(vectors)
}

async fn read(
    store: &dyn ContentStore,
    id: &ContentId,
    dimensions: usize,
) -> Result<VectorChanges> {
    let bytes = store.get(id).await.map_err(storage)?;
    let (Documents { held, gone, .. }, rest) = documents_of(id, &bytes)?;
    if rest.len() != held.len() * (ROUNDED + coded(dimensions) + 4 * dimensions) {
        return Err(torn(id));
    }
    let vectors = &rest[held.len() * (ROUNDED + coded(dimensions))..];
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
            .map(|(d, v)| (named(d), Some(numbers(v).collect()))),
    );
    Ok(VectorChanges { of, built: None })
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
            .map(|((l, i), v)| match v {
                Full::Here(v) => ((l.to_string(), i.to_string()), v.to_vec()),
                Full::Away(_) => panic!("{i} is not read yet"),
            })
            .collect()
    }

    fn at(t: i64) -> GraphSourceWatermark {
        let mut w = GraphSourceWatermark::new();
        w.update("l:main", t);
        w
    }

    /// An index another version wrote is not read, and the one built in its
    /// place retires its files.
    #[tokio::test]
    async fn one_of_another_format_goes_with_all_its_files() {
        let store = MemoryContentStore::new();
        let mut index = VectorIndex::new(D, DistanceMetric::Cosine).unwrap();
        index.add("l:main", "d", &[1.0; D]).unwrap();
        let none = VectorChanges::default();
        let old = index.save(&none, at(0), None, &store).await.unwrap();
        let mut head = read_head(&store, old.head()).await.unwrap();
        head.format -= 1;
        let bytes = serde_json::to_vec(&head).unwrap();
        let id = store.put(ContentKind::IndexRoot, &bytes).await.unwrap();
        let read = VectorIndex::load(&store, &id).await;
        assert!(matches!(read, Err(VectorError::InvalidFormat(_))));
        let new = index.save(&none, at(0), Some(&id), &store).await.unwrap();
        let retired: Vec<_> = new.saved.retired.iter().map(|r| &r.id).collect();
        assert_eq!(retired, [&head.segments[0].id, &id]);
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
            let changes = VectorChanges {
                of: of.collect(),
                built: None,
            };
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
            let changes = VectorChanges {
                of: of.collect(),
                built: None,
            };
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

    /// A store that reads parts of files, and counts what is read.
    #[derive(Debug, Default)]
    struct InParts {
        store: MemoryContentStore,
        read: std::sync::atomic::AtomicUsize,
        gone: std::sync::atomic::AtomicBool,
    }

    impl InParts {
        fn read(&self) -> usize {
            self.read.swap(0, std::sync::atomic::Ordering::Relaxed)
        }
    }

    #[async_trait::async_trait]
    impl ContentStore for InParts {
        async fn has(&self, id: &ContentId) -> fluree_db_core::Result<bool> {
            self.store.has(id).await
        }
        async fn get(
            &self,
            id: &ContentId,
        ) -> fluree_db_core::Result<fluree_db_core::ContentBytes> {
            self.store.get(id).await
        }
        async fn get_range(
            &self,
            id: &ContentId,
            range: std::ops::Range<u64>,
        ) -> fluree_db_core::Result<Vec<u8>> {
            use std::sync::atomic::Ordering::Relaxed;
            if range.start > 0 && self.gone.load(Relaxed) {
                return Err(fluree_db_core::Error::not_found("released"));
            }
            let read = self.store.get_range(id, range).await?;
            self.read.fetch_add(read.len(), Relaxed);
            Ok(read)
        }
        fn supports_ranged_reads(&self) -> bool {
            true
        }
        async fn put(&self, kind: ContentKind, bytes: &[u8]) -> fluree_db_core::Result<ContentId> {
            self.store.put(kind, bytes).await
        }
        async fn put_with_id(&self, id: &ContentId, bytes: &[u8]) -> fluree_db_core::Result<()> {
            self.store.put_with_id(id, bytes).await
        }
        async fn release(&self, id: &ContentId) -> fluree_db_core::Result<()> {
            self.store.release(id).await
        }
    }

    /// An index is held by a quarter of it: searches find the same before the
    /// rest is here, reading what they need of it, as do changes and a whole
    /// save; then the rest comes, and one whose files went is read again.
    #[tokio::test]
    async fn an_index_is_searched_before_its_vectors_in_full_are_here() {
        const WIDE: usize = 256;
        let mut rng = StdRng::seed_from_u64(5);
        let mut vector = || -> Vec<f32> { (0..WIDE).map(|_| rng.gen_range(-1.0..1.0)).collect() };
        let parts = Arc::new(InParts::default());
        let store: Arc<dyn ContentStore> = parts.clone();
        let mut index = VectorIndex::new(WIDE, DistanceMetric::Cosine).unwrap();
        for i in 0..5_000 {
            index.add("l:main", &format!("d{i}"), &vector()).unwrap();
        }
        let none = VectorChanges::default;
        let stored = index.save(&none(), at(0), None, &*store).await.unwrap();
        index.saved(stored, none());
        let queries: Vec<Vec<f32>> = (0..5).map(|_| vector()).collect();
        let found = |found: Vec<super::super::VectorSearchResult>| -> Vec<(String, f64)> {
            let each = found.into_iter().map(|r| (r.iri.to_string(), r.score));
            each.collect()
        };
        let whole = 5_000 * WIDE * 4;

        // Nothing fills an index held where no runtime runs.
        let still = std::thread::spawn(|| super::super::HeldVectorIndexes::with_max_mb(64))
            .join()
            .unwrap();
        let newest = |head: &ContentId| std::future::ready(Ok::<_, VectorError>(head.clone()));
        let head = index.head().unwrap().clone();
        let held = still.at("i", &head, newest(&head), &store).await.unwrap();
        let read = parts.read();
        assert!(read < whole / 3, "{read} of {whole} to hold it");
        for q in &queries {
            let here = index.search(q, 10).unwrap();
            assert_eq!(found(held.search(q, 10).await.unwrap()), found(here));
        }
        assert!(held.read().await.wanted(0).is_some());

        // It takes up changes, and is written whole, without them too.
        let of = (4_000..5_000).map(|i| {
            let document = (Arc::from("l:main"), Arc::from(format!("d{i}")));
            (
                document,
                (i % 4 == 0).then(|| index.as_compared(&vector()).unwrap()),
            )
        });
        let changes = VectorChanges {
            of: of.collect(),
            built: None,
        };
        let stored = index.save(&changes, at(1), None, &*store).await.unwrap();
        index.saved(stored, changes);
        let head = index.head().unwrap().clone();
        let held = still.at("i", &head, newest(&head), &store).await.unwrap();
        let anew = {
            let away = held.read().await;
            let saved = away.saved.clone().unwrap();
            assert!(away.wanted(0).is_some());
            drop(away);
            let mut again = VectorIndex::open(&*store, &saved.head).await.unwrap();
            again.saved = None;
            let stored = again.save(&none(), at(1), None, &*store).await.unwrap();
            stored.head().clone()
        };
        let anew = VectorIndex::load(&parts.store, &anew).await.unwrap();
        assert_eq!(all(&anew), all(&index));

        // The rest comes behind it.
        let filled = super::super::HeldVectorIndexes::with_max_mb(64);
        let held = filled.at("i", &head, newest(&head), &store).await.unwrap();
        while held.read().await.wanted(0).is_some() {
            tokio::task::yield_now().await;
        }
        assert_eq!(all(&*held.read().await), all(&index));

        // Files gone, a search fails once, and the index is read again.
        let held = still.at("j", &head, newest(&head), &store).await.unwrap();
        parts.gone.store(true, std::sync::atomic::Ordering::Relaxed);
        held.search(&queries[0], 10).await.unwrap_err();
        parts
            .gone
            .store(false, std::sync::atomic::Ordering::Relaxed);
        parts.read();
        let held = still.at("j", &head, newest(&head), &store).await.unwrap();
        assert!(parts.read() > 0);
        let here = index.search(&queries[0], 10).unwrap();
        assert_eq!(
            found(held.search(&queries[0], 10).await.unwrap()),
            found(here)
        );
    }
}
