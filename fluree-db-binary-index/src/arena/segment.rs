//! A segment of a full-text arena: some texts' words, as an inverted index
//! that is read from storage a page at a time and never changes.
//!
//! An index build writes the texts it changed as a segment of its own, beside
//! those already there, and merges the newest once they come to as much as
//! the one before them ([`merged_from`]), as Lucene keeps its index: what a
//! build costs is what changed, and what a search holds is what it read.
//!
//! Segments add up. A text's `count` in one is how many more facts hold it
//! than before (fewer, below zero), and a term's document frequency the sum
//! of its texts' counts, so an arena's statistics are its segments' summed. A
//! text two segments hold has the same words in both.
//!
//! ## Format (`FTS1`)
//!
//! ```text
//! Header (52 bytes): "FTS1", directory length u32, facts i64, their words i64,
//!   texts u32, then the lengths of the dictionary, postings and texts, u64
//! Directory: the dictionary's blocks (first term, where the block starts,
//!   where its first postings start) and the texts' (first text, where), then
//!   which terms it may hold ([`KeyFilter`]), of their xxh3 hashes: most of
//!   the arenas a search looks a word up in do not hold it
//! Dictionary: terms in order, in blocks of about 4 KB: each the bytes shared
//!   with the term before, the rest, its frequency, and its postings' number,
//!   length, and length of their blocks' bounds
//! Postings: per term, over one block of them, the bounds of each block
//!   (last text, highest frequency, shortest text, length), then the blocks:
//!   128 postings of text, frequency, and the text's length in words
//! Texts: 128 to a block: text, count, length in words
//! ```
//!
//! Numbers are LEB128, texts by the step from the one before.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::io;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

use fluree_db_core::key_filter::KeyFilter;
use fluree_db_core::{ContentId, ContentStore};

use crate::dict::varint::{decode_varint, encode_varint};
use crate::read::leaf_access::RangeReadFetcher;
use crate::read::leaflet_cache::LeafletCache;

const MAGIC: &[u8; 4] = b"FTS1";
pub const HEADER: usize = 52;
/// Postings, or texts, to a block: the granularity at which a search skips.
pub(crate) const BLOCK: usize = 128;
const DICT_BLOCK: usize = 4096;
/// What is read at once, and kept in the shared cache.
const PAGE: u64 = 32 * 1024;
/// Pages read at once by what reads on from the page before.
const PAGES_ON: u64 = 16;
/// The most of a term's postings fetched before they are read.
const POSTINGS_AHEAD: u64 = 8 * PAGE;
/// Reads [`fetch_ahead`] has under way at a time.
const AT_ONCE: usize = 32;
/// What opening one reads; a segment this small is held whole.
const HEAD: u64 = 16 * 1024;
/// Segments are not merged past this: a merge holds what it merges.
pub const MAX_SEGMENT: u64 = 64 << 20;

/// A text that holds a term, how often, and its length in words.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Posting {
    pub id: u32,
    pub tf: u32,
    pub len: u32,
}

/// A text of a segment: how many more facts hold it, and its length in words.
#[derive(Debug, Clone, Copy)]
struct Text {
    id: u32,
    count: i64,
    len: u32,
}

fn invalid(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("FTS1: {what}"))
}

fn zigzag(n: i64) -> u64 {
    ((n << 1) ^ (n >> 63)) as u64
}

fn unzigzag(n: u64) -> i64 {
    (n >> 1) as i64 ^ -((n & 1) as i64)
}

/// The numbers of an encoded part, in turn.
struct Numbers<'a>(&'a [u8], usize);

impl<'a> Numbers<'a> {
    fn u64(&mut self) -> io::Result<u64> {
        decode_varint(self.0, &mut self.1)
    }

    fn u32(&mut self) -> io::Result<u32> {
        u32::try_from(self.u64()?).map_err(|_| invalid("a number out of range"))
    }

    fn bytes(&mut self, len: usize) -> io::Result<&'a [u8]> {
        let end = self.1.checked_add(len).filter(|end| *end <= self.0.len());
        let end = end.ok_or_else(|| invalid("a term cut short"))?;
        let bytes = &self.0[self.1..end];
        self.1 = end;
        Ok(bytes)
    }

    fn done(&self) -> bool {
        self.1 >= self.0.len()
    }
}

// ── Writing ─────────────────────────────────────────────────────────────────

/// A segment being written, from texts in order.
#[derive(Default)]
pub struct SegmentBuilder {
    texts: Vec<Text>,
    terms: BTreeMap<Box<str>, (i64, Vec<Posting>)>,
    postings: usize,
}

impl SegmentBuilder {
    /// Add the text `id`, past any added before, which `count` more facts
    /// hold (fewer, below zero), by how often it holds each of its terms.
    pub fn add(&mut self, id: u32, count: i64, terms: &HashMap<String, u32>) {
        debug_assert!(self.texts.last().is_none_or(|t| t.id < id));
        let len = terms.values().sum();
        self.texts.push(Text { id, count, len });
        self.postings += terms.len();
        for (term, &tf) in terms {
            let posting = Posting { id, tf, len };
            if let Some((df, held)) = self.terms.get_mut(term.as_str()) {
                *df += count;
                held.push(posting);
            } else {
                self.terms
                    .insert(term.as_str().into(), (count, vec![posting]));
            }
        }
    }

    /// How many postings it holds.
    pub fn postings(&self) -> usize {
        self.postings
    }

    pub fn is_empty(&self) -> bool {
        self.texts.is_empty()
    }

    pub fn finish(self) -> Vec<u8> {
        let mut out = Writer::default();
        for (term, (df, postings)) in &self.terms {
            out.term(term, *df, postings);
        }
        out.finish(&self.texts)
    }
}

#[derive(Default)]
struct Writer {
    directory: Vec<u8>,
    blocks: u64,
    dictionary: Vec<u8>,
    block_at: usize,
    last: String,
    postings: Vec<u8>,
    terms: Vec<u64>,
}

/// A term's hash, for the filter of those a segment holds.
fn hashed(term: &str) -> u64 {
    xxhash_rust::xxh3::xxh3_64(term.as_bytes())
}

impl Writer {
    /// The next term, in order, its postings in the order of their texts.
    fn term(&mut self, term: &str, df: i64, postings: &[Posting]) {
        let shared = if self.blocks == 0 || self.dictionary.len() - self.block_at >= DICT_BLOCK {
            self.blocks += 1;
            self.block_at = self.dictionary.len();
            encode_varint(term.len() as u64, &mut self.directory);
            self.directory.extend_from_slice(term.as_bytes());
            encode_varint(self.dictionary.len() as u64, &mut self.directory);
            encode_varint(self.postings.len() as u64, &mut self.directory);
            0
        } else {
            let alike = |(a, b): &(u8, u8)| a == b;
            self.last
                .bytes()
                .zip(term.bytes())
                .take_while(alike)
                .count()
        };
        let from = self.postings.len();
        let bounds = self.list(postings);
        let entry = &mut self.dictionary;
        encode_varint(shared as u64, entry);
        encode_varint((term.len() - shared) as u64, entry);
        entry.extend_from_slice(&term.as_bytes()[shared..]);
        encode_varint(zigzag(df), entry);
        encode_varint(postings.len() as u64, entry);
        encode_varint((self.postings.len() - from) as u64, entry);
        encode_varint(bounds as u64, entry);
        self.last.clear();
        self.last.push_str(term);
        self.terms.push(hashed(term));
    }

    /// One term's postings, and the length of their blocks' bounds.
    fn list(&mut self, postings: &[Posting]) -> usize {
        let (mut bounds, mut blocks) = (Vec::new(), Vec::new());
        let mut before = 0;
        for block in postings.chunks(BLOCK) {
            let (from, first) = (blocks.len(), before);
            for p in block {
                encode_varint(u64::from(p.id - before), &mut blocks);
                encode_varint(u64::from(p.tf), &mut blocks);
                encode_varint(u64::from(p.len), &mut blocks);
                before = p.id;
            }
            let (max_tf, min_len) = bounds_of(block);
            encode_varint(u64::from(before - first), &mut bounds);
            encode_varint(u64::from(max_tf), &mut bounds);
            encode_varint(u64::from(min_len), &mut bounds);
            encode_varint((blocks.len() - from) as u64, &mut bounds);
        }
        if postings.len() <= BLOCK {
            bounds.clear();
        }
        self.postings.extend_from_slice(&bounds);
        self.postings.extend_from_slice(&blocks);
        bounds.len()
    }

    fn finish(self, texts: &[Text]) -> Vec<u8> {
        let mut directory = Vec::with_capacity(self.directory.len() + 16);
        encode_varint(self.blocks, &mut directory);
        directory.extend_from_slice(&self.directory);
        encode_varint(texts.len().div_ceil(BLOCK) as u64, &mut directory);
        let mut held = Vec::new();
        for block in texts.chunks(BLOCK) {
            encode_varint(u64::from(block[0].id), &mut directory);
            encode_varint(held.len() as u64, &mut directory);
            let mut before = block[0].id;
            for t in block {
                encode_varint(u64::from(t.id - before), &mut held);
                encode_varint(zigzag(t.count), &mut held);
                encode_varint(u64::from(t.len), &mut held);
                before = t.id;
            }
        }
        directory.extend(KeyFilter::of(self.terms).bytes());
        let facts: i64 = texts.iter().map(|t| t.count).sum();
        let words: i64 = texts.iter().map(|t| t.count * i64::from(t.len)).sum();
        let body = directory.len() + self.dictionary.len() + self.postings.len() + held.len();
        let mut out = Vec::with_capacity(HEADER + body);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&(directory.len() as u32).to_le_bytes());
        out.extend_from_slice(&facts.to_le_bytes());
        out.extend_from_slice(&words.to_le_bytes());
        out.extend_from_slice(&(texts.len() as u32).to_le_bytes());
        for part in [&self.dictionary, &self.postings, &held] {
            out.extend_from_slice(&(part.len() as u64).to_le_bytes());
        }
        for part in [&directory, &self.dictionary, &self.postings, &held] {
            out.extend_from_slice(part);
        }
        out
    }
}

/// The highest frequency and the shortest text of a block: what bounds the
/// score it can give, for any average length.
fn bounds_of(block: &[Posting]) -> (u32, u32) {
    (
        block.iter().map(|p| p.tf).max().unwrap_or(0),
        block.iter().map(|p| p.len).min().unwrap_or(0),
    )
}

/// Of segments of these sizes, oldest first, where those to merge begin: the
/// newest, and each before them no larger than all after it, so a text is
/// written again only into a segment twice as large.
pub fn merged_from(sizes: &[u64]) -> usize {
    let Some((mut sum, before)) = sizes.split_last().map(|(last, before)| (*last, before)) else {
        return 0;
    };
    let mut from = before.len();
    for size in before.iter().rev() {
        if *size > sum || size + sum > MAX_SEGMENT {
            break;
        }
        sum += size;
        from -= 1;
    }
    from
}

/// `segments` as one, or none if together they hold nothing.
pub fn merge(segments: &[Segment]) -> io::Result<Option<Vec<u8>>> {
    let mut texts = Vec::new();
    for segment in segments {
        for block in 0..segment.texts.len() {
            texts.extend(segment.text_block(block)?);
        }
    }
    texts.sort_unstable_by_key(|t| t.id);
    texts.dedup_by(|next, kept| {
        let same = next.id == kept.id;
        if same {
            kept.count += next.count;
        }
        same
    });
    let gone: Vec<u32> = texts
        .iter()
        .filter(|t| t.count == 0)
        .map(|t| t.id)
        .collect();
    texts.retain(|t| t.count != 0);
    if texts.is_empty() {
        return Ok(None);
    }
    let mut out = Writer::default();
    let mut terms = Vec::with_capacity(segments.len());
    for segment in segments {
        let mut of = Terms::from(segment, 0);
        let next = of.next()?;
        terms.push((of, next));
    }
    while let Some(term) = terms
        .iter()
        .filter_map(|(of, next)| next.as_ref().map(|_| &of.term))
        .min()
        .cloned()
    {
        let (mut df, mut postings) = (0, Vec::new());
        for (of, next) in &mut terms {
            if let Some(entry) = next.take_if(|_| of.term == term) {
                df += entry.df;
                let list = List::of(&of.segment, &entry);
                for block in 0..list.blocks()?.len() {
                    postings.extend_from_slice(&list.block(block)?);
                }
                *next = of.next()?;
            }
        }
        postings.sort_unstable_by_key(|p| p.id);
        postings.dedup_by_key(|p| p.id);
        postings.retain(|p| gone.binary_search(&p.id).is_err());
        if !postings.is_empty() {
            out.term(utf8(&term)?, df, &postings);
        }
    }
    Ok(Some(out.finish(&texts)))
}

// ── Reading ─────────────────────────────────────────────────────────────────

/// Where a segment's bytes are.
enum Source {
    Held(Vec<u8>),
    Stored {
        cs: Arc<dyn ContentStore>,
        cid: ContentId,
        cache: Arc<LeafletCache>,
        len: u64,
    },
}

impl Source {
    fn read(&self, range: Range<u64>) -> io::Result<Cow<'_, [u8]>> {
        if range.is_empty() {
            return Ok(Cow::Borrowed(&[]));
        }
        match self {
            Self::Held(bytes) => bytes
                .get(range.start as usize..range.end as usize)
                .map(Cow::Borrowed)
                .ok_or_else(|| invalid("cut short")),
            Self::Stored { .. } => {
                let mut out = Vec::with_capacity((range.end - range.start) as usize);
                for page in range.start / PAGE..=(range.end - 1) / PAGE {
                    let bytes = self.page(page)?;
                    let of_page = |at: u64| at.saturating_sub(page * PAGE).min(PAGE) as usize;
                    let part = bytes.get(of_page(range.start)..of_page(range.end));
                    out.extend_from_slice(part.ok_or_else(|| invalid("cut short"))?);
                }
                Ok(Cow::Owned(out))
            }
        }
    }

    fn page(&self, page: u64) -> io::Result<Arc<[u8]>> {
        let Self::Stored {
            cs,
            cid,
            cache,
            len,
        } = self
        else {
            return Err(invalid("held whole, not by page"));
        };
        if let Some(bytes) = cache.get_bm25_leaflet(page_key(cid, page)) {
            return Ok(bytes);
        }
        let from = page * PAGE;
        let kept = |page: u64, bytes: &[u8]| {
            let bytes: Arc<[u8]> = bytes.into();
            cache.insert_bm25_leaflet(page_key(cid, page), Arc::clone(&bytes));
            bytes
        };
        let fetcher = crate::read::binary_index_store::ContentStoreRangeFetcher::new(cs.clone());
        if cs.supports_ranged_reads() {
            let before = page.checked_sub(1);
            let reads_on =
                before.is_some_and(|p| cache.get_bm25_leaflet(page_key(cid, p)).is_some());
            let pages = if reads_on { PAGES_ON } else { 1 };
            let to = (from + pages * PAGE).min(*len);
            let bytes = fetcher.fetch_range(cid, from..to)?;
            let mut read = (page..).zip(bytes.chunks(PAGE as usize));
            let asked = read.next().ok_or_else(|| invalid("cut short"))?;
            let asked = kept(asked.0, asked.1);
            for (page, bytes) in read {
                kept(page, bytes);
            }
            return Ok(asked);
        }
        // A store that reads an object whole for any part of it does so once.
        let whole = fetcher.fetch_range(cid, 0..*len)?;
        let mut asked = Err(invalid("cut short"));
        for (n, bytes) in whole.chunks(PAGE as usize).enumerate() {
            let bytes = kept(n as u64, bytes);
            if n as u64 == page {
                asked = Ok(bytes);
            }
        }
        asked
    }
}

/// What the shared cache keeps page `page` of the segment `cid` by.
fn page_key(cid: &ContentId, page: u64) -> u128 {
    let mut of = cid.to_bytes();
    of.extend_from_slice(&page.to_le_bytes());
    LeafletCache::cid_cache_key(&of)
}

/// A part of a segment about to be read.
pub type Part<'a> = (&'a Segment, Range<u64>);

/// Fetch the pages of `parts` that are not in memory side by side, those that
/// follow one another as one, so that reads of many segments do not each wait
/// for storage. What it could not fetch, its read fetches.
#[cfg(not(target_arch = "wasm32"))]
pub fn fetch_ahead<'a>(parts: impl IntoIterator<Item = Part<'a>>) {
    use futures::StreamExt;
    let mut asked = std::collections::HashSet::new();
    let mut runs = Vec::new();
    for (segment, range) in parts {
        let Source::Stored {
            cs,
            cid,
            cache,
            len,
        } = &segment.source
        else {
            continue;
        };
        if range.is_empty() || !cs.supports_ranged_reads() || cs.miss_register().is_some() {
            continue;
        }
        let mut run: Option<Range<u64>> = None;
        for page in range.start / PAGE..=(range.end - 1) / PAGE {
            let key = page_key(cid, page);
            if !asked.insert(key) || cache.get_bm25_leaflet(key).is_some() {
                runs.extend(run.take().map(|run| (cs, cid, cache, *len, run)));
            } else {
                run = Some(run.map_or(page, |run| run.start)..page + 1);
            }
        }
        runs.extend(run.map(|run| (cs, cid, cache, *len, run)));
    }
    // One alone, its read fetches as soon.
    if runs.len() < 2 {
        return;
    }
    // Those on this machine are all begun before the first is waited for; one
    // whose store decrypts on read is read as it reads it.
    let (mut here, mut away) = (Vec::new(), Vec::new());
    for (cs, cid, cache, len, pages) in runs {
        let local = (!cs.costly_local_reads()).then(|| cs.get_local(cid));
        if let Some(Ok(Some(bytes))) = local {
            bytes.read_ahead(pages.start * PAGE..pages.end * PAGE);
            here.push((bytes, cid, cache, pages));
        } else {
            away.push((cs, cid, cache, len, pages));
        }
    }
    for (bytes, cid, cache, pages) in here {
        let of_run = bytes.chunks(PAGE as usize).skip(pages.start as usize);
        for (page, bytes) in pages.zip(of_run) {
            cache.insert_bm25_leaflet(page_key(cid, page), bytes.into());
        }
    }
    if away.is_empty() {
        return;
    }
    let reads: Vec<_> = away
        .into_iter()
        .map(|(cs, cid, cache, len, pages)| {
            let (cs, cid, cache) = (cs.clone(), cid.clone(), cache.clone());
            async move {
                let range = pages.start * PAGE..(pages.end * PAGE).min(len);
                match cs.get_range(&cid, range).await {
                    Ok(bytes) => {
                        for (page, bytes) in pages.zip(bytes.chunks(PAGE as usize)) {
                            cache.insert_bm25_leaflet(page_key(&cid, page), bytes.into());
                        }
                    }
                    Err(error) => tracing::debug!(%cid, %error, "pages not read ahead"),
                }
            }
        })
        .collect();
    let read = crate::read::binary_index_store::run_sync_on_runtime(async move {
        let mut reads = futures::stream::iter(reads).buffer_unordered(AT_ONCE);
        while reads.next().await.is_some() {}
        Ok(())
    });
    if let Err(error) = read {
        tracing::debug!(%error, "pages not read ahead");
    }
}

/// No thread to block: a miss is fetched and the read retried.
#[cfg(target_arch = "wasm32")]
pub fn fetch_ahead<'a>(_: impl IntoIterator<Item = Part<'a>>) {}

/// A block of the dictionary: its first term, where it starts, and where the
/// postings of its terms do.
#[derive(Debug)]
struct DictBlock {
    first: Box<str>,
    at: u64,
    postings: u64,
}

/// A segment, open: its directory held, the rest read as it is asked for.
pub struct Segment {
    source: Source,
    /// Facts that hold its texts, and their words: what it adds to the arena's.
    pub facts: i64,
    pub words: i64,
    text_count: u32,
    dictionary: Vec<DictBlock>,
    /// The terms it may hold: any, for one written before segments said.
    terms: Option<KeyFilter>,
    /// Each block of texts: its first, and where it starts.
    texts: Vec<(u32, u64)>,
    /// Where the dictionary, the postings and the texts start, and the end.
    parts: [u64; 4],
}

impl std::fmt::Debug for Segment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Segment")
            .field("texts", &self.text_count)
            .field("bytes", &self.len())
            .finish()
    }
}

impl Segment {
    /// The segment stored as `cid`: read as far as its directory, the rest by
    /// the page through `cache`.
    pub async fn open(
        cs: Arc<dyn ContentStore>,
        cid: &ContentId,
        cache: Arc<LeafletCache>,
    ) -> io::Result<Self> {
        let read = |to: u64| {
            let (cs, cid) = (cs.clone(), cid.clone());
            async move {
                let read = cs.get_range(&cid, 0..to).await;
                read.map_err(crate::read::binary_index_store::storage_io_error)
            }
        };
        let mut head = read(HEAD).await?;
        let (parts, _) = parts_of(&head)?;
        let len = parts[3];
        if len <= head.len() as u64 {
            return Self::held(head);
        }
        if parts[0] > head.len() as u64 {
            head = read(parts[0]).await?;
        }
        let source = Source::Stored {
            cs,
            cid: cid.clone(),
            cache,
            len,
        };
        Self::of(source, &head)
    }

    /// The segment these bytes are.
    pub fn held(bytes: Vec<u8>) -> io::Result<Self> {
        let mut segment = Self::of(Source::Held(Vec::new()), &bytes)?;
        if segment.len() != bytes.len() as u64 {
            return Err(invalid("cut short"));
        }
        segment.source = Source::Held(bytes);
        Ok(segment)
    }

    fn of(source: Source, head: &[u8]) -> io::Result<Self> {
        let (parts, [facts, words, text_count]) = parts_of(head)?;
        let directory = head.get(HEADER..parts[0] as usize);
        let mut directory = Numbers(directory.ok_or_else(|| invalid("directory cut short"))?, 0);
        let mut dictionary = Vec::new();
        for _ in 0..directory.u64()? {
            let len = directory.u64()? as usize;
            dictionary.push(DictBlock {
                first: utf8(directory.bytes(len)?)?.into(),
                at: directory.u64()?,
                postings: directory.u64()?,
            });
        }
        let mut texts = Vec::new();
        for _ in 0..directory.u64()? {
            texts.push((directory.u32()?, directory.u64()?));
        }
        let rest = &directory.0[directory.1..];
        Ok(Self {
            source,
            facts,
            words,
            text_count: text_count as u32,
            dictionary,
            terms: KeyFilter::from_bytes(rest),
            texts,
            parts,
        })
    }

    /// Its bytes in storage.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> u64 {
        self.parts[3]
    }

    /// How many texts it holds.
    pub fn text_count(&self) -> usize {
        self.text_count as usize
    }

    /// Where its dictionary has `term`, or starts to have what begins with it.
    pub(crate) fn part_of(&self, term: &str) -> Range<u64> {
        let after = self.dictionary.partition_point(|b| &*b.first <= term);
        let at = |block: usize| {
            let block = self.dictionary.get(block);
            block.map_or(self.parts[1], |b| self.parts[0] + b.at)
        };
        at(after.saturating_sub(1))..at(after.max(1))
    }

    /// False only when it does not hold `term`.
    pub(crate) fn may_hold(&self, term: &str) -> bool {
        let terms = self.terms.as_ref();
        terms.is_none_or(|terms| terms.may_hold(hashed(term)))
    }

    /// `term`'s postings, and how many more facts hold it.
    pub(crate) fn find(self: &Arc<Self>, term: &str) -> io::Result<Option<(i64, List)>> {
        if !self.may_hold(term) {
            return Ok(None);
        }
        let after = self.dictionary.partition_point(|b| &*b.first <= term);
        let Some(block) = after.checked_sub(1) else {
            return Ok(None);
        };
        let mut terms = Terms::from(self, block);
        let found = terms.seek(term)?.filter(|_| terms.term == term.as_bytes());
        Ok(found.map(|entry| (entry.df, List::of(self, &entry))))
    }

    /// Its terms from `prefix` on, at the first of them.
    pub(crate) fn from(self: &Arc<Self>, prefix: &str) -> io::Result<At<'_>> {
        let after = self.dictionary.partition_point(|b| &*b.first <= prefix);
        let mut terms = Terms::from(self, after.saturating_sub(1));
        let entry = terms.seek(prefix)?;
        Ok(At {
            segment: self,
            terms,
            entry,
        })
    }

    /// Whether it holds the text `id`.
    pub(crate) fn holds(&self, id: u32) -> io::Result<bool> {
        let after = self.texts.partition_point(|(first, _)| *first <= id);
        let Some(block) = after.checked_sub(1) else {
            return Ok(false);
        };
        Ok(self.text_block(block)?.iter().any(|t| t.id == id))
    }

    fn text_block(&self, block: usize) -> io::Result<Vec<Text>> {
        let (mut id, at) = self.texts[block];
        let end = self.texts.get(block + 1).map(|(_, at)| *at);
        let end = end.map_or(self.parts[3], |at| self.parts[2] + at);
        let bytes = self.source.read(self.parts[2] + at..end)?;
        let mut numbers = Numbers(&bytes, 0);
        let mut texts = Vec::with_capacity(BLOCK);
        while !numbers.done() {
            id += numbers.u32()?;
            let (count, len) = (unzigzag(numbers.u64()?), numbers.u32()?);
            texts.push(Text { id, count, len });
        }
        Ok(texts)
    }
}

/// How long the segment with this header is.
pub fn stored_len(header: &[u8]) -> io::Result<u64> {
    Ok(parts_of(header)?.0[3])
}

/// Where the parts begin and end, and the counts, a header says.
fn parts_of(head: &[u8]) -> io::Result<([u64; 4], [i64; 3])> {
    if head.len() < HEADER || head[..4] != *MAGIC {
        return Err(invalid("not a segment of a full-text arena"));
    }
    let u32_at = |at: usize| u64::from(u32::from_le_bytes(head[at..at + 4].try_into().unwrap()));
    let u64_at = |at: usize| u64::from_le_bytes(head[at..at + 8].try_into().unwrap());
    let mut parts = [HEADER as u64 + u32_at(4), 0, 0, 0];
    for (n, at) in [28, 36, 44].into_iter().enumerate() {
        let end = parts[n].checked_add(u64_at(at));
        parts[n + 1] = end.ok_or_else(|| invalid("a length out of range"))?;
    }
    Ok((
        parts,
        [u64_at(8) as i64, u64_at(16) as i64, u32_at(24) as i64],
    ))
}

pub(crate) fn utf8(bytes: &[u8]) -> io::Result<&str> {
    std::str::from_utf8(bytes).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

/// A term of a segment, and those after it.
pub(crate) struct At<'a> {
    segment: &'a Arc<Segment>,
    terms: Terms<'a>,
    entry: Option<Entry>,
}

impl At<'_> {
    /// The term it is at: none past the last.
    pub(crate) fn term(&self) -> Option<&[u8]> {
        self.entry.as_ref().map(|_| &*self.terms.term)
    }

    /// The term's postings.
    pub(crate) fn list(&self) -> Option<List> {
        let entry = self.entry.as_ref()?;
        Some(List::of(self.segment, entry))
    }

    /// How many more facts hold the term.
    pub(crate) fn df(&self) -> i64 {
        self.entry.as_ref().map_or(0, |entry| entry.df)
    }

    pub(crate) fn step(&mut self) -> io::Result<()> {
        self.entry = self.terms.next()?;
        Ok(())
    }
}

/// What the dictionary says of a term.
struct Entry {
    df: i64,
    count: u32,
    /// Its postings, from the start of the segment's.
    at: u64,
    len: u64,
    bounds: u64,
}

/// A segment's terms in order, from a block on: `term` is the one it is at.
struct Terms<'a> {
    segment: &'a Segment,
    next_block: usize,
    bytes: Cow<'a, [u8]>,
    pos: usize,
    term: Vec<u8>,
    postings: u64,
}

impl<'a> Terms<'a> {
    fn from(segment: &'a Segment, block: usize) -> Self {
        Self {
            segment,
            next_block: block,
            bytes: Cow::Borrowed(&[]),
            pos: 0,
            term: Vec::new(),
            postings: 0,
        }
    }

    fn next(&mut self) -> io::Result<Option<Entry>> {
        self.first(|_, _| true)
    }

    /// The next term that is `target` or after it. Terms before it are passed
    /// by what they share with the one before, none put together: one that
    /// shares more with it than it with `target` is before `target` as it is,
    /// one that shares less is after.
    fn seek(&mut self, target: &str) -> io::Result<Option<Entry>> {
        let target = target.as_bytes();
        // How much of `target` the last term passed begins with.
        let mut same = 0;
        self.term = target.to_vec();
        self.first(|shared, rest| {
            // Each block begins anew.
            same = if shared == 0 { 0 } else { same };
            if shared != same {
                return shared < same;
            }
            let wanted = &target[same..];
            same += rest.iter().zip(wanted).take_while(|(a, b)| a == b).count();
            rest >= wanted
        })
    }

    /// The next term `wanted` of how much it shares with the term before, and
    /// the rest of it; `term` then begins with what it shares.
    fn first(&mut self, mut wanted: impl FnMut(usize, &[u8]) -> bool) -> io::Result<Option<Entry>> {
        loop {
            if self.pos >= self.bytes.len() {
                let (from, blocks) = (self.segment.parts[0], &self.segment.dictionary);
                let Some(block) = blocks.get(self.next_block) else {
                    return Ok(None);
                };
                let end = blocks.get(self.next_block + 1);
                let end = end.map_or(self.segment.parts[1], |b| from + b.at);
                self.bytes = self.segment.source.read(from + block.at..end)?;
                (self.pos, self.postings) = (0, block.postings);
                self.next_block += 1;
            }
            let mut numbers = Numbers(&self.bytes, self.pos);
            let (shared, rest) = (numbers.u64()? as usize, numbers.u64()? as usize);
            let rest = numbers.bytes(rest)?;
            let (df, count) = (unzigzag(numbers.u64()?), numbers.u32()?);
            let (at, len, bounds) = (self.postings, numbers.u64()?, numbers.u64()?);
            self.pos = numbers.1;
            self.postings += len;
            if wanted(shared, rest) {
                self.term.truncate(shared);
                self.term.extend_from_slice(rest);
                return Ok(Some(Entry {
                    df,
                    count,
                    at,
                    len,
                    bounds,
                }));
            }
        }
    }
}

/// A block of a term's postings: its last text, what bounds its scores, and
/// where it is.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Block {
    pub last: u32,
    pub max_tf: u32,
    pub min_len: u32,
    at: u64,
    len: u64,
}

/// One term's postings in one segment.
#[derive(Debug)]
pub struct List<S = Arc<Segment>> {
    pub(crate) segment: S,
    count: u32,
    at: u64,
    len: u64,
    bounds: u64,
    /// Its blocks; a lone block with its postings, whose bounds are theirs.
    read: OnceLock<(Vec<Block>, Vec<Posting>)>,
}

impl<S: std::ops::Deref<Target = Segment> + Clone> List<S> {
    fn of(segment: &S, entry: &Entry) -> Self {
        Self {
            segment: segment.clone(),
            count: entry.count,
            at: segment.parts[1] + entry.at,
            len: entry.len,
            bounds: entry.bounds,
            read: OnceLock::new(),
        }
    }

    /// Where its first postings are, and what bounds its blocks.
    pub(crate) fn part(&self) -> Range<u64> {
        self.at..self.at + self.len.min(POSTINGS_AHEAD.max(self.bounds))
    }

    fn read(&self) -> io::Result<&(Vec<Block>, Vec<Posting>)> {
        if self.read.get().is_none() {
            let read = if self.bounds == 0 {
                let postings = self.decoded(0, self.len, 0)?;
                let (max_tf, min_len) = bounds_of(&postings);
                let last = postings.last().map(|p| Block {
                    last: p.id,
                    max_tf,
                    min_len,
                    at: 0,
                    len: self.len,
                });
                (last.into_iter().collect(), postings)
            } else {
                let bytes = self.segment.source.read(self.at..self.at + self.bounds)?;
                let mut numbers = Numbers(&bytes, 0);
                let mut blocks = Vec::with_capacity((self.count as usize).div_ceil(BLOCK));
                let (mut last, mut at) = (0, self.bounds);
                while !numbers.done() {
                    last += numbers.u32()?;
                    let (max_tf, min_len) = (numbers.u32()?, numbers.u32()?);
                    let len = numbers.u64()?;
                    blocks.push(Block {
                        last,
                        max_tf,
                        min_len,
                        at,
                        len,
                    });
                    at += len;
                }
                (blocks, Vec::new())
            };
            // Another reader may have read them meanwhile: the same.
            let _ = self.read.set(read);
        }
        Ok(self.read.get().expect("read just now"))
    }

    pub(crate) fn blocks(&self) -> io::Result<&[Block]> {
        Ok(&self.read()?.0)
    }

    /// The postings of block `n`.
    pub(crate) fn block(&self, n: usize) -> io::Result<Cow<'_, [Posting]>> {
        let (blocks, postings) = self.read()?;
        if !postings.is_empty() {
            return Ok(Cow::Borrowed(postings));
        }
        let before = n.checked_sub(1).map_or(0, |b| blocks[b].last);
        self.decoded(blocks[n].at, blocks[n].len, before)
            .map(Cow::Owned)
    }

    fn decoded(&self, at: u64, len: u64, mut id: u32) -> io::Result<Vec<Posting>> {
        let bytes = self.segment.source.read(self.at + at..self.at + at + len)?;
        let mut numbers = Numbers(&bytes, 0);
        let mut postings = Vec::with_capacity(BLOCK.min(self.count as usize));
        while !numbers.done() {
            id += numbers.u32()?;
            let (tf, len) = (numbers.u32()?, numbers.u32()?);
            postings.push(Posting { id, tf, len });
        }
        Ok(postings)
    }

    /// The posting of the text `id`, if it holds the term.
    pub(crate) fn posting(&self, id: u32) -> io::Result<Option<Posting>> {
        let blocks = self.blocks()?;
        let n = blocks.partition_point(|b| b.last < id);
        if n == blocks.len() {
            return Ok(None);
        }
        let block = self.block(n)?;
        Ok(block
            .binary_search_by_key(&id, |p| p.id)
            .ok()
            .map(|i| block[i]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(text: &str) -> HashMap<String, u32> {
        let mut terms = HashMap::new();
        for word in text.split_whitespace() {
            *terms.entry(word.to_string()).or_default() += 1;
        }
        terms
    }

    fn segment(texts: &[(u32, i64, &str)]) -> Vec<u8> {
        let mut builder = SegmentBuilder::default();
        for (id, count, text) in texts {
            builder.add(*id, *count, &words(text));
        }
        builder.finish()
    }

    fn merged(segments: &[&Vec<u8>]) -> Option<Vec<u8>> {
        let open = |bytes: &&Vec<u8>| Segment::held((*bytes).clone()).unwrap();
        merge(&segments.iter().map(open).collect::<Vec<_>>()).unwrap()
    }

    /// What a search reads of many segments is fetched before it is read, and
    /// a long list by many pages at a time.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn terms_read_ahead_are_not_fetched_again() {
        use crate::read::binary_index_store::tests::CountingContentStore;
        let store = CountingContentStore::new();
        let cache = Arc::new(LeafletCache::with_max_mb(64));
        let mut segments = Vec::new();
        for n in 0..5 {
            let mut builder = SegmentBuilder::default();
            for id in 0..60_000 {
                builder.add(id * 7 + n, 1, &words(&format!("river w{id} x{}", id % 40)));
            }
            let kind = fluree_db_core::ContentKind::IndexLeaf;
            let cid = store.put(kind, &builder.finish()).await.unwrap();
            let cs: Arc<dyn ContentStore> = Arc::new(store.clone());
            let segment = Segment::open(cs, &cid, cache.clone()).await.unwrap();
            segments.push(Arc::new(segment));
        }
        let read = |list: &List| -> usize {
            let blocks = 0..list.blocks().unwrap().len();
            blocks.map(|n| list.block(n).unwrap().len()).sum()
        };
        let opened = store.range_calls();
        fetch_ahead(segments.iter().map(|s| (&**s, s.part_of("x7"))));
        let ahead = store.range_calls();
        assert!(ahead > opened);
        let lists: Vec<_> = segments
            .iter()
            .map(|s| s.find("x7").unwrap().unwrap().1)
            .collect();
        assert_eq!(store.range_calls(), ahead, "their dictionaries are here");
        fetch_ahead(lists.iter().map(|l| (&*l.segment, l.part())));
        let ahead = store.range_calls();
        assert!(lists.iter().all(|l| read(l) == 1_500));
        assert_eq!(store.range_calls(), ahead, "their postings are here");

        let (_, long) = segments[0].find("river").unwrap().unwrap();
        let before = store.range_calls();
        assert_eq!(read(&long), 60_000);
        let (pages, reads) = (long.len / PAGE, store.range_calls() - before);
        assert!(
            reads as u64 <= 3 + pages / 8,
            "{reads} reads of {pages} pages"
        );
    }

    /// Terms over many blocks that begin alike, each and what is just before
    /// or after it sought: what is found is what reading them all finds.
    #[test]
    fn a_term_is_sought_as_reading_them_all_finds_it() {
        let parts = &["", "a", "ab", "é", "ö", "street", "strasse", "z"];
        let terms: BTreeMap<String, i64> = (0..parts.len().pow(4))
            .map(|n| (0..4).map(move |at| parts[n / parts.len().pow(at) % parts.len()]))
            .map(|parts| (parts.collect::<String>(), 1))
            .collect();
        let mut out = Writer::default();
        for (n, term) in terms.keys().enumerate() {
            let posting = Posting {
                id: n as u32,
                tf: 1,
                len: 1,
            };
            out.term(term, 1, &[posting]);
        }
        let segment = Arc::new(Segment::held(out.finish(&[])).unwrap());
        assert!(segment.dictionary.len() > 3);
        let others = (0..1000).filter(|n| segment.may_hold(&format!("other{n}")));
        assert!(others.count() < 30);
        for (n, term) in terms.keys().enumerate() {
            let (_, list) = segment.find(term).unwrap().unwrap();
            assert_eq!(list.block(0).unwrap()[0].id, n as u32, "{term}");
            for near in [
                format!("{term}b"),
                format!("{term}\u{1}"),
                format!("{term}zz"),
            ] {
                let found = segment.find(&near).unwrap().is_some();
                assert_eq!(found, terms.contains_key(&near), "{near}");
            }
            if n % 7 == 0 {
                let mut begun = Vec::new();
                let mut at = segment.from(term).unwrap();
                while let Some(t) = at.term().filter(|t| t.starts_with(term.as_bytes())) {
                    begun.push(utf8(t).unwrap().to_string());
                    at.step().unwrap();
                }
                let all = terms.keys().filter(|t| t.starts_with(term.as_str()));
                assert!(begun.iter().eq(all), "{term}");
            }
        }
    }

    #[test]
    fn segments_merged_are_the_one_built_at_once() {
        let first = segment(&[
            (2, 1, "ferry terminal"),
            (5, 1, "north ferry"),
            (9, 2, "north"),
        ]);
        // Text 5 is no longer held, 9 once more, and there are new ones between.
        let second = segment(&[
            (3, 1, "ferry north ferry"),
            (5, -1, "north ferry"),
            (9, 1, "north"),
        ]);
        let once = segment(&[
            (2, 1, "ferry terminal"),
            (3, 1, "ferry north ferry"),
            (9, 3, "north"),
        ]);
        assert_eq!(merged(&[&first, &second]), Some(once));
        let undone = segment(&[(2, -1, "ferry terminal")]);
        let only = segment(&[(2, 1, "ferry terminal")]);
        assert_eq!(
            merged(&[&only, &undone]),
            None,
            "nothing left is no segment"
        );
    }

    #[test]
    fn a_text_is_written_again_only_into_a_segment_twice_as_large() {
        assert_eq!(merged_from(&[]), 0);
        assert_eq!(merged_from(&[10]), 0);
        assert_eq!(merged_from(&[100, 10]), 1, "far larger than what follows");
        assert_eq!(merged_from(&[100, 40, 20, 20]), 1);
        assert_eq!(merged_from(&[100, 50, 25, 25]), 0);
        assert_eq!(
            merged_from(&[MAX_SEGMENT, MAX_SEGMENT]),
            1,
            "past the most one holds"
        );
        // A thousand builds of the same size: few segments, each text written few times.
        let (mut sizes, mut written) = (Vec::<u64>::new(), 0);
        for _ in 0..1000 {
            sizes.push(1);
            let from = merged_from(&sizes);
            let sum = sizes.drain(from..).sum();
            written += sum;
            sizes.push(sum);
        }
        assert!(sizes.len() <= 10, "{sizes:?}");
        assert!(written <= 1000 * 11, "{written}");
    }

    /// A segment from before they said which terms they may hold is read.
    #[test]
    fn a_segment_that_does_not_say_what_it_may_hold_is_read() {
        let mut bytes = segment(&[(1, 1, "one two three")]);
        let (parts, _) = parts_of(&bytes).unwrap();
        let filter = KeyFilter::of(["one", "two", "three"].map(hashed).to_vec());
        let filter: Vec<u8> = filter.bytes().collect();
        let end = parts[0] as usize;
        let from = end - filter.len();
        assert_eq!(bytes.drain(from..end).collect::<Vec<_>>(), filter);
        bytes[4..8].copy_from_slice(&((from - HEADER) as u32).to_le_bytes());
        let segment = Arc::new(Segment::held(bytes).unwrap());
        assert!(segment.terms.is_none());
        assert!(segment.find("two").unwrap().is_some());
        assert!(segment.find("four").unwrap().is_none());
    }

    #[test]
    fn what_is_no_segment_is_refused() {
        let whole = segment(&[(1, 1, "one two three")]);
        assert!(Segment::held(b"FTA1".to_vec()).is_err());
        assert!(Segment::held(whole[..whole.len() - 1].to_vec()).is_err());
        assert!(Segment::held(whole).is_ok());
    }
}
