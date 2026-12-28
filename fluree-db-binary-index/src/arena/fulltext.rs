//! Per-predicate fulltext Bag-of-Words arena for BM25 scoring.
//!
//! ## Document model
//!
//! The "document" unit for BM25 is a single asserted `(s, p, o)` triple at
//! head. A string shared by N subjects contributes N documents, tracked via
//! `triple_count` on each `DocBoW` entry.
//!
//! ## On-disk format (FTA1)
//!
//! ```text
//! Header (28 bytes):
//!   magic:      [u8; 4]   = "FTA1"
//!   version:    u8        = 1
//!   pad:        [u8; 3]   = 0
//!   term_count: u32 LE
//!   doc_count:  u32 LE    (number of DocBoW entries, not N)
//!   n:          u32 LE    (total triples = Σ triple_count)
//!   sum_dl:     u64 LE    (Σ triple_count × doc_len for avgdl)
//!
//! Term dictionary:
//!   for each term: term_len(u16 LE), term_bytes([u8; term_len])
//!   Terms are sorted lexicographically.
//!
//! Document BoW section:
//!   for each doc: string_id(u32 LE), triple_count(u32 LE), doc_len(u32 LE),
//!                 bow_count(u16 LE),
//!                 [(term_id(u32 LE), tf(u16 LE)); bow_count]
//!   Sorted by string_id.
//!
//! DF section:
//!   [df(u32 LE); term_count]
//! ```
//!
//! One content-addressed FTA1 blob per `(g_id, p_id)`.

use std::collections::BTreeMap;

use super::postings::Postings;
use std::io;

/// Magic bytes for the fulltext arena.
const FTA_MAGIC: [u8; 4] = *b"FTA1";

/// Wire format version.
const FTA_VERSION: u8 = 1;

/// Header size: magic(4) + version(1) + pad(3) + term_count(4) + doc_count(4) + n(4) + sum_dl(8) = 28.
const FTA_HEADER_LEN: usize = 28;

/// BM25 parameters (Okapi BM25, standard defaults).
const K1: f64 = 1.2;
const B: f64 = 0.75;

/// The bag of words of one string dictionary entry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DocBoW<'a> {
    /// Number of asserted triples using this string_id at head.
    pub triple_count: u32,
    /// Document length: sum of all TF counts (total tokens after analysis).
    pub doc_len: u32,
    /// The terms it holds, in order, and how often it holds each.
    pub term_ids: &'a [u32],
    pub tfs: &'a [u16],
}

impl<'a> DocBoW<'a> {
    /// How often it holds `term_id`, if it does.
    pub fn tf(&self, term_id: u32) -> Option<u16> {
        self.term_ids
            .binary_search(&term_id)
            .ok()
            .map(|i| self.tfs[i])
    }

    /// Its terms, each with how often it holds it.
    pub fn terms(&self) -> impl Iterator<Item = (u32, u16)> + 'a {
        self.term_ids.iter().copied().zip(self.tfs.iter().copied())
    }
}

/// Every document's bag of words, end to end in string-id order: a name is a
/// few words, so what a map keeps for an entry is several times the entry.
#[derive(Debug, Clone, Default)]
struct Docs {
    ids: Vec<u32>,
    triple_counts: Vec<u32>,
    lens: Vec<u32>,
    /// Where each document's terms end; they begin where the one before ends.
    ends: Vec<u32>,
    term_ids: Vec<u32>,
    tfs: Vec<u16>,
}

impl Docs {
    fn with_capacity(docs: usize) -> Self {
        Self {
            ids: Vec::with_capacity(docs),
            triple_counts: Vec::with_capacity(docs),
            lens: Vec::with_capacity(docs),
            ends: Vec::with_capacity(docs),
            ..Self::default()
        }
    }

    fn at(&self, n: usize) -> DocBoW<'_> {
        let from = n.checked_sub(1).map_or(0, |before| self.ends[before]) as usize;
        let terms = from..self.ends[n] as usize;
        DocBoW {
            triple_count: self.triple_counts[n],
            doc_len: self.lens[n],
            term_ids: &self.term_ids[terms.clone()],
            tfs: &self.tfs[terms],
        }
    }

    fn get(&self, string_id: u32) -> Option<DocBoW<'_>> {
        self.ids.binary_search(&string_id).ok().map(|n| self.at(n))
    }

    fn iter(&self) -> impl Iterator<Item = (u32, DocBoW<'_>)> {
        self.ids.iter().enumerate().map(|(n, &id)| (id, self.at(n)))
    }

    /// Append a document past every one held.
    fn push(&mut self, string_id: u32, doc: DocBoW<'_>) {
        self.ids.push(string_id);
        self.triple_counts.push(doc.triple_count);
        self.lens.push(doc.doc_len);
        self.term_ids.extend_from_slice(doc.term_ids);
        self.tfs.extend_from_slice(doc.tfs);
        self.ends.push(self.term_ids.len() as u32);
    }

    /// Give back what growing took and nothing uses.
    fn settle(&mut self) {
        self.term_ids.shrink_to_fit();
        self.tfs.shrink_to_fit();
    }
}

/// A sorted term dictionary, end to end: a term's id is its place.
#[derive(Debug, Clone, Default)]
struct Terms {
    text: String,
    ends: Vec<u32>,
}

impl Terms {
    fn len(&self) -> usize {
        self.ends.len()
    }

    fn start(&self, n: usize) -> usize {
        n.checked_sub(1).map_or(0, |before| self.ends[before]) as usize
    }

    fn get(&self, n: usize) -> &str {
        &self.text[self.start(n)..self.ends[n] as usize]
    }

    fn iter(&self) -> impl Iterator<Item = &str> {
        (0..self.len()).map(|n| self.get(n))
    }

    /// The first term, of those from `low` on, that `before` does not hold
    /// for: as a slice's own, `before` holds for a run of them, then for none.
    fn partition_point(&self, mut low: usize, before: impl Fn(&str) -> bool) -> usize {
        let mut high = self.len();
        while low < high {
            let mid = low + (high - low) / 2;
            if before(self.get(mid)) {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        low
    }

    /// Where `term` is, or where it would go.
    fn find(&self, term: &str) -> Result<usize, usize> {
        let n = self.partition_point(0, |t| t < term);
        if n < self.len() && self.get(n) == term {
            Ok(n)
        } else {
            Err(n)
        }
    }

    fn insert(&mut self, n: usize, term: &str) {
        let start = self.start(n);
        self.text.insert_str(start, term);
        for end in &mut self.ends[n..] {
            *end += term.len() as u32;
        }
        self.ends.insert(n, (start + term.len()) as u32);
    }
}

/// A document while its arena is built: how many triples hold it, and its
/// bag of words.
#[derive(Debug, Clone)]
struct Edit {
    triple_count: u32,
    term_ids: Vec<u32>,
    tfs: Vec<u16>,
}

/// Corpus-level statistics for BM25 scoring.
#[derive(Debug, Clone)]
pub struct CorpusStats {
    /// Total triple count: Σ triple_count across all docs.
    pub n: u32,
    /// Sum of (triple_count × doc_len) for avgdl computation.
    pub sum_dl: u64,
    /// Document frequency per term_id: Σ triple_count for strings containing the term.
    pub df: Vec<u32>,
}

/// In-memory fulltext arena for one `(g_id, p_id)` pair.
#[derive(Debug, Clone)]
pub struct FulltextArena {
    /// Term dictionary: term_id → term string (sorted lexicographically).
    terms: Terms,
    /// Per-string BoW: string_id → DocBoW.
    docs: Docs,
    /// What has changed since [`Self::finalize_stats`], by string_id: it
    /// merges them into `docs`. Empty in an arena being read.
    edits: BTreeMap<u32, Edit>,
    /// Corpus-level BM25 statistics.
    stats: CorpusStats,
    /// Its inverted index, derived once read ([`Self::postings`]).
    postings: std::sync::OnceLock<std::sync::Arc<Postings>>,
}

impl FulltextArena {
    /// Create a new empty arena.
    pub fn new() -> Self {
        Self {
            terms: Terms::default(),
            docs: Docs::default(),
            edits: BTreeMap::new(),
            stats: CorpusStats {
                n: 0,
                sum_dl: 0,
                df: Vec::new(),
            },
            postings: std::sync::OnceLock::new(),
        }
    }

    /// Its inverted index, for top-k search: derived from its documents the
    /// first time it is asked for, then kept with it.
    pub fn postings(&self) -> &Postings {
        self.postings
            .get_or_init(|| std::sync::Arc::new(Postings::build(self)))
    }

    /// Look up or insert a term, returning its term_id.
    ///
    /// Terms must be inserted in sorted order during the build phase.
    /// After building, use `term_id()` for read-only lookups.
    pub fn get_or_insert_term(&mut self, term: &str) -> u32 {
        self.postings = std::sync::OnceLock::new();
        let found = self.terms.find(term);
        if let Err(n) = found {
            self.terms.insert(n, term);
        }
        let (Ok(n) | Err(n)) = found;
        n as u32
    }

    /// This arena with `terms` in its dictionary too, its documents saying
    /// their terms by the ids those then have.
    pub fn with_terms(&self, terms: std::collections::BTreeSet<String>) -> Self {
        let mut all = Terms::default();
        let mut ids = Vec::with_capacity(self.terms.len());
        let mut add = |term: &str| {
            all.text.push_str(term);
            all.ends.push(all.text.len() as u32);
            all.ends.len() as u32 - 1
        };
        let mut new = terms
            .iter()
            .map(String::as_str)
            .filter(|t| self.terms.find(t).is_err())
            .peekable();
        for held in self.terms.iter() {
            while let Some(term) = new.next_if(|t| *t < held) {
                add(term);
            }
            ids.push(add(held));
        }
        new.for_each(|term| {
            add(term);
        });
        // Both dictionaries are sorted, so a document's terms stay in order.
        let mut docs = self.docs.clone();
        for id in &mut docs.term_ids {
            *id = ids[*id as usize];
        }
        Self {
            terms: all,
            docs,
            edits: self.edits.clone(),
            stats: self.stats.clone(),
            postings: std::sync::OnceLock::new(),
        }
    }

    /// The document `string_id`, to change it: as it is held, if it is.
    fn edit(&mut self, string_id: u32) -> std::collections::btree_map::Entry<'_, u32, Edit> {
        self.postings = std::sync::OnceLock::new();
        if !self.edits.contains_key(&string_id) {
            if let Some(doc) = self.docs.get(string_id) {
                let held = Edit {
                    triple_count: doc.triple_count,
                    term_ids: doc.term_ids.to_vec(),
                    tfs: doc.tfs.to_vec(),
                };
                self.edits.insert(string_id, held);
            }
        }
        self.edits.entry(string_id)
    }

    /// Insert or increment a string's BoW on assertion.
    ///
    /// `bow` is the analyzed term frequencies: `(term_id, tf)` pairs,
    /// sorted by term_id. Call `get_or_insert_term()` first for each term.
    pub fn inc_string(&mut self, string_id: u32, bow: &[(u32, u16)]) {
        self.edit(string_id)
            .and_modify(|d| d.triple_count += 1)
            .or_insert_with(|| {
                let (term_ids, tfs) = bow.iter().copied().unzip();
                Edit {
                    triple_count: 1,
                    term_ids,
                    tfs,
                }
            });
    }

    /// Decrement a string's triple count on retraction. One no triple holds
    /// is no document.
    pub fn dec_string(&mut self, string_id: u32) {
        self.edit(string_id)
            .and_modify(|d| d.triple_count = d.triple_count.saturating_sub(1));
    }

    /// Merge what has changed into the documents, and recompute corpus-level
    /// stats from them.
    ///
    /// Must be called after all inc/dec operations are complete
    /// (i.e., after processing all entries from the commit chain): a read
    /// sees the documents as they were at the last call.
    pub fn finalize_stats(&mut self) {
        let edits = std::mem::take(&mut self.edits);
        if !edits.is_empty() {
            let held = std::mem::take(&mut self.docs);
            let mut docs = Docs::with_capacity(held.ids.len() + edits.len());
            let push = |docs: &mut Docs, id: u32, edit: &Edit| {
                if edit.triple_count > 0 {
                    docs.push(
                        id,
                        DocBoW {
                            triple_count: edit.triple_count,
                            doc_len: edit.tfs.iter().map(|&tf| u32::from(tf)).sum(),
                            term_ids: &edit.term_ids,
                            tfs: &edit.tfs,
                        },
                    );
                }
            };
            let mut edits = edits.iter().peekable();
            for (n, &id) in held.ids.iter().enumerate() {
                while let Some((&new, edit)) = edits.next_if(|(&e, _)| e < id) {
                    push(&mut docs, new, edit);
                }
                match edits.next_if(|(&e, _)| e == id) {
                    Some((_, edit)) => push(&mut docs, id, edit),
                    None => docs.push(id, held.at(n)),
                }
            }
            for (&new, edit) in edits {
                push(&mut docs, new, edit);
            }
            docs.settle();
            self.docs = docs;
        }

        let mut n: u32 = 0;
        let mut sum_dl: u64 = 0;
        let mut df = vec![0u32; self.terms.len()];
        for (_, doc) in self.docs.iter() {
            n += doc.triple_count;
            sum_dl += u64::from(doc.triple_count) * u64::from(doc.doc_len);
            for &term_id in doc.term_ids {
                if let Some(df) = df.get_mut(term_id as usize) {
                    *df += doc.triple_count;
                }
            }
        }

        self.stats = CorpusStats { n, sum_dl, df };
    }

    /// Look up a term_id by string (binary search).
    pub fn term_id(&self, term: &str) -> Option<u32> {
        self.terms.find(term).ok().map(|n| n as u32)
    }

    /// Get the BoW for a given string_id.
    pub fn doc_bow(&self, string_id: u32) -> Option<DocBoW<'_>> {
        self.docs.get(string_id)
    }

    /// Corpus stats.
    pub fn stats(&self) -> &CorpusStats {
        &self.stats
    }

    /// The term whose id is `id`.
    pub fn term(&self, id: u32) -> &str {
        self.terms.get(id as usize)
    }

    /// The ids of the terms that begin with `prefix`: a range, as the term
    /// dictionary is sorted.
    pub fn terms_with_prefix(&self, prefix: &str) -> std::ops::Range<u32> {
        let start = self.terms.partition_point(0, |t| t < prefix);
        let end = self.terms.partition_point(start, |t| t.starts_with(prefix));
        start as u32..end as u32
    }

    /// How many terms its dictionary holds.
    pub fn term_count(&self) -> usize {
        self.terms.len()
    }

    /// Number of document entries (unique string_ids with triple_count > 0).
    pub fn doc_count(&self) -> usize {
        self.docs.ids.len()
    }

    /// Whether the arena has any documents.
    pub fn is_empty(&self) -> bool {
        self.docs.ids.is_empty()
    }

    /// Iterator over all (string_id, DocBoW) entries.
    pub fn docs(&self) -> impl Iterator<Item = (u32, DocBoW<'_>)> {
        self.docs.iter()
    }

    /// Compute BM25 score for a string given query term IDs.
    ///
    /// Returns 0.0 if the string_id is not in the arena or has no matching terms.
    pub fn score_bm25(&self, string_id: u32, query_term_ids: &[u32]) -> f64 {
        let doc = match self.docs.get(string_id) {
            Some(d) => d,
            None => return 0.0,
        };

        let n = self.stats.n as f64;
        if n == 0.0 {
            return 0.0;
        }
        let avgdl = self.stats.sum_dl as f64 / n;
        let dl = doc.doc_len as f64;

        let mut score = 0.0;
        for &qt_id in query_term_ids {
            // Look up term frequency in this document
            let Some(tf) = doc.tf(qt_id).map(f64::from) else {
                continue;
            };
            // Document frequency for this term
            let df = self.stats.df.get(qt_id as usize).copied().unwrap_or(0) as f64;
            // IDF: ln((N - df + 0.5) / (df + 0.5) + 1)
            let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
            // TF saturation
            let tf_norm = (tf * (K1 + 1.0)) / (tf + K1 * (1.0 - B + B * dl / avgdl));
            score += idf * tf_norm;
        }
        score
    }

    // ========================================================================
    // Serialization (FTA1 format)
    // ========================================================================

    /// Encode to the binary FTA1 wire format.
    pub fn encode(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(FTA_HEADER_LEN + self.terms.len() * 16);

        // Header
        buf.extend_from_slice(&FTA_MAGIC);
        buf.push(FTA_VERSION);
        buf.extend_from_slice(&[0u8; 3]); // pad
        buf.extend_from_slice(&(self.terms.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(self.docs.ids.len() as u32).to_le_bytes());
        buf.extend_from_slice(&self.stats.n.to_le_bytes());
        buf.extend_from_slice(&self.stats.sum_dl.to_le_bytes());

        // Term dictionary (sorted)
        for term in self.terms.iter() {
            let bytes = term.as_bytes();
            buf.extend_from_slice(&(bytes.len() as u16).to_le_bytes());
            buf.extend_from_slice(bytes);
        }

        // Document BoW (sorted by string_id)
        for (string_id, doc) in self.docs.iter() {
            buf.extend_from_slice(&string_id.to_le_bytes());
            buf.extend_from_slice(&doc.triple_count.to_le_bytes());
            buf.extend_from_slice(&doc.doc_len.to_le_bytes());
            buf.extend_from_slice(&(doc.term_ids.len() as u16).to_le_bytes());
            for (term_id, tf) in doc.terms() {
                buf.extend_from_slice(&term_id.to_le_bytes());
                buf.extend_from_slice(&tf.to_le_bytes());
            }
        }

        // DF section
        for &df in &self.stats.df {
            buf.extend_from_slice(&df.to_le_bytes());
        }

        buf
    }

    /// Decode from the binary FTA1 wire format.
    pub fn decode(data: &[u8]) -> Result<Self, io::Error> {
        if data.len() < FTA_HEADER_LEN {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "FTA1: data too short for header",
            ));
        }
        if data[0..4] != FTA_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("FTA1: bad magic {:?}", &data[0..4]),
            ));
        }
        let version = data[4];
        if version != FTA_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("FTA1: unsupported version {version}"),
            ));
        }

        let mut pos = 8; // skip magic(4) + version(1) + pad(3)
        let term_count = read_u32(data, &mut pos)? as usize;
        let doc_count = read_u32(data, &mut pos)? as usize;
        let n = read_u32(data, &mut pos)?;
        let sum_dl = read_u64(data, &mut pos)?;

        // Term dictionary
        let mut terms = Terms::default();
        for _ in 0..term_count {
            let len = read_u16(data, &mut pos)? as usize;
            if pos + len > data.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "FTA1: term data truncated",
                ));
            }
            let s = std::str::from_utf8(&data[pos..pos + len])
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            terms.text.push_str(s);
            terms.ends.push(terms.text.len() as u32);
            pos += len;
        }

        // Document BoW
        let mut docs = Docs::with_capacity(doc_count.min(data.len()));
        for _ in 0..doc_count {
            docs.ids.push(read_u32(data, &mut pos)?);
            docs.triple_counts.push(read_u32(data, &mut pos)?);
            docs.lens.push(read_u32(data, &mut pos)?);
            for _ in 0..read_u16(data, &mut pos)? {
                docs.term_ids.push(read_u32(data, &mut pos)?);
                docs.tfs.push(read_u16(data, &mut pos)?);
            }
            docs.ends.push(docs.term_ids.len() as u32);
        }
        terms.text.shrink_to_fit();
        terms.ends.shrink_to_fit();
        docs.settle();

        // DF section
        let mut df = Vec::with_capacity(term_count);
        for _ in 0..term_count {
            df.push(read_u32(data, &mut pos)?);
        }

        Ok(Self {
            terms,
            docs,
            edits: BTreeMap::new(),
            stats: CorpusStats { n, sum_dl, df },
            postings: std::sync::OnceLock::new(),
        })
    }
}

impl Default for FulltextArena {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Wire helpers
// ============================================================================

fn read_u16(data: &[u8], pos: &mut usize) -> Result<u16, io::Error> {
    if *pos + 2 > data.len() {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "FTA1: unexpected EOF reading u16",
        ));
    }
    let v = u16::from_le_bytes([data[*pos], data[*pos + 1]]);
    *pos += 2;
    Ok(v)
}

fn read_u32(data: &[u8], pos: &mut usize) -> Result<u32, io::Error> {
    if *pos + 4 > data.len() {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "FTA1: unexpected EOF reading u32",
        ));
    }
    let v = u32::from_le_bytes([data[*pos], data[*pos + 1], data[*pos + 2], data[*pos + 3]]);
    *pos += 4;
    Ok(v)
}

fn read_u64(data: &[u8], pos: &mut usize) -> Result<u64, io::Error> {
    if *pos + 8 > data.len() {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "FTA1: unexpected EOF reading u64",
        ));
    }
    let v = u64::from_le_bytes(data[*pos..*pos + 8].try_into().unwrap());
    *pos += 8;
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_empty_arena() {
        let arena = FulltextArena::new();
        assert!(arena.is_empty());
        assert_eq!(arena.doc_count(), 0);
        assert_eq!(arena.score_bm25(42, &[0]), 0.0);
    }

    #[test]
    fn test_build_and_score() {
        let mut arena = FulltextArena::new();

        // Insert terms in sorted order to avoid term_id shifting.
        let hello = arena.get_or_insert_term("hello");
        let rust = arena.get_or_insert_term("rust");
        let world = arena.get_or_insert_term("world");

        // Doc 1: "hello world" (string_id=10, 2 triples)
        arena.inc_string(10, &[(hello, 1), (world, 1)]);
        arena.inc_string(10, &[(hello, 1), (world, 1)]); // second triple

        // Doc 2: "hello rust" (string_id=20, 1 triple)
        arena.inc_string(20, &[(hello, 1), (rust, 1)]);

        arena.finalize_stats();

        // N = 3 (2 + 1)
        assert_eq!(arena.stats().n, 3);
        assert_eq!(arena.doc_count(), 2);

        // Score for "hello" query on doc 10
        let score10 = arena.score_bm25(10, &[hello]);
        // Score for "hello" query on doc 20
        let score20 = arena.score_bm25(20, &[hello]);
        // Both docs contain "hello" with same TF, so scores should be similar
        assert!(score10 > 0.0);
        assert!(score20 > 0.0);

        // Score for "rust" query — doc 20 has it, doc 10 doesn't
        let score10_rust = arena.score_bm25(10, &[rust]);
        let score20_rust = arena.score_bm25(20, &[rust]);
        assert_eq!(score10_rust, 0.0);
        assert!(score20_rust > 0.0);
    }

    #[test]
    fn test_dec_string() {
        let mut arena = FulltextArena::new();
        let hello = arena.get_or_insert_term("hello");

        arena.inc_string(10, &[(hello, 1)]);
        arena.inc_string(10, &[(hello, 1)]);
        arena.finalize_stats();
        assert_eq!(arena.doc_bow(10).unwrap().triple_count, 2);

        arena.dec_string(10);
        arena.finalize_stats();
        assert_eq!(arena.doc_bow(10).unwrap().triple_count, 1);

        arena.dec_string(10);
        arena.finalize_stats();
        assert!(arena.doc_bow(10).is_none());
        assert!(arena.is_empty());
    }

    /// What an index pass does: the arena takes new terms among its own, and
    /// what changed, and is as one built of it all at once.
    #[test]
    fn an_arena_added_to_is_the_one_built_at_once() {
        let build = |terms: &[&str], docs: &[(u32, &[&str])]| {
            let mut arena = FulltextArena::new();
            for term in terms {
                arena.get_or_insert_term(term);
            }
            (add(arena, docs)).encode()
        };
        fn add(mut arena: FulltextArena, docs: &[(u32, &[&str])]) -> FulltextArena {
            for (id, words) in docs {
                let bow: Vec<(u32, u16)> = words
                    .iter()
                    .map(|w| (arena.term_id(w).unwrap(), 1))
                    .collect();
                arena.inc_string(*id, &bow);
            }
            arena.finalize_stats();
            arena
        }
        let prior = FulltextArena::decode(&build(
            &["mango", "plum"],
            &[(20, &["mango"]), (30, &["plum"]), (50, &["mango", "plum"])],
        ))
        .unwrap();
        let terms = ["apple", "nut", "plum", "zest"].map(String::from);
        let mut arena = add(
            prior.with_terms(terms.into()),
            &[(10, &["apple", "zest"]), (20, &["mango"]), (40, &["nut"])],
        );
        arena.dec_string(30);
        arena.dec_string(99);
        arena.finalize_stats();
        assert_eq!(
            arena.encode(),
            build(
                &["apple", "mango", "nut", "plum", "zest"],
                &[
                    (50, &["mango", "plum"]),
                    (20, &["mango"]),
                    (40, &["nut"]),
                    (20, &["mango"]),
                    (10, &["apple", "zest"]),
                ],
            )
        );
    }

    #[test]
    fn test_encode_decode_roundtrip() {
        let mut arena = FulltextArena::new();
        let apple = arena.get_or_insert_term("apple");
        let banana = arena.get_or_insert_term("banana");
        let cherry = arena.get_or_insert_term("cherry");

        arena.inc_string(5, &[(apple, 2), (banana, 1)]);
        arena.inc_string(10, &[(banana, 3), (cherry, 1)]);
        arena.inc_string(10, &[(banana, 3), (cherry, 1)]); // 2nd triple
        arena.finalize_stats();

        let bytes = arena.encode();
        assert_eq!(&bytes[0..4], b"FTA1");

        let decoded = FulltextArena::decode(&bytes).unwrap();
        assert_eq!(decoded.term_count(), 3);
        assert_eq!(decoded.doc_count(), 2);
        assert_eq!(decoded.stats().n, arena.stats().n);
        assert_eq!(decoded.stats().sum_dl, arena.stats().sum_dl);
        assert_eq!(decoded.stats().df, arena.stats().df);

        // Verify docs match
        let d5 = decoded.doc_bow(5).unwrap();
        assert_eq!(d5.triple_count, 1);
        assert_eq!(d5.doc_len, 3); // apple(2) + banana(1)
        assert_eq!(
            d5.terms().collect::<Vec<_>>(),
            vec![(apple, 2), (banana, 1)]
        );

        let d10 = decoded.doc_bow(10).unwrap();
        assert_eq!(d10.triple_count, 2);

        // BM25 scores should be identical
        let orig_score = arena.score_bm25(5, &[apple, banana]);
        let decoded_score = decoded.score_bm25(5, &[apple, banana]);
        assert!((orig_score - decoded_score).abs() < 1e-10);
    }

    #[test]
    fn test_term_ordering() {
        let mut arena = FulltextArena::new();
        // Insert out of order — terms should be stored in sorted order.
        // Note: get_or_insert_term returns position-at-insertion-time, which
        // may shift as more terms are inserted. Use term_id() for final lookup.
        arena.get_or_insert_term("zebra");
        arena.get_or_insert_term("alpha");
        arena.get_or_insert_term("mango");

        let terms: Vec<&str> = (0..3).map(|id| arena.term(id)).collect();
        assert_eq!(terms, ["alpha", "mango", "zebra"]);
        assert_eq!(arena.term_id("alpha"), Some(0));
        assert_eq!(arena.term_id("mango"), Some(1));
        assert_eq!(arena.term_id("zebra"), Some(2));
        assert_eq!(arena.term_id("banana"), None);
    }

    #[test]
    fn test_decode_bad_magic() {
        let bad = b"BAD1rest_of_data_here_padding__";
        let result = FulltextArena::decode(bad);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("bad magic"));
    }

    #[test]
    fn test_decode_too_short() {
        let result = FulltextArena::decode(&[0u8; 10]);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("too short"));
    }
}
