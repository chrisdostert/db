//! A property's full-text index in one language: its [segments](super::segment),
//! read as one, and its top-k search.
//!
//! The document BM25 counts is a fact: a text two subjects share counts twice
//! in the statistics, and scores once.
//!
//! Top-k search is Block-Max WAND (Ding and Suel, SIGIR 2011), as Lucene
//! searches: each block of a term's postings says its highest frequency and
//! shortest text, which bound any score it can give for any average length
//! (BM25's saturation rises with the one and falls with the other), so a
//! block that cannot enter the top k is not read.
//!
//! A term's IDF and the average length are the caller's, who merges the
//! arena's statistics with what has not been indexed, so a text scores here
//! what it scores row by row.

use std::collections::{BTreeMap, BinaryHeap};
use std::io;
use std::sync::Arc;

use fluree_db_core::ContentId;

pub use super::segment::fetch_ahead;
use super::segment::{List, Part, Posting, Segment};

/// BM25 parameters, as the query side scores.
const K1: f64 = 1.2;
const B: f64 = 0.75;

/// The BM25 saturation of `tf` occurrences in a text of `dl` words, against
/// an average of `avgdl`.
#[inline]
pub fn tf_norm(tf: f64, dl: f64, avgdl: f64) -> f64 {
    (tf * (K1 + 1.0)) / (tf + K1 * (1.0 - B + B * dl / avgdl))
}

/// A property's texts in one language, by their words.
#[derive(Debug, Default)]
pub struct FulltextArena {
    /// Oldest first, each with the content id it is stored under.
    segments: Vec<(ContentId, Arc<Segment>)>,
}

/// A term of an arena: how many facts hold it, and its postings by segment.
#[derive(Debug, Default)]
pub struct Term {
    pub df: i64,
    lists: Vec<List>,
}

impl Term {
    /// What a search of the term reads first ([`fetch_ahead`]).
    pub fn parts(&self) -> impl Iterator<Item = Part<'_>> {
        self.lists.iter().map(|list| (&*list.segment, list.part()))
    }

    /// The posting of the text `id`, if it holds the term.
    pub fn posting(&self, id: u32) -> io::Result<Option<Posting>> {
        for list in &self.lists {
            if let Some(posting) = list.posting(id)? {
                return Ok(Some(posting));
            }
        }
        Ok(None)
    }
}

/// A term searched for, and what it weighs.
#[derive(Debug, Clone, Copy)]
pub struct QueryTerm<'a> {
    pub term: &'a Term,
    pub idf: f64,
}

impl FulltextArena {
    pub fn new(segments: Vec<(ContentId, Arc<Segment>)>) -> Self {
        Self { segments }
    }

    pub fn segments(&self) -> &[(ContentId, Arc<Segment>)] {
        &self.segments
    }

    fn each(&self) -> impl Iterator<Item = &Arc<Segment>> {
        self.segments.iter().map(|(_, segment)| segment)
    }

    /// How many facts it holds.
    pub fn facts(&self) -> i64 {
        self.each().map(|s| s.facts).sum()
    }

    /// How many words those facts hold.
    pub fn words(&self) -> i64 {
        self.each().map(|s| s.words).sum()
    }

    /// What [`Self::term`] reads of `term`, and [`Self::with_prefix`] first
    /// ([`fetch_ahead`]).
    pub fn parts_of<'a>(&'a self, term: &'a str) -> impl Iterator<Item = Part<'a>> + 'a {
        self.each()
            .map(move |segment| (&**segment, segment.part_of(term)))
    }

    /// The term `term`: held by no fact if it has none.
    pub fn term(&self, term: &str) -> io::Result<Term> {
        let mut found = Term::default();
        for segment in self.each() {
            if let Some((df, list)) = segment.find(term)? {
                found.df += df;
                found.lists.push(list);
            }
        }
        Ok(found)
    }

    /// The terms that begin with `prefix`, in order, each with how many facts
    /// hold it.
    pub fn with_prefix(&self, prefix: &str) -> io::Result<BTreeMap<String, i64>> {
        let mut terms: BTreeMap<String, i64> = BTreeMap::new();
        for segment in self.each() {
            segment.each_with_prefix(prefix, |term, df| match terms.get_mut(term) {
                Some(held) => *held += df,
                None => {
                    terms.insert(term.to_string(), df);
                }
            })?;
        }
        terms.retain(|_, df| *df > 0);
        Ok(terms)
    }

    /// Whether an index has read the words of the text `id`.
    pub fn holds(&self, id: u32) -> io::Result<bool> {
        for segment in self.each() {
            if segment.holds(id)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The `k` highest-scoring texts for `query`, best first, as
    /// `(string_id, score)`; a tie goes to the lower id. Only a text with a
    /// positive score is one. One no fact holds any more may be among them,
    /// until its segments are merged. `avgdl` is the average length to score
    /// against.
    pub fn top_k(
        &self,
        query: &[QueryTerm<'_>],
        avgdl: f64,
        k: usize,
    ) -> io::Result<Vec<(u32, f64)>> {
        let mut best: Vec<(u32, f64)> = Vec::new();
        if k == 0 || avgdl <= 0.0 {
            return Ok(best);
        }
        for segment in self.each() {
            // What a text must reach to be among the best of those before.
            let floor = best.get(k - 1).map_or(0.0, |(_, score)| *score);
            best.extend(top_of(segment, query, avgdl, k, floor)?);
            best.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            // A text of two segments scores the same in both.
            best.dedup_by_key(|(id, _)| *id);
            best.truncate(k);
        }
        Ok(best)
    }
}

/// The best `k` texts of one segment that score at least `floor`.
fn top_of(
    segment: &Arc<Segment>,
    query: &[QueryTerm<'_>],
    avgdl: f64,
    k: usize,
    floor: f64,
) -> io::Result<Vec<(u32, f64)>> {
    let mut cursors = Vec::new();
    for (order, q) in query.iter().enumerate().filter(|(_, q)| q.idf > 0.0) {
        if let Some(list) = q
            .term
            .lists
            .iter()
            .find(|l| Arc::ptr_eq(&l.segment, segment))
        {
            cursors.extend(Cursor::open(list, order, q.idf, avgdl)?);
        }
    }
    let mut best = BinaryHeap::<Ranked>::new();
    loop {
        cursors.retain(|c| c.doc != END);
        cursors.sort_by_key(|c| c.doc);
        let theta = match best.peek() {
            Some(worst) if best.len() == k => floor.max(worst.score),
            _ => floor,
        };
        // The pivot: the first cursor whose bound, with the bounds of those
        // before it, could reach the threshold (a text at it with a lower id
        // still enters).
        let mut sum = 0.0;
        let Some(pivot) = cursors.iter().position(|c| {
            sum += c.bound;
            sum >= theta
        }) else {
            break;
        };
        let doc = cursors[pivot].doc;
        // The pivot's peers: every cursor at the pivot's text.
        let through = cursors.partition_point(|c| c.doc <= doc);
        // What the blocks holding the text can give, at most.
        let (mut block_sum, mut next) = (0.0, END);
        for c in &mut cursors[..through] {
            c.shallow(doc);
            let b = c.blocks[c.shallow];
            block_sum += c.idf * tf_norm(b.max_tf.into(), b.min_len.into(), avgdl);
            next = next.min(u64::from(b.last) + 1);
        }
        if block_sum < theta {
            // Nothing in these blocks passes: on past the nearest block end.
            let peer = cursors.get(through).map_or(END, |c| c.doc);
            let target = next.min(peer).max(doc + 1);
            for c in &mut cursors[..through] {
                c.seek(target)?;
            }
        } else if cursors[0].doc == doc {
            // Every cursor up to the pivot is at the text: score it. Summed
            // in the query's order, as row-by-row scoring sums: the same
            // score to the last bit, so ties rank alike.
            let mut parts: Vec<(usize, f64)> = cursors[..through]
                .iter()
                .map(|c| {
                    let p = c.held[c.at];
                    let part = c.idf * tf_norm(p.tf.into(), p.len.into(), avgdl);
                    (c.order, part)
                })
                .collect();
            parts.sort_unstable_by_key(|&(order, _)| order);
            let score: f64 = parts.iter().map(|&(_, part)| part).sum();
            for c in &mut cursors[..through] {
                c.seek(doc + 1)?;
            }
            let id = doc as u32;
            if score > 0.0 && score >= floor {
                let ranked = Ranked { score, id };
                if best.len() < k {
                    best.push(ranked);
                } else if best.peek().is_some_and(|worst| ranked < *worst) {
                    best.pop();
                    best.push(ranked);
                }
            }
        } else {
            // Those before the pivot catch up to it.
            for c in &mut cursors[..pivot] {
                c.seek(doc)?;
            }
        }
    }
    Ok(best.into_iter().map(|r| (r.id, r.score)).collect())
}

/// Past every text.
const END: u64 = u64::MAX;

/// A term's place in its postings during a search.
struct Cursor<'a> {
    list: &'a List,
    blocks: &'a [super::segment::Block],
    /// Its place in the query: what orders a score's sum.
    order: usize,
    idf: f64,
    /// The most the term can give any text.
    bound: f64,
    /// The text it is at.
    doc: u64,
    /// The block read, its postings, and which of them it is at.
    block: usize,
    held: std::borrow::Cow<'a, [Posting]>,
    at: usize,
    /// The block a shallow move reached.
    shallow: usize,
}

impl<'a> Cursor<'a> {
    fn open(list: &'a List, order: usize, idf: f64, avgdl: f64) -> io::Result<Option<Self>> {
        let blocks = list.blocks()?;
        if blocks.is_empty() {
            return Ok(None);
        }
        let max_tf = blocks.iter().map(|b| b.max_tf).max().unwrap_or(0);
        let min_len = blocks.iter().map(|b| b.min_len).min().unwrap_or(0);
        let held = list.block(0)?;
        Ok(Some(Self {
            list,
            blocks,
            order,
            idf,
            bound: idf * tf_norm(max_tf.into(), min_len.into(), avgdl),
            doc: u64::from(held[0].id),
            block: 0,
            held,
            at: 0,
            shallow: 0,
        }))
    }

    /// To the block that would hold the text `doc`, or the last, without
    /// moving from where it is.
    fn shallow(&mut self, doc: u64) {
        self.shallow = self.shallow.max(self.block);
        while self.shallow + 1 < self.blocks.len()
            && u64::from(self.blocks[self.shallow].last) < doc
        {
            self.shallow += 1;
        }
    }

    /// To its first text at or past `doc`.
    fn seek(&mut self, doc: u64) -> io::Result<()> {
        self.shallow(doc);
        if u64::from(self.blocks[self.shallow].last) < doc {
            self.doc = END;
            return Ok(());
        }
        if self.block != self.shallow {
            self.block = self.shallow;
            self.held = self.list.block(self.block)?;
            self.at = 0;
        }
        self.at += self.held[self.at..].partition_point(|p| u64::from(p.id) < doc);
        self.doc = u64::from(self.held[self.at].id);
        Ok(())
    }
}

/// A text in the running top k: the heap's top is the worst of them.
#[derive(Debug, Clone, Copy)]
struct Ranked {
    score: f64,
    id: u32,
}

impl PartialEq for Ranked {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for Ranked {}
impl PartialOrd for Ranked {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Ranked {
    /// Worse is greater: a lower score, or, as high, a higher id.
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        let by_score = other.score.total_cmp(&self.score);
        by_score.then(self.id.cmp(&other.id))
    }
}

#[cfg(test)]
mod tests {
    use super::super::segment::{merge, SegmentBuilder};
    use super::*;
    use crate::read::leaflet_cache::LeafletCache;
    use fluree_db_core::{ContentKind, ContentStore, MemoryContentStore};
    use std::collections::HashMap;

    fn segment(texts: &[(u32, String)]) -> Vec<u8> {
        let mut builder = SegmentBuilder::default();
        for (id, text) in texts {
            let mut terms: HashMap<String, u32> = HashMap::new();
            for word in text.split_whitespace() {
                *terms.entry(word.to_string()).or_default() += 1;
            }
            builder.add(*id, 1, &terms);
        }
        builder.finish()
    }

    fn arena(segments: Vec<Vec<u8>>) -> FulltextArena {
        let held = |bytes: Vec<u8>| {
            let cid = ContentId::new(ContentKind::IndexLeaf, &bytes);
            (cid, Arc::new(Segment::held(bytes).unwrap()))
        };
        FulltextArena::new(segments.into_iter().map(held).collect())
    }

    /// Texts of `words`, the first ones rare and the last common.
    fn corpus(texts: u32, words: &[&str], longest: u64) -> Vec<(u32, String)> {
        let mut seed = 0x2545_F491_4F6C_DD1D_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let most = (words.len() * words.len()) as u64;
        (0..texts)
            .map(|i| {
                let len = 1 + next() % longest;
                let word = |_| words[((next() % most) as f64).sqrt() as usize];
                let text: Vec<&str> = (0..len).map(word).collect();
                (i * 7 + 3, text.join(" "))
            })
            .collect()
    }

    const WORDS: [&str; 10] = [
        "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa",
    ];

    fn idf(arena: &FulltextArena, term: &Term) -> f64 {
        let (n, df) = (arena.facts() as f64, term.df as f64);
        ((n - df + 0.5) / (df + 0.5) + 1.0).ln()
    }

    /// Every text scored, best first, ties to the lower id.
    fn every(ids: &[u32], q: &[QueryTerm<'_>], avgdl: f64, k: usize) -> Vec<(u32, f64)> {
        let score = |id: u32| -> f64 {
            let part = |q: &QueryTerm<'_>| {
                let p = q.term.posting(id).unwrap()?;
                Some(q.idf * tf_norm(p.tf.into(), p.len.into(), avgdl))
            };
            q.iter().filter_map(part).sum()
        };
        let mut all: Vec<_> = ids.iter().map(|&id| (id, score(id))).collect();
        all.retain(|(_, score)| *score > 0.0);
        all.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        all.truncate(k);
        all
    }

    fn the_best_are_those_of_every_text_scored(arena: &FulltextArena, ids: &[u32]) {
        let average = arena.words() as f64 / arena.facts() as f64;
        for query in [
            vec!["alpha"],
            vec!["kappa"],
            vec!["alpha", "kappa", "absent"],
            vec!["beta", "theta", "iota"],
            WORDS.to_vec(),
        ] {
            let terms: Vec<Term> = query.iter().map(|w| arena.term(w).unwrap()).collect();
            let weigh = |term| QueryTerm {
                term,
                idf: idf(arena, term),
            };
            let q: Vec<_> = terms.iter().map(weigh).collect();
            for k in [1, 10, 100, 5000] {
                for avgdl in [average, average * 0.5, average * 3.0] {
                    let got = arena.top_k(&q, avgdl, k).unwrap();
                    let want = every(ids, &q, avgdl, k);
                    let bits = |found: &[(u32, f64)]| -> Vec<_> {
                        found.iter().map(|(id, s)| (*id, s.to_bits())).collect()
                    };
                    assert_eq!(bits(&got), bits(&want), "{query:?} k={k} avgdl={avgdl}");
                }
            }
        }
    }

    #[test]
    fn the_top_k_is_every_text_scored_and_the_best_kept() {
        let texts = corpus(3000, &WORDS, 12);
        let ids: Vec<u32> = texts.iter().map(|(id, _)| *id).collect();
        the_best_are_those_of_every_text_scored(&arena(vec![segment(&texts)]), &ids);
        // Of three segments, the last with texts of the first again.
        let mut last = texts[2200..].to_vec();
        last.splice(0..0, texts[100..400].to_vec());
        let parts = vec![
            segment(&texts[..2000]),
            segment(&texts[2000..2200]),
            segment(&last),
        ];
        the_best_are_those_of_every_text_scored(&arena(parts.clone()), &ids);
        let held = |bytes| Segment::held(bytes).unwrap();
        let parts: Vec<_> = parts.into_iter().map(held).collect();
        let merged = arena(vec![merge(&parts).unwrap().unwrap()]);
        assert_eq!(merged.facts(), 3300);
        the_best_are_those_of_every_text_scored(&merged, &ids);
    }

    /// A segment opened from storage reads as the one held whole, and holds
    /// only what was read of it.
    #[tokio::test]
    async fn a_stored_segment_reads_as_the_one_held() {
        let words: Vec<String> = (0..4000).map(|n| format!("word{n:04}")).collect();
        let words: Vec<&str> = words.iter().map(String::as_str).collect();
        let bytes = segment(&corpus(20_000, &words, 8));
        assert!(bytes.len() > 200_000, "{}", bytes.len());
        let store: Arc<dyn ContentStore> = Arc::new(MemoryContentStore::new());
        let cid = store.put(ContentKind::IndexLeaf, &bytes).await.unwrap();
        let cache = Arc::new(LeafletCache::with_max_mb(8));
        let open = Segment::open(store, &cid, cache).await.unwrap();
        let (stored, held) = (
            FulltextArena::new(vec![(cid, Arc::new(open))]),
            arena(vec![bytes]),
        );
        assert_eq!(
            stored.with_prefix("word39").unwrap(),
            held.with_prefix("word39").unwrap()
        );
        assert_eq!(stored.with_prefix("word39").unwrap().len(), 100);
        for word in ["word0000", "word3999", "word2500", "word", "x", "a"] {
            let (a, b) = (stored.term(word).unwrap(), held.term(word).unwrap());
            assert_eq!(a.df, b.df, "{word}");
            let top = |arena: &FulltextArena, term: &Term| {
                let q = [QueryTerm { term, idf: 1.0 }];
                arena.top_k(&q, 4.0, 50).unwrap()
            };
            assert_eq!(top(&stored, &a), top(&held, &b), "{word}");
        }
        for id in [0, 3, 10, 11, 7 * 19_999 + 3, u32::MAX] {
            assert_eq!(stored.holds(id).unwrap(), held.holds(id).unwrap(), "{id}");
        }
        assert!(stored.holds(10).unwrap() && !stored.holds(11).unwrap());
    }

    #[test]
    fn a_prefix_names_the_terms_that_begin_with_it() {
        let text = |id, text: &str| (id, text.to_string());
        let a = arena(vec![
            segment(&[text(1, "australia austria austin")]),
            segment(&[text(2, "aus aut zed austria")]),
        ]);
        let names = |prefix| {
            a.with_prefix(prefix)
                .unwrap()
                .into_iter()
                .collect::<Vec<_>>()
        };
        let term = |term: &str, df| (term.to_string(), df);
        assert_eq!(names("austr"), [term("australia", 1), term("austria", 2)]);
        assert_eq!(names("aus").len(), 4);
        assert!(names("b").is_empty());
        assert_eq!(names("").len(), 6);
    }

    /// The search against scoring every text, on 200k texts of a Zipfian
    /// vocabulary: run by hand (`--ignored --nocapture`).
    #[test]
    #[ignore = "a measurement, run by hand"]
    fn the_search_skips_what_cannot_enter_the_top_k() {
        let words: Vec<String> = (0..20_000).map(|i| format!("w{i}")).collect();
        let words: Vec<&str> = words.iter().map(String::as_str).collect();
        let texts = corpus(200_000, &words, 20);
        let ids: Vec<u32> = texts.iter().map(|(id, _)| *id).collect();
        let bytes = segment(&texts);
        println!("{} bytes for {} texts", bytes.len(), texts.len());
        let a = arena(vec![bytes]);
        let avgdl = a.words() as f64 / a.facts() as f64;
        for query in [vec!["w19990"], vec!["w19990", "w15000", "w9"]] {
            let t = std::time::Instant::now();
            let terms: Vec<Term> = query.iter().map(|w| a.term(w).unwrap()).collect();
            let weigh = |term| QueryTerm {
                term,
                idf: idf(&a, term),
            };
            let q: Vec<_> = terms.iter().map(weigh).collect();
            let got = a.top_k(&q, avgdl, 10).unwrap();
            let search = t.elapsed();
            let t = std::time::Instant::now();
            assert_eq!(got, every(&ids, &q, avgdl, 10));
            println!(
                "{query:?}: top 10 in {search:?}, every text in {:?}",
                t.elapsed()
            );
        }
    }
}
