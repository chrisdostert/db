//! An inverted index over a [`FulltextArena`], and its top-k search.
//!
//! The arena keeps each document's bag of words (forward); BM25 over it
//! scores a document someone already holds. Top-k search needs the other
//! direction: for each term, the documents holding it. [`Postings`] derives
//! that from the arena once (`FulltextArena::postings`), each term's
//! postings in document order and in blocks of [`BLOCK`], each block with
//! the highest term frequency and the shortest document in it. Those bound
//! any score a block can give, for any average document length (BM25's
//! saturation rises with the frequency and falls with the length), so
//! [`Postings::top_k`] skips what cannot enter the top k: Block-Max WAND
//! (Ding and Suel, SIGIR 2011), as Lucene searches.
//!
//! Scores are BM25 as the query side computes them: each term's IDF and the
//! average document length are the caller's (they merge the arena's
//! statistics with what has not been indexed), so a document scores here
//! what it scores row by row.
//!
//! [`FulltextArena`]: super::fulltext::FulltextArena

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use super::fulltext::FulltextArena;

/// Postings per block: the granularity at which the search skips.
pub const BLOCK: usize = 64;

/// BM25 parameters, as the arena and the query side score.
const K1: f64 = 1.2;
const B: f64 = 0.75;

/// The BM25 saturation of `tf` occurrences in a document of `dl` tokens,
/// against an average of `avgdl`.
#[inline]
pub fn tf_norm(tf: f64, dl: f64, avgdl: f64) -> f64 {
    (tf * (K1 + 1.0)) / (tf + K1 * (1.0 - B + B * dl / avgdl))
}

/// A block of one term's postings: the last document in it, and what bounds
/// its scores.
#[derive(Debug, Clone, Copy)]
struct Block {
    last: u32,
    max_tf: u16,
    min_len: u32,
}

/// One term's postings: where they are, and its blocks.
#[derive(Debug, Clone, Copy, Default)]
struct Term {
    start: u32,
    end: u32,
    blocks_start: u32,
    blocks_end: u32,
    max_tf: u16,
    min_len: u32,
}

/// An arena's inverted index. Documents are numbered by their place in
/// string-id order.
#[derive(Debug, Clone)]
pub struct Postings {
    /// Each document's string id and length, by number.
    ids: Vec<u32>,
    lens: Vec<u32>,
    terms: Vec<Term>,
    /// Every term's postings, term after term: document numbers and
    /// frequencies, each term's in document order.
    docs: Vec<u32>,
    tfs: Vec<u16>,
    blocks: Vec<Block>,
}

/// A query term for [`Postings::top_k`]: its term id, and its IDF weight.
#[derive(Debug, Clone, Copy)]
pub struct QueryTerm {
    pub term_id: u32,
    pub idf: f64,
}

impl Postings {
    /// The postings of `arena`'s documents.
    pub fn build(arena: &FulltextArena) -> Self {
        let mut ids = Vec::with_capacity(arena.doc_count());
        let mut lens = Vec::with_capacity(arena.doc_count());
        let mut counts = vec![0u32; arena.terms().len()];
        for (&id, doc) in arena.docs() {
            ids.push(id);
            lens.push(doc.doc_len);
            for &(t, _) in &doc.terms {
                if let Some(c) = counts.get_mut(t as usize) {
                    *c += 1;
                }
            }
        }
        let mut terms = vec![Term::default(); counts.len()];
        let mut at = 0u32;
        for (t, &c) in counts.iter().enumerate() {
            terms[t].start = at;
            terms[t].end = at;
            at += c;
        }
        let (mut docs, mut tfs) = (vec![0u32; at as usize], vec![0u16; at as usize]);
        // Documents in number order, so each term's postings land in order.
        for (n, (_, doc)) in arena.docs().enumerate() {
            for &(t, tf) in &doc.terms {
                if let Some(term) = terms.get_mut(t as usize) {
                    docs[term.end as usize] = n as u32;
                    tfs[term.end as usize] = tf;
                    term.end += 1;
                }
            }
        }
        let mut blocks = Vec::with_capacity(at as usize / BLOCK + terms.len());
        for term in &mut terms {
            term.blocks_start = blocks.len() as u32;
            term.min_len = u32::MAX;
            for chunk in (term.start as usize..term.end as usize)
                .collect::<Vec<_>>()
                .chunks(BLOCK)
            {
                let block = Block {
                    last: docs[*chunk.last().expect("a block holds a posting")],
                    max_tf: chunk.iter().map(|&i| tfs[i]).max().unwrap_or(0),
                    min_len: chunk
                        .iter()
                        .map(|&i| lens[docs[i] as usize])
                        .min()
                        .unwrap_or(u32::MAX),
                };
                term.max_tf = term.max_tf.max(block.max_tf);
                term.min_len = term.min_len.min(block.min_len);
                blocks.push(block);
            }
            term.blocks_end = blocks.len() as u32;
        }
        Self {
            ids,
            lens,
            terms,
            docs,
            tfs,
            blocks,
        }
    }

    /// How many documents hold `term_id`.
    pub fn df(&self, term_id: u32) -> usize {
        self.terms
            .get(term_id as usize)
            .map_or(0, |t| (t.end - t.start) as usize)
    }

    /// The `k` highest-scoring documents for `query`, best first, as
    /// `(string_id, score)`; a tie goes to the lower string id. Only a
    /// document with a positive score is one. `avgdl` is the average document
    /// length to score against.
    pub fn top_k(&self, query: &[QueryTerm], avgdl: f64, k: usize) -> Vec<(u32, f64)> {
        if k == 0 || avgdl <= 0.0 {
            return vec![];
        }
        let mut cursors: Vec<Cursor> = query
            .iter()
            .enumerate()
            .filter_map(|(order, q)| {
                let term = *self.terms.get(q.term_id as usize)?;
                (term.end > term.start && q.idf > 0.0).then(|| Cursor {
                    term,
                    order,
                    idf: q.idf,
                    at: term.start,
                    block: term.blocks_start,
                    bound: q.idf * tf_norm(term.max_tf as f64, term.min_len as f64, avgdl),
                })
            })
            .collect();
        let mut best = BinaryHeap::<Ranked>::new();
        let threshold = |best: &BinaryHeap<Ranked>| {
            if best.len() < k {
                0.0
            } else {
                best.peek().map_or(0.0, |r| r.score)
            }
        };
        loop {
            cursors.retain(|c| c.at < c.term.end);
            if cursors.is_empty() {
                break;
            }
            cursors.sort_by_key(|c| self.docs[c.at as usize]);
            let theta = threshold(&best);
            // The pivot: the first cursor whose bound, with the bounds of
            // those before it, could reach the threshold (a document at it
            // with a lower string id still enters).
            let mut sum = 0.0;
            let Some(pivot) = cursors.iter().position(|c| {
                sum += c.bound;
                sum >= theta
            }) else {
                break;
            };
            let doc = self.docs[cursors[pivot].at as usize];
            // The pivot's peers: every cursor at the pivot's document.
            let mut through = pivot;
            while through + 1 < cursors.len() && self.docs[cursors[through + 1].at as usize] == doc
            {
                through += 1;
            }
            // What the blocks holding the document can give, at most.
            let mut block_sum = 0.0;
            let mut next = u32::MAX;
            for c in &mut cursors[..=through] {
                c.shallow(self, doc);
                let b = self.blocks[c.block as usize];
                block_sum += c.idf * tf_norm(b.max_tf as f64, b.min_len as f64, avgdl);
                next = next.min(b.last.saturating_add(1));
            }
            if block_sum < theta {
                // Nothing in these blocks passes: on past the nearest block end.
                let target = match cursors.get(through + 1) {
                    Some(c) => next.min(self.docs[c.at as usize]),
                    None => next,
                };
                let target = target.max(doc + 1);
                for c in &mut cursors[..=through] {
                    c.seek(self, target);
                }
                continue;
            }
            if self.docs[cursors[0].at as usize] == doc {
                // Every cursor up to the pivot is at the document: score it.
                // Summed in the query's order, as row-by-row scoring sums:
                // the same score to the last bit, so ties rank alike.
                let dl = self.lens[doc as usize] as f64;
                let mut parts: Vec<(usize, f64)> = cursors[..=through]
                    .iter()
                    .map(|c| {
                        (
                            c.order,
                            c.idf * tf_norm(self.tfs[c.at as usize] as f64, dl, avgdl),
                        )
                    })
                    .collect();
                parts.sort_unstable_by_key(|&(order, _)| order);
                let score: f64 = parts.iter().map(|&(_, part)| part).sum();
                for c in &mut cursors[..=through] {
                    c.at += 1;
                }
                if score > 0.0 {
                    let ranked = Ranked {
                        score,
                        id: self.ids[doc as usize],
                    };
                    if best.len() < k {
                        best.push(ranked);
                    } else if best
                        .peek()
                        .is_some_and(|worst| ranked.cmp(worst) == Ordering::Less)
                    {
                        best.pop();
                        best.push(ranked);
                    }
                }
            } else {
                // Those before the pivot catch up to it.
                for c in &mut cursors[..pivot] {
                    c.seek(self, doc);
                }
            }
        }
        let mut out: Vec<(u32, f64)> = best.into_iter().map(|r| (r.id, r.score)).collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        out
    }

    /// Document number `doc`'s score for `query`, from its postings: what
    /// scoring every document gives, to test the search against.
    #[cfg(test)]
    fn score(&self, query: &[QueryTerm], avgdl: f64, doc: usize) -> f64 {
        let dl = self.lens[doc] as f64;
        query
            .iter()
            .filter_map(|q| {
                let t = self.terms.get(q.term_id as usize)?;
                let i = self.docs[t.start as usize..t.end as usize]
                    .binary_search(&(doc as u32))
                    .ok()?;
                Some(q.idf * tf_norm(self.tfs[t.start as usize + i] as f64, dl, avgdl))
            })
            .sum()
    }
}

/// A term's place in its postings during [`Postings::top_k`].
struct Cursor {
    term: Term,
    /// Its place in the query: what orders a score's sum.
    order: usize,
    idf: f64,
    at: u32,
    /// The block holding `at`, or the one a shallow move reached.
    block: u32,
    /// The most the term can give any document.
    bound: f64,
}

impl Cursor {
    /// To the block that would hold document `doc`, without moving `at`.
    fn shallow(&mut self, p: &Postings, doc: u32) {
        // Never behind the block `at` is in: scoring steps `at` past a block's end.
        let held = self.term.blocks_start
            + (self.at.min(self.term.end - 1) - self.term.start) / BLOCK as u32;
        self.block = self.block.max(held);
        while self.block + 1 < self.term.blocks_end && p.blocks[self.block as usize].last < doc {
            self.block += 1;
        }
    }

    /// To the first posting at or past document `doc`.
    fn seek(&mut self, p: &Postings, doc: u32) {
        self.shallow(p, doc);
        if p.blocks[self.block as usize].last < doc {
            self.at = self.term.end;
            return;
        }
        let block_start = self.term.start + (self.block - self.term.blocks_start) * BLOCK as u32;
        let from = self.at.max(block_start);
        let end = (block_start + BLOCK as u32).min(self.term.end);
        self.at = from + p.docs[from as usize..end as usize].partition_point(|&d| d < doc) as u32;
    }
}

/// A document in the running top k: the heap's top is the worst of them.
#[derive(Debug, Clone, Copy)]
struct Ranked {
    score: f64,
    id: u32,
}

impl PartialEq for Ranked {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Ranked {}
impl PartialOrd for Ranked {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Ranked {
    /// Worse is greater: a lower score, or, as high, a higher string id.
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then(self.id.cmp(&other.id))
    }
}

impl FulltextArena {
    /// The ids of the terms that begin with `prefix`: a range, as the term
    /// dictionary is sorted.
    pub fn terms_with_prefix(&self, prefix: &str) -> std::ops::Range<u32> {
        let terms = self.terms();
        let start = terms.partition_point(|t| t.as_str() < prefix);
        let end = start + terms[start..].partition_point(|t| t.starts_with(prefix));
        start as u32..end as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An arena of `docs` (string id, words), each word a term.
    fn arena(docs: &[(u32, &str)]) -> FulltextArena {
        let mut words: Vec<&str> = docs
            .iter()
            .flat_map(|(_, d)| d.split_whitespace())
            .collect();
        words.sort_unstable();
        words.dedup();
        let mut a = FulltextArena::new();
        for w in &words {
            a.get_or_insert_term(w);
        }
        for &(id, d) in docs {
            let mut bow: std::collections::BTreeMap<u32, u16> = Default::default();
            for w in d.split_whitespace() {
                *bow.entry(a.term_id(w).unwrap()).or_default() += 1;
            }
            a.inc_string(id, &bow.into_iter().collect::<Vec<_>>());
        }
        a.finalize_stats();
        a
    }

    /// Every document scored, best first, ties to the lower id.
    fn every(p: &Postings, q: &[QueryTerm], avgdl: f64, k: usize) -> Vec<(u32, f64)> {
        let mut all: Vec<(u32, f64)> = (0..p.ids.len())
            .map(|d| (p.ids[d], p.score(q, avgdl, d)))
            .filter(|(_, s)| *s > 0.0)
            .collect();
        all.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        all.truncate(k);
        all
    }

    #[test]
    fn the_top_k_is_every_document_scored_and_the_best_kept() {
        // A deterministic corpus large enough that terms span many blocks,
        // with common and rare words and documents of every length.
        let words = [
            "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa",
        ];
        let mut seed = 0x2545_F491_4F6C_DD1D_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let texts: Vec<(u32, String)> = (0..3000u32)
            .map(|i| {
                let len = 1 + (next() % 12) as usize;
                // Skewed: low words common, high ones rare.
                let doc: Vec<&str> = (0..len)
                    .map(|_| words[((next() % 100) as f64).sqrt() as usize])
                    .collect();
                (i * 7 + 3, doc.join(" "))
            })
            .collect();
        let docs: Vec<(u32, &str)> = texts.iter().map(|(i, t)| (*i, t.as_str())).collect();
        let a = arena(&docs);
        let p = a.postings();
        let avgdl = a.stats().sum_dl as f64 / a.stats().n as f64;
        let idf = |w: &str| {
            let df = a.stats().df[a.term_id(w).unwrap() as usize] as f64;
            let n = a.stats().n as f64;
            ((n - df + 0.5) / (df + 0.5) + 1.0).ln()
        };
        let q = |ws: &[&str]| {
            ws.iter()
                .map(|w| QueryTerm {
                    term_id: a.term_id(w).unwrap(),
                    idf: idf(w),
                })
                .collect::<Vec<_>>()
        };
        for query in [
            vec!["alpha"],
            vec!["kappa"],
            vec!["alpha", "kappa"],
            vec!["beta", "theta", "iota"],
            words.to_vec(),
        ] {
            for k in [1, 10, 100, 5000] {
                for avg in [avgdl, avgdl * 0.5, avgdl * 3.0] {
                    let (got, want) = (p.top_k(&q(&query), avg, k), every(p, &q(&query), avg, k));
                    assert_eq!(got.len(), want.len(), "{query:?} k={k}");
                    for (g, w) in got.iter().zip(&want) {
                        assert_eq!(g.0, w.0, "{query:?} k={k} avgdl={avg}");
                        assert_eq!(
                            g.1.to_bits(),
                            w.1.to_bits(),
                            "the same score to the last bit"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_prefix_names_the_terms_that_begin_with_it() {
        let a = arena(&[(1, "australia austria austin"), (2, "aus aut zed")]);
        let names =
            |r: std::ops::Range<u32>| r.map(|i| a.terms()[i as usize].clone()).collect::<Vec<_>>();
        assert_eq!(
            names(a.terms_with_prefix("aus")),
            ["aus", "austin", "australia", "austria"]
        );
        assert_eq!(
            names(a.terms_with_prefix("austr")),
            ["australia", "austria"]
        );
        assert!(a.terms_with_prefix("b").is_empty());
        assert_eq!(names(a.terms_with_prefix("")).len(), a.terms().len());
    }

    #[test]
    fn a_term_held_by_no_document_or_of_no_weight_finds_none() {
        let a = arena(&[(1, "one two"), (2, "two three")]);
        let p = a.postings();
        assert!(p
            .top_k(
                &[QueryTerm {
                    term_id: 999,
                    idf: 1.0
                }],
                2.0,
                5
            )
            .is_empty());
        assert!(p
            .top_k(
                &[QueryTerm {
                    term_id: a.term_id("two").unwrap(),
                    idf: 0.0
                }],
                2.0,
                5
            )
            .is_empty());
        assert!(p
            .top_k(
                &[QueryTerm {
                    term_id: a.term_id("one").unwrap(),
                    idf: 1.0
                }],
                2.0,
                0
            )
            .is_empty());
    }

    /// The search against scoring every document, on 200k documents of a
    /// Zipfian vocabulary: run by hand (`--ignored --nocapture`).
    #[test]
    #[ignore]
    fn the_search_skips_what_cannot_enter_the_top_k() {
        let vocab: Vec<String> = (0..20_000).map(|i| format!("w{i}")).collect();
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let texts: Vec<(u32, String)> = (0..200_000u32)
            .map(|i| {
                let len = 3 + (next() % 20) as usize;
                let doc: Vec<&str> = (0..len)
                    .map(|_| {
                        // Zipf-like: rank ~ 1 / u.
                        let u = (next() % 1_000_000) as f64 / 1_000_000.0 + 1e-6;
                        vocab[((1.0 / u) as usize).min(vocab.len() - 1)].as_str()
                    })
                    .collect();
                (i, doc.join(" "))
            })
            .collect();
        let docs: Vec<(u32, &str)> = texts.iter().map(|(i, t)| (*i, t.as_str())).collect();
        let a = arena(&docs);
        let t = std::time::Instant::now();
        let p = a.postings();
        println!(
            "postings built in {:?} for {} documents",
            t.elapsed(),
            p.ids.len()
        );
        let avgdl = a.stats().sum_dl as f64 / a.stats().n as f64;
        let n = a.stats().n as f64;
        let q = |ws: &[&str]| {
            ws.iter()
                .filter_map(|w| a.term_id(w))
                .map(|id| {
                    let df = a.stats().df[id as usize] as f64;
                    QueryTerm {
                        term_id: id,
                        idf: ((n - df + 0.5) / (df + 0.5) + 1.0).ln(),
                    }
                })
                .collect::<Vec<_>>()
        };
        for query in [
            vec!["w1"],
            vec!["w1", "w2", "w3"],
            vec!["w5", "w40", "w700"],
            vec!["w2", "w9000"],
        ] {
            let qt = q(&query);
            let t = std::time::Instant::now();
            let got = p.top_k(&qt, avgdl, 10);
            let search = t.elapsed();
            let t = std::time::Instant::now();
            let want = every(p, &qt, avgdl, 10);
            let all = t.elapsed();
            assert_eq!(
                got.iter().map(|g| g.0).collect::<Vec<_>>(),
                want.iter().map(|w| w.0).collect::<Vec<_>>()
            );
            println!("{query:?}: top 10 in {search:?}, every document in {all:?}");
        }
    }
}
