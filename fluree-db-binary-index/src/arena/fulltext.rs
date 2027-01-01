//! A property's full-text index in one language: its [segments](super::segment),
//! read as one, and its top-k search.
//!
//! The document BM25 counts is a fact: a text two subjects share counts twice
//! in the statistics, and scores once.
//!
//! Top-k search is MaxScore (Turtle and Flood, 1995) over windows of texts,
//! with the bounds of blocks, as Lucene searches: each block of a term's postings says its highest frequency and
//! shortest text, which bound any score it can give for any average length
//! (BM25's saturation rises with the one and falls with the other), so a
//! block that cannot enter the top k is not read.
//!
//! A term's IDF and the average length are the caller's, who merges the
//! arena's statistics with what has not been indexed, so a text scores here
//! what it scores row by row.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::io;
use std::sync::Arc;

use fluree_db_core::ContentId;

pub use super::segment::fetch_ahead;
use super::segment::{self, List, Part, Posting, Segment};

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

    /// What [`Self::term`] reads of `term` ([`fetch_ahead`]).
    pub fn parts_of<'a>(&'a self, term: &'a str) -> impl Iterator<Item = Part<'a>> + 'a {
        let holding = self.each().filter(move |segment| segment.may_hold(term));
        holding.map(move |segment| (&**segment, segment.part_of(term)))
    }

    /// What [`Self::begun`] reads first of what begins with `prefix`.
    pub fn parts_begun<'a>(&'a self, prefix: &'a str) -> impl Iterator<Item = Part<'a>> + 'a {
        self.each()
            .map(move |segment| (&**segment, segment.part_of(prefix)))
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

    /// The `most` terms the most facts hold of those that begin with `prefix`,
    /// the first in order of those as many do: walked in every segment at
    /// once, and only those kept put together.
    pub fn begun(&self, prefix: &str, most: usize) -> io::Result<Vec<(String, Term)>> {
        let from = |segment| segment::Segment::from(segment, prefix);
        let mut each = self.each().map(from).collect::<io::Result<Vec<_>>>()?;
        // The fewest facts first, and of those the last in order; each with
        // its place in `terms`.
        let mut kept: BinaryHeap<(Reverse<i64>, usize, usize)> = BinaryHeap::new();
        let mut terms: Vec<(String, Term)> = Vec::new();
        let mut term = Vec::new();
        for order in 0.. {
            let begun = each.iter().filter_map(|at| at.term());
            let Some(next) = begun.filter(|t| t.starts_with(prefix.as_bytes())).min() else {
                break;
            };
            term.clear();
            term.extend_from_slice(next);
            let holds = |at: &segment::At<'_>| at.term() == Some(&term);
            let df: i64 = each
                .iter()
                .filter(|at| holds(at))
                .map(segment::At::df)
                .sum();
            let fewest = kept.peek().filter(|_| kept.len() == most).copied();
            if df > 0 && fewest.is_none_or(|(Reverse(fewest), ..)| df > fewest) {
                let lists = each.iter().filter(|at| holds(at));
                let lists = lists.filter_map(segment::At::list);
                let lists = lists.collect();
                let found = (segment::utf8(&term)?.to_string(), Term { df, lists });
                let place = fewest.map_or(terms.len(), |(.., place)| place);
                if fewest.is_some() {
                    kept.pop();
                    terms[place] = found;
                } else {
                    terms.push(found);
                }
                kept.push((Reverse(df), order, place));
            }
            for at in &mut each {
                if at.term() == Some(&term) {
                    at.step()?;
                }
            }
        }
        terms.sort_by(|(a, x), (b, y)| y.df.cmp(&x.df).then_with(|| a.cmp(b)));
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

/// How many text ids are scored together.
const WINDOW: usize = 4096;
/// Bounds are summed in another order than a score is, which may round
/// otherwise: taken this much higher, none is below what it bounds.
const ROUNDED: f64 = 1.0 + 1e-9;

/// The best `k` texts of one segment that score at least `floor`: MaxScore by
/// windows of texts, as Lucene searches for any of several terms. A term is
/// read through only while it could bring a text in with those that weigh no
/// more; the lightest are looked up in the texts the others found. A window
/// whose blocks cannot reach the threshold is passed unread. So what a query
/// of many terms costs is the postings that count, however many the terms.
fn top_of(
    segment: &Arc<Segment>,
    query: &[QueryTerm<'_>],
    avgdl: f64,
    k: usize,
    floor: f64,
) -> io::Result<Vec<(u32, f64)>> {
    // In the query's order, in which row-by-row scoring sums: the same score
    // to the last bit, so ties rank alike.
    let mut cursors = Vec::new();
    for q in query.iter().filter(|q| q.idf > 0.0) {
        let lists = &q.term.lists;
        if let Some(list) = lists.iter().find(|l| Arc::ptr_eq(&l.segment, segment)) {
            cursors.extend(Cursor::open(list, q.idf, avgdl)?);
        }
    }
    if cursors.is_empty() {
        return Ok(Vec::new());
    }
    let mut lightest: Vec<usize> = (0..cursors.len()).collect();
    lightest.sort_by(|a, b| cursors[*a].bound.total_cmp(&cursors[*b].bound));
    let (mut light, mut light_sum) = (0, 0.0);
    let mut best = BinaryHeap::<Ranked>::new();
    let mut sums = vec![0.0; WINDOW];
    let mut found = [0u64; WINDOW / 64];
    let mut parts: Vec<(usize, f64)> = Vec::new();
    loop {
        let theta = match best.peek() {
            Some(worst) if best.len() == k => floor.max(worst.score),
            _ => floor,
        };
        // Those that together cannot reach the threshold: a text at it with a
        // lower id still enters.
        while let Some(&next) = lightest.get(light) {
            let sum = light_sum + cursors[next].bound;
            if sum * ROUNDED >= theta {
                break;
            }
            (light, light_sum) = (light + 1, sum);
            cursors[next].light = true;
        }
        let heavy = cursors.iter().filter(|c| !c.light);
        let start = heavy.map(|c| c.doc).min().unwrap_or(END);
        if start == END {
            break;
        }
        // What the blocks of a window can give, at most, and how far on they
        // give no more.
        let end = start + WINDOW as u64;
        let (mut sum, mut of_light, mut same) = (0.0, 0.0, END);
        for c in &mut cursors {
            let (bound, until) = c.within(start, end, avgdl);
            sum += bound;
            of_light += if c.light { bound } else { 0.0 };
            same = same.min(until);
        }
        if sum * ROUNDED < theta {
            for c in cursors.iter_mut().filter(|c| !c.light) {
                c.seek(same)?;
            }
            continue;
        }
        let slot = |id: u32| (u64::from(id) - start) as usize;
        parts.clear();
        for c in cursors.iter_mut().filter(|c| !c.light) {
            c.from = parts.len();
            let idf = c.idf;
            c.take(end, |p| {
                let part = idf * tf_norm(p.tf.into(), p.len.into(), avgdl);
                let at = slot(p.id);
                sums[at] += part;
                found[at / 64] |= 1 << (at % 64);
                if light > 0 {
                    parts.push((at, part));
                }
            })?;
            c.to = parts.len();
        }
        if light > 0 {
            // Of the texts found, those the light terms could bring in, each
            // summed anew with them.
            for (word, bits) in found.iter_mut().enumerate() {
                for at in ones(*bits).map(|bit| word * 64 + bit) {
                    if (sums[at] + of_light) * ROUNDED < theta {
                        *bits &= !(1 << (at % 64));
                    }
                    sums[at] = 0.0;
                }
            }
            if found.iter().all(|bits| *bits == 0) {
                continue;
            }
            for c in &mut cursors {
                if !c.light {
                    for &(at, part) in &parts[c.from..c.to] {
                        sums[at] += part;
                    }
                    continue;
                }
                for (word, bits) in found.iter().enumerate() {
                    for at in ones(*bits).map(|bit| word * 64 + bit) {
                        let doc = start + at as u64;
                        c.seek(doc)?;
                        if c.doc == doc {
                            let p = c.held[c.at];
                            sums[at] += c.idf * tf_norm(p.tf.into(), p.len.into(), avgdl);
                        }
                    }
                }
            }
        }
        for (word, bits) in found.iter_mut().enumerate() {
            for at in ones(std::mem::take(bits)).map(|bit| word * 64 + bit) {
                let (score, id) = (std::mem::take(&mut sums[at]), (start + at as u64) as u32);
                if score < floor {
                    continue;
                }
                let ranked = Ranked { score, id };
                if best.len() < k {
                    best.push(ranked);
                } else if best.peek().is_some_and(|worst| ranked < *worst) {
                    best.pop();
                    best.push(ranked);
                }
            }
        }
        // What was dropped may have been summed of again.
        for (at, _) in &parts {
            sums[*at] = 0.0;
        }
    }
    Ok(best.into_iter().map(|r| (r.id, r.score)).collect())
}

/// The bits of `bits` that are set, lowest first.
fn ones(mut bits: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let bit = bits.trailing_zeros() as usize;
        bits &= bits.wrapping_sub(1);
        (bit < 64).then_some(bit)
    })
}

/// Past every text.
const END: u64 = u64::MAX;

/// A term's place in its postings during a search.
struct Cursor<'a> {
    list: &'a List,
    blocks: &'a [super::segment::Block],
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
    /// Whether it is only looked up in what the heavier terms found.
    light: bool,
    /// Where its parts of a window's scores are.
    from: usize,
    to: usize,
}

impl<'a> Cursor<'a> {
    fn open(list: &'a List, idf: f64, avgdl: f64) -> io::Result<Option<Self>> {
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
            idf,
            bound: idf * tf_norm(max_tf.into(), min_len.into(), avgdl),
            doc: u64::from(held[0].id),
            block: 0,
            held,
            at: 0,
            shallow: 0,
            light: false,
            from: 0,
            to: 0,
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

    /// The most it gives any text from `start` to `end`, and up to where, `end`
    /// or past it, that holds.
    fn within(&mut self, start: u64, end: u64, avgdl: f64) -> (f64, u64) {
        if self.doc >= end {
            return (0.0, self.doc);
        }
        self.shallow(start);
        let mut most: f64 = 0.0;
        for b in &self.blocks[self.shallow..] {
            let until = u64::from(b.last) + 1;
            if until > start {
                most = most.max(self.idf * tf_norm(b.max_tf.into(), b.min_len.into(), avgdl));
            }
            if until >= end {
                return (most, until);
            }
        }
        (most, END)
    }

    /// Read its texts before `end`, and move past them.
    fn take(&mut self, end: u64, mut each: impl FnMut(&Posting)) -> io::Result<()> {
        while self.doc < end {
            let held = &self.held[self.at..];
            let n = held.partition_point(|p| u64::from(p.id) < end);
            held[..n].iter().for_each(&mut each);
            self.at += n;
            if self.at < self.held.len() {
                self.doc = u64::from(self.held[self.at].id);
            } else if self.block + 1 < self.blocks.len() {
                self.block += 1;
                self.held = self.list.block(self.block)?;
                self.at = 0;
                self.doc = u64::from(self.held[0].id);
            } else {
                self.doc = END;
            }
        }
        Ok(())
    }

    /// To its first text at or past `doc`.
    fn seek(&mut self, doc: u64) -> io::Result<()> {
        if self.doc >= doc {
            return Ok(());
        }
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

    /// As many terms as a prefix stands for, common and rare, their texts
    /// close together and far apart.
    #[test]
    fn many_terms_find_what_scoring_every_text_does() {
        let words: Vec<String> = (0..160).map(|i| format!("w{i}")).collect();
        let words: Vec<&str> = words.iter().map(String::as_str).collect();
        for apart in [1, 900] {
            let mut texts = corpus(3_000, &words, 9);
            texts.iter_mut().for_each(|(id, _)| *id *= apart);
            let ids: Vec<u32> = texts.iter().map(|(id, _)| *id).collect();
            let a = arena(vec![segment(&texts[..2200]), segment(&texts[2000..])]);
            let avgdl = a.words() as f64 / a.facts() as f64;
            let terms: Vec<Term> = words[20..148].iter().map(|w| a.term(w).unwrap()).collect();
            let weigh = |term| QueryTerm {
                term,
                idf: idf(&a, term),
            };
            let q: Vec<_> = terms.iter().map(weigh).collect();
            for k in [1, 16, 250, 20_000] {
                let (got, want) = (a.top_k(&q, avgdl, k).unwrap(), every(&ids, &q, avgdl, k));
                assert!(got == want, "k={k} apart={apart}");
            }
        }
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
        let begun = |arena: &FulltextArena, most| -> Vec<_> {
            let found = arena.begun("word39", most).unwrap();
            found.into_iter().map(|(t, term)| (t, term.df)).collect()
        };
        let all = begun(&held, 1000);
        assert_eq!((all.len(), begun(&stored, 1000)), (100, all.clone()));
        for most in [1, 7, 60] {
            assert_eq!(begun(&stored, most), all[..most]);
        }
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
        let names = |prefix| -> Vec<(String, i64)> {
            let found = a.begun(prefix, 100).unwrap();
            found.into_iter().map(|(t, term)| (t, term.df)).collect()
        };
        let term = |term: &str, df| (term.to_string(), df);
        assert_eq!(names("austr"), [term("austria", 2), term("australia", 1)]);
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
        for query in [
            vec!["w19990"],
            vec!["w19990", "w15000", "w9"],
            words[19_800..19_928].to_vec(),
            words[..19_968].iter().step_by(156).copied().collect(),
        ] {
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
                "{} terms: top 10 in {search:?}, every text in {:?}",
                query.len(),
                t.elapsed()
            );
        }
    }
}
