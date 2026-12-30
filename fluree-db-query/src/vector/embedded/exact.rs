//! Exact nearest neighbors, whatever the number of vectors.
//!
//! A search reads one byte a dimension of every vector, which bounds each
//! one's score: its codes' product, give or take what rounding to a byte can
//! have changed. Those whose bound reaches the `k`th best are then scored in
//! full. So its results are those of scoring every vector in full, always; a
//! graph over the vectors instead loses what lies apart from the rest once
//! much of the index is near copies (a sender's mails).
//!
//! The codes are all a search needs to begin, so an index read from storage
//! has them first: a vector in full is [`Row`] of a file until it is read,
//! and a search says which ones it needs.

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use fluree_db_core::ContentId;
use hashbrown::HashMap;
use rayon::{iter::Either, prelude::*};

use super::super::DistanceMetric;
use super::filed::{Filed, Read};

/// Vectors in a block: what a thread scans at a time, and the most that moves
/// as the vectors grow.
const BLOCK: usize = 4_096;

/// A file's vectors in full: end to end, from `at`.
#[derive(Debug)]
pub(crate) struct File {
    pub(crate) id: ContentId,
    pub(crate) at: u64,
}

/// Where a vector in full is that is not read yet.
#[derive(Debug, Clone)]
pub(crate) struct Row {
    pub(crate) file: Arc<File>,
    pub(crate) row: u32,
}

impl PartialEq for Row {
    fn eq(&self, other: &Self) -> bool {
        self.row == other.row && Arc::ptr_eq(&self.file, &other.file)
    }
}

impl Eq for Row {}

impl Hash for Row {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (Arc::as_ptr(&self.file), self.row).hash(state);
    }
}

/// Vectors in full read for one search, by where they were.
pub(crate) type Fetched = HashMap<Row, Vec<f32>>;

/// A vector in full: here, or where it is.
#[derive(Debug, Clone)]
pub(crate) enum Full<V> {
    Here(V),
    Away(Row),
}

/// How many vectors a search reads in full before it looks whether it needs more.
const READ_FIRST: usize = 512;

/// Vectors by key, each also as one byte a dimension.
pub(crate) struct ExactVectors {
    dimensions: usize,
    metric: DistanceMetric,
    keys: Vec<u64>,
    /// Each key's place: the vector there is in block `place / BLOCK`.
    places: HashMap<u64, usize>,
    /// Every block full but the last.
    blocks: Vec<Block>,
}

#[derive(Default)]
struct Block {
    /// The vectors, end to end; unit vectors when the metric is cosine. In
    /// the place of one away, anything; empty while every one is.
    full: Filed<f32>,
    /// Where each is that is not read yet; empty once all are here.
    away: Vec<Option<Row>>,
    /// A byte a dimension of each, end to end.
    codes: Filed<i8>,
    rounded: Vec<Rounded>,
}

/// What a vector's codes leave out.
#[derive(Clone, Copy)]
pub(crate) struct Rounded {
    /// A code's worth.
    pub(crate) scale: f32,
    /// The length of what rounding took from the vector.
    pub(crate) error: f32,
    /// The vector's length.
    pub(crate) length: f32,
}

impl Block {
    fn where_away(&self, i: usize) -> Option<&Row> {
        self.away.get(i).and_then(Option::as_ref)
    }

    /// Have a place for each vector in full, before one is put in its own.
    fn hold_full(&mut self, d: usize) {
        if self.full.is_empty() && !self.rounded.is_empty() {
            self.full = Filed::Memory(vec![0.0; self.rounded.len() * d]);
        }
    }

    fn push(&mut self, full: Full<&[f32]>, codes: &[i8], rounded: Rounded) {
        let (d, before) = (codes.len(), self.rounded.len());
        match full {
            Full::Here(vector) => {
                self.hold_full(d);
                self.full.extend(vector);
                if !self.away.is_empty() {
                    self.away.push(None);
                }
            }
            Full::Away(row) => {
                if !self.full.is_empty() {
                    self.full.extend(&vec![0.0; d]);
                }
                self.away.resize(before, None);
                self.away.push(Some(row));
            }
        }
        self.codes.extend(codes);
        self.rounded.push(rounded);
    }

    /// Take the last one out.
    fn pop(&mut self, d: usize) -> (Full<Vec<f32>>, Vec<i8>, Rounded) {
        let rounded = self.rounded.pop().expect("it holds one");
        let from = self.rounded.len() * d;
        let codes = self.codes.split_off(from);
        let row = self.away.pop().flatten();
        let full = if self.full.is_empty() {
            vec![]
        } else {
            self.full.split_off(from)
        };
        self.settle_away();
        (row.map_or(Full::Here(full), Full::Away), codes, rounded)
    }

    /// Put one in the place of the `i`th.
    fn put(&mut self, i: usize, (full, codes, rounded): (Full<Vec<f32>>, Vec<i8>, Rounded)) {
        let d = codes.len();
        match full {
            Full::Here(vector) => self.put_full(i, &vector),
            Full::Away(row) => {
                self.away.resize(self.rounded.len(), None);
                self.away[i] = Some(row);
            }
        }
        self.codes.write(i * d, &codes);
        self.rounded[i] = rounded;
    }

    /// Put the `i`th's vector in full in its place.
    fn put_full(&mut self, i: usize, vector: &[f32]) {
        self.hold_full(vector.len());
        self.full.write(i * vector.len(), vector);
        if let Some(row) = self.away.get_mut(i) {
            *row = None;
            self.settle_away();
        }
    }

    fn settle_away(&mut self) {
        if self.away.iter().all(Option::is_none) {
            self.away = vec![];
        }
    }

    /// Put on disk what will not grow.
    fn settle(&mut self) {
        if self.rounded.len() == BLOCK && self.away.is_empty() {
            self.full.settle(Read::Apart);
        }
    }
}

/// Vectors in full, end to end.
pub(crate) struct Vectors(Filed<f32>);

impl Vectors {
    /// On disk when they are a block's.
    pub(crate) fn of(vectors: Vec<f32>, dimensions: usize) -> Self {
        let whole = vectors.len() == BLOCK * dimensions;
        let mut vectors = Filed::Memory(vectors);
        if whole {
            vectors.settle(Read::Apart);
        }
        Self(vectors)
    }
}

/// A block's vectors that are away: each one's place in it, and where it is.
pub(crate) struct Wanted {
    block: usize,
    places: Vec<usize>,
    pub(crate) rows: Vec<Row>,
}

/// A vector as codes, written to `codes`.
pub(crate) fn round(vector: &[f32], codes: &mut [i8]) -> Rounded {
    let most = vector.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let scale = if most > 0.0 { most / 127.0 } else { 1.0 };
    let mut error = 0.0;
    for (code, x) in codes.iter_mut().zip(vector) {
        let nearest = (x / scale).round();
        *code = nearest as i8;
        error += (x - nearest * scale).powi(2);
    }
    Rounded {
        scale,
        error: error.sqrt(),
        length: dot(vector, vector).sqrt(),
    }
}

/// `a · b`, sixteen lanes at a time.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let (a, b) = (a.chunks_exact(16), b.chunks_exact(16));
    let rest: f32 = a
        .remainder()
        .iter()
        .zip(b.remainder())
        .map(|(x, y)| x * y)
        .sum();
    let mut lanes = [0.0f32; 16];
    for (x, y) in a.zip(b) {
        for i in 0..16 {
            lanes[i] += x[i] * y[i];
        }
    }
    lanes.iter().sum::<f32>() + rest
}

#[inline(always)]
fn dot_codes_in_lanes(a: &[i8], b: &[i8]) -> i64 {
    a.chunks(64)
        .zip(b.chunks(64))
        .map(|(x, y)| {
            i64::from(
                x.iter()
                    .zip(y)
                    .map(|(x, y)| i32::from(*x) * i32::from(*y))
                    .sum::<i32>(),
            )
        })
        .sum()
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_codes_dotprod(a: &[i8], b: &[i8]) -> i64 {
    dot_codes_in_lanes(a, b)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_codes_avx2(a: &[i8], b: &[i8]) -> i64 {
    dot_codes_in_lanes(a, b)
}

/// The codes' `a · b`, by the widest instructions this processor has.
fn dot_codes(a: &[i8], b: &[i8]) -> i64 {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: the processor has the instructions.
        return unsafe { dot_codes_dotprod(a, b) };
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has the instructions.
        return unsafe { dot_codes_avx2(a, b) };
    }
    dot_codes_in_lanes(a, b)
}

/// A vector's score and its key.
type Scored = (f32, u64);

/// Best first; of equals, by key.
fn best_first(a: &Scored, b: &Scored) -> std::cmp::Ordering {
    b.0.total_cmp(&a.0).then(a.1.cmp(&b.1))
}

fn best(mut scored: Vec<Scored>, k: usize) -> Vec<Scored> {
    if k < scored.len() {
        scored.select_nth_unstable_by(k, best_first);
        scored.truncate(k);
    }
    scored.sort_unstable_by(best_first);
    scored
}

impl ExactVectors {
    pub(crate) fn new(dimensions: usize, metric: DistanceMetric) -> Self {
        Self {
            dimensions,
            metric,
            keys: vec![],
            places: HashMap::new(),
            blocks: vec![],
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.keys.len()
    }

    /// The memory it holds and the system cannot take back, about: its keys,
    /// what their codes leave out, and the last block's vectors.
    pub(crate) fn bytes(&self) -> usize {
        self.len() * 64 + self.len() % BLOCK * 5 * self.dimensions
    }

    /// The vector in full at `place`.
    fn at(&self, place: usize) -> Full<&[f32]> {
        let (block, i, d) = (&self.blocks[place / BLOCK], place % BLOCK, self.dimensions);
        match block.where_away(i) {
            Some(row) => Full::Away(row.clone()),
            None => Full::Here(&block.full[i * d..][..d]),
        }
    }

    /// Every key and its vector, as compared.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (u64, Full<&[f32]>)> {
        self.keys
            .iter()
            .enumerate()
            .map(|(place, key)| (*key, self.at(place)))
    }

    /// The vectors away of the next block with any, from the `from`th on.
    pub(crate) fn wanted(&self, from: usize) -> Option<Wanted> {
        let of = |(block, its): (usize, &Block)| {
            let away = its.away.iter().enumerate();
            let (places, rows): (Vec<_>, Vec<_>) =
                away.filter_map(|(i, row)| Some((i, row.clone()?))).unzip();
            (!rows.is_empty()).then_some(Wanted {
                block,
                places,
                rows,
            })
        };
        self.blocks.iter().enumerate().skip(from).find_map(of)
    }

    /// Put what was `wanted` in its place, but for what has moved since, and
    /// say the block to look at next.
    pub(crate) fn read(&mut self, wanted: &Wanted, vectors: Vectors) -> usize {
        let d = self.dimensions;
        let Some(block) = self.blocks.get_mut(wanted.block) else {
            return wanted.block;
        };
        let still = |i: usize, row: &Row| block.where_away(i) == Some(row);
        let mut each = wanted.places.iter().zip(&wanted.rows);
        if block.full.is_empty()
            && block.rounded.len() == wanted.rows.len()
            && each.all(|(i, row)| still(*i, row))
        {
            block.full = vectors.0;
            block.away = vec![];
        } else {
            for ((i, row), vector) in wanted
                .places
                .iter()
                .zip(&wanted.rows)
                .zip(vectors.0.chunks_exact(d))
            {
                if block.where_away(*i) == Some(row) {
                    block.put_full(*i, vector);
                }
            }
            block.settle();
        }
        wanted.block + 1
    }

    /// `vector` as the metric compares it: at unit length when that is cosine.
    pub(crate) fn as_compared(&self, vector: &[f32]) -> Vec<f32> {
        let length = dot(vector, vector).sqrt();
        if self.metric == DistanceMetric::Cosine && length > 0.0 {
            vector.iter().map(|x| x / length).collect()
        } else {
            vector.to_vec()
        }
    }

    /// `key`'s vector, as compared, of the index's dimensions; one it holds is replaced.
    pub(crate) fn add(&mut self, key: u64, vector: &[f32]) {
        let mut codes = vec![0; self.dimensions];
        let rounded = round(vector, &mut codes);
        self.add_as(key, Full::Here(vector), &codes, rounded);
    }

    /// [`Self::add`], its codes known, wherever it is in full.
    pub(crate) fn add_as(&mut self, key: u64, full: Full<&[f32]>, codes: &[i8], rounded: Rounded) {
        self.remove(key);
        if self.keys.len().is_multiple_of(BLOCK) {
            self.blocks.push(Block::default());
        }
        let block = self.blocks.last_mut().expect("one was pushed");
        block.push(full, codes, rounded);
        if block.rounded.len() == BLOCK {
            block.codes.settle(Read::Whole);
            block.settle();
        }
        self.places.insert(key, self.keys.len());
        self.keys.push(key);
    }

    /// Forget `key`'s vector: the last one takes its place.
    pub(crate) fn remove(&mut self, key: u64) {
        let Some(place) = self.places.remove(&key) else {
            return;
        };
        let d = self.dimensions;
        let last = self.keys.len() - 1;
        self.keys.swap_remove(place);
        let block = self.blocks.last_mut().expect("it holds one");
        let moved = block.pop(d);
        if last.is_multiple_of(BLOCK) {
            self.blocks.pop();
        }
        if place != last {
            self.blocks[place / BLOCK].put(place % BLOCK, moved);
            self.places.insert(self.keys[place], place);
        }
    }

    /// A vector's score, higher nearer, by its product with the query.
    fn scored(&self, product: f32, length: f32) -> f32 {
        match self.metric {
            DistanceMetric::Cosine | DistanceMetric::Dot => product,
            // |q - v|² less |q|², which every vector shares, negated.
            DistanceMetric::Euclidean => 2.0 * product - length * length,
        }
    }

    /// How near `query`, as compared, the vector at `place` is; where that
    /// vector is, when it is neither here nor `fetched`.
    fn in_full(
        &self,
        query: &[f32],
        place: usize,
        fetched: &Fetched,
    ) -> std::result::Result<Scored, Row> {
        let product = match self.at(place) {
            Full::Here(vector) => dot(query, vector),
            Full::Away(row) => match fetched.get(&row) {
                Some(vector) => dot(query, vector),
                None => return Err(row),
            },
        };
        let length = self.blocks[place / BLOCK].rounded[place % BLOCK].length;
        Ok((self.scored(product, length), self.keys[place]))
    }

    /// The `k` nearest `query`, best first: each key and its distance, a
    /// cosine's one less the similarity, a dot product's negated, a Euclidean
    /// one's squared. Or the vectors it needs in full first, besides those
    /// here and `fetched`.
    pub(crate) fn search(
        &self,
        query: &[f32],
        k: usize,
        fetched: &Fetched,
    ) -> std::result::Result<Vec<(u64, f32)>, Vec<Row>> {
        let k = k.min(self.len());
        if k == 0 {
            return Ok(vec![]);
        }
        let d = self.dimensions;
        let query = self.as_compared(query);
        let mut codes = vec![0; d];
        let q = round(&query, &mut codes);
        // What summing `d` products in single precision may be off by, of the lengths' product.
        let summed = (d as f32 / 8.0 + 32.0) * f32::EPSILON;

        // Each vector's highest score its codes allow, and each block's best
        // lowest ones: the `k`th best of those is a floor for the results.
        let bounds: Vec<(Vec<f32>, Vec<Scored>)> = self
            .blocks
            .par_iter()
            .map(|block| {
                let mut highest = Vec::with_capacity(block.rounded.len());
                let mut lowest = Vec::with_capacity(block.rounded.len());
                for (v, its) in block.rounded.iter().zip(block.codes.chunks_exact(d)) {
                    let product = dot_codes(&codes, its) as f32 * q.scale * v.scale;
                    let off = (q.length + q.error) * v.error
                        + q.error * v.length
                        + summed * (q.length + q.error) * (v.length + v.error);
                    highest.push(self.scored(product + off, v.length));
                    lowest.push((self.scored(product - off, v.length), 0));
                }
                (highest, best(lowest, k))
            })
            .collect();
        let floors: Vec<_> = bounds.iter().flat_map(|(_, l)| l.iter().copied()).collect();
        let floor = best(floors, k)[k - 1].0;

        let mut near: Vec<(f32, usize)> = bounds
            .iter()
            .flat_map(|(highest, _)| highest)
            .enumerate()
            .filter(|(_, highest)| **highest >= floor)
            .map(|(place, highest)| (*highest, place))
            .collect();
        // Those that may score highest are read first: once the `k`th best
        // read beats all that the rest may, none of them needs to be.
        let mut found: Vec<Scored> = vec![];
        let mut next = READ_FIRST.max(k);
        while !near.is_empty() {
            let rest = near.len().saturating_sub(next);
            if rest > 0 {
                near.select_nth_unstable_by(rest, |a, b| a.0.total_cmp(&b.0));
            }
            let read = near.split_off(rest);
            let (scored, needed): (Vec<Scored>, Vec<Row>) = read
                .par_iter()
                .with_min_len(256)
                .map(|&(_, place)| self.in_full(&query, place, fetched))
                .partition_map(|scored| match scored {
                    Ok(scored) => Either::Left(scored),
                    Err(row) => Either::Right(row),
                });
            if !needed.is_empty() {
                return Err(needed);
            }
            found.extend(scored);
            found = best(found, k);
            if found.len() == k {
                let floor = found[k - 1].0;
                near.retain(|(highest, _)| *highest >= floor);
            }
            next *= 2;
        }
        let nearest = found.into_iter().map(|(score, key)| {
            let distance = match self.metric {
                DistanceMetric::Cosine => 1.0 - score,
                DistanceMetric::Dot => -score,
                DistanceMetric::Euclidean => (q.length * q.length - score).max(0.0),
            };
            (key, distance)
        });
        Ok(nearest.collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    /// A search of an index with every vector here.
    fn search(index: &ExactVectors, query: &[f32], k: usize) -> Vec<(u64, f32)> {
        index.search(query, k, &Fetched::new()).unwrap()
    }

    /// The nearest by scoring every vector in full, as the search scores them.
    fn by_all(index: &ExactVectors, query: &[f32], k: usize) -> Vec<u64> {
        let query = index.as_compared(query);
        let all = (0..index.len())
            .map(|p| index.in_full(&query, p, &Fetched::new()).unwrap())
            .collect();
        best(all, k).into_iter().map(|(_, key)| key).collect()
    }

    /// `n` vectors, most of them near copies of a few, the rest apart; and queries near each kind.
    fn vectors(
        n: usize,
        dimensions: usize,
        metric: DistanceMetric,
    ) -> (ExactVectors, Vec<Vec<f32>>) {
        let mut rng = StdRng::seed_from_u64(7);
        let mut around = |center: &[f32], by: f32| -> Vec<f32> {
            center
                .iter()
                .map(|x| x + by * rng.gen_range(-1.0f32..1.0))
                .collect()
        };
        let origin = vec![0.0; dimensions];
        let copied: Vec<Vec<f32>> = (0..20).map(|_| around(&origin, 1.0)).collect();
        let mut index = ExactVectors::new(dimensions, metric);
        let mut queries = vec![];
        for i in 0..n {
            let v = if i % 50 == 0 {
                around(&origin, 2.0)
            } else {
                around(&copied[i % 20], 0.05)
            };
            if i % (n / 20).max(1) == 0 {
                queries.push(around(&v, 0.5));
            }
            index.add(i as u64, &index.as_compared(&v));
        }
        (index, queries)
    }

    #[test]
    fn every_search_is_what_scoring_all_finds() {
        for metric in [
            DistanceMetric::Cosine,
            DistanceMetric::Dot,
            DistanceMetric::Euclidean,
        ] {
            for (n, dimensions) in [(1, 3), (40, 7), (3_000, 100), (20_000, 64)] {
                let (index, queries) = vectors(n, dimensions, metric);
                for q in &queries {
                    for k in [1, 10, 50] {
                        let found: Vec<u64> = search(&index, q, k)
                            .into_iter()
                            .map(|(key, _)| key)
                            .collect();
                        assert_eq!(
                            found,
                            by_all(&index, q, k),
                            "{metric:?}, {n} of {dimensions}, {k}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn what_is_removed_or_replaced_is_searched_as_it_is() {
        // Over a block's end, back under it, and to nothing.
        let (mut index, queries) = vectors(BLOCK + 500, 32, DistanceMetric::Cosine);
        for key in (0..BLOCK as u64 + 500).step_by(3) {
            index.remove(key);
        }
        index.remove(1_000_000);
        index.add(7, &index.as_compared(&queries[0]));
        assert_eq!(search(&index, &queries[0], 1)[0].0, 7);
        for q in &queries {
            let found: Vec<u64> = search(&index, q, 20)
                .into_iter()
                .map(|(key, _)| key)
                .collect();
            assert_eq!(found, by_all(&index, q, 20));
            assert!(found.iter().all(|key| key % 3 != 0));
        }
        for key in 0..BLOCK as u64 + 500 {
            index.remove(key);
        }
        assert!(search(&index, &queries[0], 5).is_empty() && index.blocks.is_empty());
    }

    #[test]
    fn a_vector_of_no_length_and_none_at_all() {
        let mut index = ExactVectors::new(3, DistanceMetric::Cosine);
        assert!(search(&index, &[1.0, 0.0, 0.0], 5).is_empty());
        index.add(1, &[0.0, 0.0, 0.0]);
        index.add(2, &index.as_compared(&[2.0, 0.0, 0.0]));
        let found = search(&index, &[1.0, 0.0, 0.0], 5);
        assert_eq!(found.iter().map(|f| f.0).collect::<Vec<_>>(), [2, 1]);
        assert!(found[0].1.abs() < 1e-6);
    }

    /// Read by its codes, an index changed before its vectors in full are here
    /// finds what one with all of them does, and is it once they are.
    #[test]
    fn vectors_away_are_found_as_those_here() {
        let d = 16;
        let (all, queries) = vectors(3 * BLOCK + 700, d, DistanceMetric::Cosine);
        let file = Arc::new(File {
            id: ContentId::new(fluree_db_core::ContentKind::GraphSourceSnapshot, b"f"),
            at: 0,
        });
        let in_file: Vec<Vec<f32>> = all.iter().map(|(_, v)| here(v).to_vec()).collect();
        let (mut away, mut same) = (all, vectors(0, d, DistanceMetric::Cosine).0);
        away.blocks.clear();
        away.places.clear();
        for (key, v) in std::mem::take(&mut away.keys).into_iter().zip(&in_file) {
            let mut codes = vec![0; d];
            let rounded = round(v, &mut codes);
            let row = Row {
                file: file.clone(),
                row: key as u32,
            };
            away.add_as(key, Full::Away(row), &codes, rounded);
            same.add(key, v);
        }
        let read = |rows: &[Row]| -> Vec<Vec<f32>> {
            let each = rows.iter().map(|r| in_file[r.row as usize].clone());
            each.collect()
        };
        let check = |away: &ExactVectors, same: &ExactVectors| {
            for q in &queries {
                let mut fetched = Fetched::new();
                let found = loop {
                    match away.search(q, 20, &fetched) {
                        Ok(found) => break found,
                        Err(rows) => {
                            let read = read(&rows);
                            fetched.extend(rows.into_iter().zip(read));
                        }
                    }
                };
                assert_eq!(found, search(same, q, 20));
            }
        };
        check(&away, &same);
        // The first block is read as it changes: some moved out of the last
        // into it, some gone, some new, some replaced.
        let wanted = away.wanted(0).unwrap();
        let change = |index: &mut ExactVectors| {
            (0..500).step_by(3).for_each(|key| index.remove(key));
            (0..300).for_each(|i| index.add(900_000 + i, &in_file[i as usize + 40]));
            (1_000..1_040).for_each(|key| index.add(key, &in_file[key as usize + 7]));
        };
        change(&mut away);
        change(&mut same);
        check(&away, &same);
        away.read(&wanted, Vectors::of(read(&wanted.rows).concat(), d));
        check(&away, &same);
        let mut from = 0;
        while let Some(wanted) = away.wanted(from).or_else(|| away.wanted(0)) {
            from = away.read(&wanted, Vectors::of(read(&wanted.rows).concat(), d));
        }
        check(&away, &same);
        assert!(away.blocks.iter().all(|b| b.away.is_empty()));
        let full = |index: &ExactVectors| -> Vec<(u64, Vec<f32>)> {
            let each = index.iter().map(|(key, v)| (key, here(v).to_vec()));
            each.collect()
        };
        assert_eq!(full(&away), full(&same));
    }

    fn here(vector: Full<&[f32]>) -> &[f32] {
        match vector {
            Full::Here(vector) => vector,
            Full::Away(_) => panic!("it is read"),
        }
    }

    /// `cargo test --release --features vector a_million -- --ignored --nocapture`
    #[test]
    #[ignore = "five gigabytes of vectors: run it by name"]
    fn a_million_are_searched_as_scoring_all_would() {
        let n = std::env::var("VECTORS")
            .ok()
            .and_then(|n| n.parse().ok())
            .unwrap_or(1_000_000);
        let (index, queries) = vectors(n, 1_024, DistanceMetric::Cosine);
        let mut took = vec![];
        for q in &queries {
            let began = std::time::Instant::now();
            let found = search(&index, q, 50);
            took.push(began.elapsed());
            assert_eq!(
                found.into_iter().map(|f| f.0).collect::<Vec<_>>(),
                by_all(&index, q, 50)
            );
        }
        took.sort();
        println!(
            "{n} vectors: median {:?}, most {:?}",
            took[took.len() / 2],
            took[took.len() - 1]
        );
    }
}
