//! Exact nearest neighbors, whatever the number of vectors.
//!
//! A search reads four bits a dimension of every vector, which bound each
//! one's score: its codes' product, give or take what the rounding may have
//! changed ([`SURE`]). Those whose bound reaches the `k`th best are then
//! scored in full, however many they are. So its results are those of scoring
//! every vector in full; a graph over the vectors, or a shortlist of a fixed
//! length, instead loses what lies apart from the rest once much of the index
//! is near copies (a sender's mails).
//!
//! The codes are all a search needs to begin, so an index read from storage
//! has them first: a vector in full is [`Row`] of a file until it is read,
//! and a search says which ones it needs.

use std::cmp::Ordering;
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

/// How many standard deviations a score by codes is taken to be off by, at
/// most. What rounding takes from a vector points anywhere across it, so along
/// a query it is normal, and as large as chance has it in so many dimensions
/// (as RaBitQ bounds it, arxiv.org/abs/2409.09913): of a hundred thousand
/// searches, one may miss one of its results.
const SURE: f32 = 5.0;

/// The codes of a vector, two to a byte.
pub(crate) const fn coded(dimensions: usize) -> usize {
    dimensions.div_ceil(2)
}

/// Vectors by place, each also as four bits a dimension.
pub(crate) struct ExactVectors {
    dimensions: usize,
    metric: DistanceMetric,
    /// Every block full but the last: the vector at `place` is in `place / BLOCK`.
    blocks: Vec<Block>,
}

#[derive(Default)]
struct Block {
    /// The vectors, end to end; unit vectors when the metric is cosine. In
    /// the place of one away, anything; empty while every one is.
    full: Filed<f32>,
    /// Where each is that is not read yet; empty once all are here.
    away: Vec<Option<Row>>,
    /// Each one's [`coded`] bytes, end to end.
    codes: Filed<u8>,
    rounded: Vec<Rounded>,
}

/// What a vector's codes leave out.
#[derive(Clone, Copy)]
pub(crate) struct Rounded {
    /// What the codes' product with a query is multiplied by to be the vector's.
    pub(crate) scale: f32,
    /// The length of what that leaves out, which is square to the vector.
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

    fn push(&mut self, d: usize, full: Full<&[f32]>, codes: &[u8], rounded: Rounded) {
        let before = self.rounded.len();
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
    fn pop(&mut self, d: usize) -> (Full<Vec<f32>>, Vec<u8>, Rounded) {
        let rounded = self.rounded.pop().expect("it holds one");
        let from = self.rounded.len() * d;
        let codes = self.codes.split_off(self.rounded.len() * coded(d));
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
    fn put(&mut self, i: usize, (full, codes, rounded): (Full<Vec<f32>>, Vec<u8>, Rounded)) {
        match full {
            Full::Here(vector) => self.put_full(i, &vector),
            Full::Away(row) => {
                self.away.resize(self.rounded.len(), None);
                self.away[i] = Some(row);
            }
        }
        self.codes.write(i * codes.len(), &codes);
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

/// A code is one of sixteen steps, each named by the odd number in its middle:
/// -15, -13 … 15.
fn step(code: u8) -> i8 {
    2 * code as i8 - 15
}

/// How many dimensions' codes are together: the first half's are the low four
/// bits of their bytes, the second half's the high.
const TOGETHER: usize = 64;

/// Where the code of dimension `i` of `d` is: its byte, and how far up in it.
fn code_at(i: usize, d: usize) -> (usize, u32) {
    let (from, i) = (i - i % TOGETHER, i % TOGETHER);
    let half = coded(TOGETHER.min(d - from));
    (from / 2 + i % half, 4 * (i / half) as u32)
}

/// A vector as codes, written to `codes`, [`coded`] zeros.
pub(crate) fn round(vector: &[f32], codes: &mut [u8]) -> Rounded {
    let squared = dot(vector, vector);
    let most = vector.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let code = |x: f32, step: f32| ((x / step).floor() + 8.0).clamp(0.0, 15.0) as u8;
    // How long a step is to be: a few that cut off the largest numbers, the
    // rest then nearer, and the one that leaves the codes nearest the vector.
    let (mut nearest, mut best, mut along) = (0.0, 0.0, 0.0);
    for tenths in 4..=10 {
        let each = most * tenths as f32 / 80.0;
        let (mut with, mut own) = (0.0f32, 0.0f32);
        for x in vector {
            let s = f32::from(step(code(*x, each)));
            with += s * x;
            own += s * s;
        }
        let near = with * with / own;
        if near > nearest {
            (nearest, best, along) = (near, each, with);
        }
    }
    if nearest == 0.0 {
        return Rounded {
            scale: 0.0,
            error: 0.0,
            length: squared.sqrt(),
        };
    }
    for (i, x) in vector.iter().enumerate() {
        let (byte, up) = code_at(i, vector.len());
        codes[byte] |= code(*x, best) << up;
    }
    Rounded {
        scale: squared / along,
        error: (squared * (squared / nearest - 1.0).max(0.0)).sqrt(),
        length: squared.sqrt(),
    }
}

/// A query as a byte a dimension: the codes, one's worth, and the length of
/// what rounding took from it.
fn round_query(query: &[f32]) -> (Vec<i8>, f32, f32) {
    let most = query.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let scale = if most > 0.0 { most / 127.0 } else { 1.0 };
    let codes: Vec<i8> = query.iter().map(|x| (x / scale).round() as i8).collect();
    let off = query.iter().zip(&codes);
    let error: f32 = off.map(|(x, c)| (x - f32::from(*c) * scale).powi(2)).sum();
    (codes, scale, error.sqrt())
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
fn dot_codes_in_lanes(query: &[i8], codes: &[u8]) -> i32 {
    let whole = query.chunks_exact(TOGETHER);
    let rest = whole.remainder();
    let mut sum = 0;
    for (q, c) in whole.zip(codes.chunks_exact(TOGETHER / 2)) {
        let mut steps = [0i8; TOGETHER];
        let (low, high) = steps.split_at_mut(TOGETHER / 2);
        for ((low, high), c) in low.iter_mut().zip(high).zip(c) {
            *low = step(c & 15);
            *high = step(c >> 4);
        }
        let each = q.iter().zip(&steps);
        sum += each
            .map(|(q, s)| i32::from(*q) * i32::from(*s))
            .sum::<i32>();
    }
    let codes = &codes[(query.len() - rest.len()) / 2..];
    for (i, q) in rest.iter().enumerate() {
        let (byte, up) = code_at(i, rest.len());
        sum += i32::from(*q) * i32::from(step(codes[byte] >> up & 15));
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_codes_dotprod(query: &[i8], codes: &[u8]) -> i32 {
    dot_codes_in_lanes(query, codes)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_codes_avx2(query: &[i8], codes: &[u8]) -> i32 {
    dot_codes_in_lanes(query, codes)
}

/// A query's codes by a vector's, by the widest instructions this processor has.
fn dot_codes(query: &[i8], codes: &[u8]) -> i32 {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: the processor has the instructions.
        return unsafe { dot_codes_dotprod(query, codes) };
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has the instructions.
        return unsafe { dot_codes_avx2(query, codes) };
    }
    dot_codes_in_lanes(query, codes)
}

/// A vector's score and its place.
type Scored = (f32, usize);

/// The `k` best, best first; of equals, as `of_equals` has their places.
fn best(
    mut scored: Vec<Scored>,
    k: usize,
    of_equals: impl Fn(usize, usize) -> Ordering,
) -> Vec<Scored> {
    let best_first = |a: &Scored, b: &Scored| b.0.total_cmp(&a.0).then_with(|| of_equals(a.1, b.1));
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
            blocks: vec![],
        }
    }

    pub(crate) fn len(&self) -> usize {
        let before = self.blocks.len().saturating_sub(1) * BLOCK;
        self.blocks.last().map_or(0, |b| before + b.rounded.len())
    }

    /// The memory it holds and the system cannot take back, about: what
    /// their codes leave out, and the last block's vectors.
    pub(crate) fn bytes(&self) -> usize {
        self.len() * size_of::<Rounded>()
            + self.len() % BLOCK * (4 * self.dimensions + coded(self.dimensions))
    }

    /// The vector in full at `place`.
    fn at(&self, place: usize) -> Full<&[f32]> {
        let (block, i, d) = (&self.blocks[place / BLOCK], place % BLOCK, self.dimensions);
        match block.where_away(i) {
            Some(row) => Full::Away(row.clone()),
            None => Full::Here(&block.full[i * d..][..d]),
        }
    }

    /// Every vector, as compared, in their places' order.
    pub(crate) fn iter(&self) -> impl Iterator<Item = Full<&[f32]>> {
        (0..self.len()).map(|place| self.at(place))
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

    /// A vector, as compared, of the index's dimensions, after the rest.
    pub(crate) fn push(&mut self, vector: &[f32]) {
        let mut codes = vec![0; coded(self.dimensions)];
        let rounded = round(vector, &mut codes);
        self.push_as(Full::Here(vector), &codes, rounded);
    }

    /// [`Self::push`], its codes known, wherever it is in full.
    pub(crate) fn push_as(&mut self, full: Full<&[f32]>, codes: &[u8], rounded: Rounded) {
        if self.len().is_multiple_of(BLOCK) {
            self.blocks.push(Block::default());
        }
        let block = self.blocks.last_mut().expect("one was pushed");
        block.push(self.dimensions, full, codes, rounded);
        if block.rounded.len() == BLOCK {
            block.codes.settle(Read::Whole);
            block.settle();
        }
    }

    /// Forget the vector at `place`: the last one takes its place.
    pub(crate) fn swap_remove(&mut self, place: usize) {
        let last = self.len() - 1;
        let block = self.blocks.last_mut().expect("it holds one");
        let moved = block.pop(self.dimensions);
        if last.is_multiple_of(BLOCK) {
            self.blocks.pop();
        }
        if place != last {
            self.blocks[place / BLOCK].put(place % BLOCK, moved);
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
        Ok((self.scored(product, length), place))
    }

    /// The `k` nearest `query`, best first, of equals as `of_equals` has
    /// their places: each one's place and its distance, a
    /// cosine's one less the similarity, a dot product's negated, a Euclidean
    /// one's squared. Or the vectors it needs in full first, besides those
    /// here and `fetched`.
    pub(crate) fn search(
        &self,
        query: &[f32],
        k: usize,
        fetched: &Fetched,
        of_equals: impl Fn(usize, usize) -> Ordering,
    ) -> std::result::Result<Vec<(usize, f32)>, Vec<Row>> {
        let k = k.min(self.len());
        if k == 0 {
            return Ok(vec![]);
        }
        let d = self.dimensions;
        let query = self.as_compared(query);
        let (codes, worth, error) = round_query(&query);
        let length = dot(&query, &query).sqrt();
        // Of two lengths' product, what chance leaves of it, or all there is.
        let chance = (SURE / (d.max(2) as f32 - 1.0).sqrt()).min(1.0);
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
                for (v, its) in block.rounded.iter().zip(block.codes.chunks_exact(coded(d))) {
                    let product = dot_codes(&codes, its) as f32 * worth * v.scale;
                    let held = v.length + v.error;
                    let off = chance * (length * v.error + error * held)
                        + summed * (length + error) * held;
                    highest.push(self.scored(product + off, v.length));
                    lowest.push((self.scored(product - off, v.length), 0));
                }
                (highest, best(lowest, k, |_, _| Ordering::Equal))
            })
            .collect();
        let floors: Vec<_> = bounds.iter().flat_map(|(_, l)| l.iter().copied()).collect();
        let floor = best(floors, k, |_, _| Ordering::Equal)[k - 1].0;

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
            found = best(found, k, &of_equals);
            if found.len() == k {
                let floor = found[k - 1].0;
                near.retain(|(highest, _)| *highest >= floor);
            }
            next *= 2;
        }
        let nearest = found.into_iter().map(|(score, place)| {
            let distance = match self.metric {
                DistanceMetric::Cosine => 1.0 - score,
                DistanceMetric::Dot => -score,
                DistanceMetric::Euclidean => (length * length - score).max(0.0),
            };
            (place, distance)
        });
        Ok(nearest.collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    /// An index, and the key of the vector at each place.
    struct Keyed(ExactVectors, Vec<u64>);

    impl Keyed {
        fn add(&mut self, key: u64, vector: &[f32]) {
            self.remove(key);
            self.0.push(vector);
            self.1.push(key);
        }

        fn remove(&mut self, key: u64) {
            if let Some(place) = self.1.iter().position(|k| *k == key) {
                self.0.swap_remove(place);
                self.1.swap_remove(place);
            }
        }

        fn search(
            &self,
            query: &[f32],
            k: usize,
            fetched: &Fetched,
        ) -> std::result::Result<Vec<(u64, f32)>, Vec<Row>> {
            let found = self.0.search(query, k, fetched, |a, b| a.cmp(&b))?;
            Ok(found.into_iter().map(|(p, d)| (self.1[p], d)).collect())
        }
    }

    /// A search of an index with every vector here.
    fn search(index: &Keyed, query: &[f32], k: usize) -> Vec<(u64, f32)> {
        index.search(query, k, &Fetched::new()).unwrap()
    }

    /// The nearest by scoring every vector in full, as the search scores them.
    fn by_all(Keyed(index, keys): &Keyed, query: &[f32], k: usize) -> Vec<u64> {
        let query = index.as_compared(query);
        let all = (0..index.len())
            .map(|p| index.in_full(&query, p, &Fetched::new()).unwrap())
            .collect();
        best(all, k, |a, b| a.cmp(&b))
            .into_iter()
            .map(|(_, place)| keys[place])
            .collect()
    }

    /// `n` vectors, most of them near copies of a few, the rest apart; and queries near each kind.
    fn vectors(n: usize, dimensions: usize, metric: DistanceMetric) -> (Keyed, Vec<Vec<f32>>) {
        let mut rng = StdRng::seed_from_u64(7);
        let mut around = |center: &[f32], by: f32| -> Vec<f32> {
            center
                .iter()
                .map(|x| x + by * rng.gen_range(-1.0f32..1.0))
                .collect()
        };
        let origin = vec![0.0; dimensions];
        let copied: Vec<Vec<f32>> = (0..20).map(|_| around(&origin, 1.0)).collect();
        let mut index = Keyed(ExactVectors::new(dimensions, metric), vec![]);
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
            index.add(i as u64, &index.0.as_compared(&v));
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
        index.add(7, &index.0.as_compared(&queries[0]));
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
        assert!(search(&index, &queries[0], 5).is_empty() && index.0.blocks.is_empty());
    }

    #[test]
    fn a_vector_of_no_length_and_none_at_all() {
        let mut index = Keyed(ExactVectors::new(3, DistanceMetric::Cosine), vec![]);
        assert!(search(&index, &[1.0, 0.0, 0.0], 5).is_empty());
        index.add(1, &[0.0, 0.0, 0.0]);
        index.add(2, &index.0.as_compared(&[2.0, 0.0, 0.0]));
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
        let in_file: Vec<Vec<f32>> = all.0.iter().map(|v| here(v).to_vec()).collect();
        let (mut away, mut same) = (all, vectors(0, d, DistanceMetric::Cosine).0);
        away.0.blocks.clear();
        for (key, v) in away.1.iter().zip(&in_file) {
            let mut codes = vec![0; coded(d)];
            let rounded = round(v, &mut codes);
            let row = Row {
                file: file.clone(),
                row: *key as u32,
            };
            away.0.push_as(Full::Away(row), &codes, rounded);
            same.add(*key, v);
        }
        let read = |rows: &[Row]| -> Vec<Vec<f32>> {
            let each = rows.iter().map(|r| in_file[r.row as usize].clone());
            each.collect()
        };
        let check = |away: &Keyed, same: &Keyed| {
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
        let wanted = away.0.wanted(0).unwrap();
        let change = |index: &mut Keyed| {
            (0..500).step_by(3).for_each(|key| index.remove(key));
            (0..300).for_each(|i| index.add(900_000 + i, &in_file[i as usize + 40]));
            (1_000..1_040).for_each(|key| index.add(key, &in_file[key as usize + 7]));
        };
        change(&mut away);
        change(&mut same);
        check(&away, &same);
        away.0
            .read(&wanted, Vectors::of(read(&wanted.rows).concat(), d));
        check(&away, &same);
        let mut from = 0;
        while let Some(wanted) = away.0.wanted(from).or_else(|| away.0.wanted(0)) {
            from = away
                .0
                .read(&wanted, Vectors::of(read(&wanted.rows).concat(), d));
        }
        check(&away, &same);
        assert!(away.0.blocks.iter().all(|b| b.away.is_empty()));
        let full = |index: &Keyed| -> Vec<(u64, Vec<f32>)> {
            let each = index.1.iter().zip(index.0.iter());
            each.map(|(key, v)| (*key, here(v).to_vec())).collect()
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
