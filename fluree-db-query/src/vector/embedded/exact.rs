//! Exact nearest neighbors, whatever the number of vectors.
//!
//! A search reads one byte a dimension of every vector, which bounds each
//! one's score: its codes' product, give or take what rounding to a byte can
//! have changed. Those whose bound reaches the `k`th best are then scored in
//! full. So its results are those of scoring every vector in full, always; a
//! graph over the vectors instead loses what lies apart from the rest once
//! much of the index is near copies (a sender's mails).

use hashbrown::HashMap;
use rayon::prelude::*;

use super::super::DistanceMetric;

/// Vectors a thread scans at a time.
const CHUNK: usize = 4_096;

/// Vectors by key, each also as one byte a dimension.
pub(crate) struct ExactVectors {
    dimensions: usize,
    metric: DistanceMetric,
    keys: Vec<u64>,
    /// Each key's place.
    places: HashMap<u64, usize>,
    /// The vectors, end to end; unit vectors when the metric is cosine.
    full: Vec<f32>,
    codes: Vec<i8>,
    rounded: Vec<Rounded>,
}

/// What a vector's codes leave out.
#[derive(Clone, Copy)]
struct Rounded {
    /// A code's worth.
    scale: f32,
    /// The length of what rounding took from the vector.
    error: f32,
    /// The vector's length.
    length: f32,
}

/// A vector as codes, written to `codes`.
fn round(vector: &[f32], codes: &mut [i8]) -> Rounded {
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
            full: vec![],
            codes: vec![],
            rounded: vec![],
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.keys.len()
    }

    /// Room for `more` vectors.
    pub(crate) fn reserve(&mut self, more: usize) {
        self.keys.reserve(more);
        self.places.reserve(more);
        self.full.reserve(more * self.dimensions);
        self.codes.reserve(more * self.dimensions);
        self.rounded.reserve(more);
    }

    fn vector(&self, place: usize) -> &[f32] {
        &self.full[place * self.dimensions..][..self.dimensions]
    }

    /// As the metric compares it: at unit length when that is cosine.
    fn as_compared(&self, vector: &[f32]) -> Vec<f32> {
        let length = dot(vector, vector).sqrt();
        if self.metric == DistanceMetric::Cosine && length > 0.0 {
            vector.iter().map(|x| x / length).collect()
        } else {
            vector.to_vec()
        }
    }

    /// `key`'s vector, of the index's dimensions; one it holds is replaced.
    pub(crate) fn add(&mut self, key: u64, vector: &[f32]) {
        self.remove(key);
        let vector = self.as_compared(vector);
        self.push(key, &vector);
    }

    fn push(&mut self, key: u64, vector: &[f32]) {
        let at = self.codes.len();
        self.codes.resize(at + self.dimensions, 0);
        self.rounded.push(round(vector, &mut self.codes[at..]));
        self.full.extend_from_slice(vector);
        self.places.insert(key, self.keys.len());
        self.keys.push(key);
    }

    /// Forget `key`'s vector: the last one takes its place.
    pub(crate) fn remove(&mut self, key: u64) {
        let Some(place) = self.places.remove(&key) else {
            return;
        };
        let last = self.keys.len() - 1;
        let d = self.dimensions;
        self.keys.swap_remove(place);
        self.rounded.swap_remove(place);
        if place != last {
            self.full.copy_within(last * d..(last + 1) * d, place * d);
            self.codes.copy_within(last * d..(last + 1) * d, place * d);
            self.places.insert(self.keys[place], place);
        }
        self.full.truncate(last * d);
        self.codes.truncate(last * d);
    }

    /// A vector's score, higher nearer, by its product with the query.
    fn scored(&self, product: f32, length: f32) -> f32 {
        match self.metric {
            DistanceMetric::Cosine | DistanceMetric::Dot => product,
            // |q - v|² less |q|², which every vector shares, negated.
            DistanceMetric::Euclidean => 2.0 * product - length * length,
        }
    }

    /// The `k` nearest `query`, best first: each key and its distance, a
    /// cosine's one less the similarity, a dot product's negated, a Euclidean
    /// one's squared.
    pub(crate) fn search(&self, query: &[f32], k: usize) -> Vec<(u64, f32)> {
        let k = k.min(self.len());
        if k == 0 {
            return vec![];
        }
        let d = self.dimensions;
        let query = self.as_compared(query);
        let mut codes = vec![0; d];
        let q = round(&query, &mut codes);
        // What summing `d` products in single precision may be off by, of the lengths' product.
        let summed = (d as f32 / 8.0 + 32.0) * f32::EPSILON;

        // Each vector's highest score its codes allow, and each chunk's best
        // lowest ones: the `k`th best of those is a floor for the results.
        let chunks: Vec<(Vec<f32>, Vec<Scored>)> = self
            .rounded
            .par_chunks(CHUNK)
            .zip(self.codes.par_chunks(CHUNK * d))
            .map(|(rounded, all)| {
                let mut highest = Vec::with_capacity(rounded.len());
                let mut lowest = Vec::with_capacity(rounded.len());
                for (v, its) in rounded.iter().zip(all.chunks_exact(d)) {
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
        let floors: Vec<_> = chunks.iter().flat_map(|(_, l)| l.iter().copied()).collect();
        let floor = best(floors, k)[k - 1].0;

        let near: Vec<usize> = chunks
            .iter()
            .flat_map(|(highest, _)| highest)
            .enumerate()
            .filter(|(_, highest)| **highest >= floor)
            .map(|(place, _)| place)
            .collect();
        let scored = near
            .par_iter()
            .with_min_len(256)
            .map(|&p| {
                (
                    self.scored(dot(&query, self.vector(p)), self.rounded[p].length),
                    self.keys[p],
                )
            })
            .collect();
        best(scored, k)
            .into_iter()
            .map(|(score, key)| {
                let distance = match self.metric {
                    DistanceMetric::Cosine => 1.0 - score,
                    DistanceMetric::Dot => -score,
                    DistanceMetric::Euclidean => (q.length * q.length - score).max(0.0),
                };
                (key, distance)
            })
            .collect()
    }

    /// Every key, then every vector, little-endian.
    pub(crate) fn write(&self, out: &mut Vec<u8>) {
        out.reserve(self.len() * (8 + 4 * self.dimensions));
        out.extend(self.keys.iter().flat_map(|k| k.to_le_bytes()));
        out.extend(self.full.iter().flat_map(|x| x.to_le_bytes()));
    }

    /// What [`Self::write`] wrote; none when it is no whole number of vectors, or a key is held twice.
    pub(crate) fn read(dimensions: usize, metric: DistanceMetric, bytes: &[u8]) -> Option<Self> {
        let each = 8 + 4 * dimensions;
        let n = bytes.len() / each;
        if bytes.len() != n * each {
            return None;
        }
        let (keys, vectors) = bytes.split_at(8 * n);
        let mut read = Self::new(dimensions, metric);
        read.keys = keys
            .chunks_exact(8)
            .map(|b| u64::from_le_bytes(b.try_into().expect("eight")))
            .collect();
        read.places = read
            .keys
            .iter()
            .enumerate()
            .map(|(place, key)| (*key, place))
            .collect();
        read.full = vectors
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().expect("four")))
            .collect();
        read.codes = vec![0; n * dimensions];
        read.rounded = read
            .codes
            .par_chunks_mut(dimensions.max(1))
            .zip(read.full.par_chunks(dimensions.max(1)))
            .map(|(codes, vector)| round(vector, codes))
            .collect();
        (read.places.len() == n).then_some(read)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    /// The nearest by scoring every vector in full, as the search scores them.
    fn by_all(index: &ExactVectors, query: &[f32], k: usize) -> Vec<u64> {
        let query = index.as_compared(query);
        let all = (0..index.len())
            .map(|p| {
                (
                    index.scored(dot(&query, index.vector(p)), index.rounded[p].length),
                    index.keys[p],
                )
            })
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
        index.reserve(n);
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
            index.add(i as u64, &v);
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
                        let found: Vec<u64> =
                            index.search(q, k).into_iter().map(|(key, _)| key).collect();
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
    fn what_is_removed_replaced_or_read_back_is_searched_as_it_is() {
        let (mut index, queries) = vectors(500, 32, DistanceMetric::Cosine);
        for key in (0..500).step_by(3) {
            index.remove(key);
        }
        index.remove(499);
        index.remove(10_000);
        index.add(7, &queries[0]);
        assert_eq!(index.search(&queries[0], 1)[0].0, 7);
        let mut bytes = vec![];
        index.write(&mut bytes);
        let read = ExactVectors::read(32, DistanceMetric::Cosine, &bytes).unwrap();
        for q in &queries {
            let found = index.search(q, 20);
            assert_eq!(
                found.iter().map(|f| f.0).collect::<Vec<_>>(),
                by_all(&index, q, 20)
            );
            assert!(found.iter().all(|(key, _)| key % 3 != 0));
            assert_eq!(found, read.search(q, 20));
        }
        assert!(ExactVectors::read(32, DistanceMetric::Cosine, &bytes[1..]).is_none());
    }

    #[test]
    fn a_vector_of_no_length_and_none_at_all() {
        let mut index = ExactVectors::new(3, DistanceMetric::Cosine);
        assert!(index.search(&[1.0, 0.0, 0.0], 5).is_empty());
        index.add(1, &[0.0, 0.0, 0.0]);
        index.add(2, &[2.0, 0.0, 0.0]);
        let found = index.search(&[1.0, 0.0, 0.0], 5);
        assert_eq!(found.iter().map(|f| f.0).collect::<Vec<_>>(), [2, 1]);
        assert!(found[0].1.abs() < 1e-6);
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
            let found = index.search(q, 50);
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
