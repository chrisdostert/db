//! Vector Index Implementation
//!
//! This module implements the core `VectorIndex` struct over its vectors
//! and the documents they are of.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::bm25::index::{GraphSourceWatermark, PropertyDeps};

use super::super::DistanceMetric;
use super::error::{Result, VectorError};
use super::exact::{ExactVectors, Fetched, Full, Rounded, Row, Vectors, Wanted};
use super::names::Names;
use super::stored::Saved;

/// How much of what its indexing query answers a new index has so far.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Built {
    /// All of it.
    #[default]
    Whole,
    /// The documents up to this IRI, in their order: those after it are still
    /// to be read, by whoever syncs the index next.
    To(Arc<str>),
}

/// Metadata for a vector index snapshot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorIndexMetadata {
    /// Vector dimensions
    pub dimensions: usize,
    /// Distance metric
    pub metric: DistanceMetric,
    /// Number of vectors in the index
    pub vector_count: usize,
    /// How much of it is built
    #[serde(default)]
    pub built: Built,
}

impl VectorIndexMetadata {
    /// Create metadata for a new index.
    pub fn new(dimensions: usize, metric: DistanceMetric, vector_count: usize) -> Self {
        Self {
            dimensions,
            metric,
            vector_count,
            built: Built::Whole,
        }
    }
}

/// Result from a vector search operation.
#[derive(Debug, Clone)]
pub struct VectorSearchResult {
    /// Document IRI
    pub iri: Arc<str>,
    /// Source ledger alias
    pub ledger_alias: Arc<str>,
    /// Similarity score (higher is better)
    pub score: f64,
}

/// Property dependencies for vector index incremental updates.
///
/// Tracks both the embedding property AND query WHERE dependencies
/// (like type constraints and filter properties).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VectorPropertyDeps {
    /// The embedding property IRI
    pub embedding_property: Arc<str>,
    /// Additional properties from the indexing query's WHERE clause
    pub query_deps: PropertyDeps,
}

impl VectorPropertyDeps {
    /// Create new vector property dependencies.
    pub fn new(embedding_property: impl Into<Arc<str>>) -> Self {
        Self {
            embedding_property: embedding_property.into(),
            query_deps: PropertyDeps::new(),
        }
    }

    /// Create from embedding property and indexing query.
    pub fn from_query(embedding_property: &str, query: &serde_json::Value) -> Self {
        let mut deps = PropertyDeps::from_indexing_query(query);
        // Ensure embedding property is also tracked
        deps.add(embedding_property);

        Self {
            embedding_property: Arc::from(embedding_property),
            query_deps: deps,
        }
    }

    /// Get all tracked property IRIs.
    pub fn all_properties(&self) -> impl Iterator<Item = &Arc<str>> {
        std::iter::once(&self.embedding_property).chain(self.query_deps.property_iris.iter())
    }
}

/// Embedded vector index: exact, whatever its size ([`ExactVectors`]).
pub struct VectorIndex {
    /// The vectors
    inner: ExactVectors,
    /// The document at each one's place
    names: Names,
    /// Index metadata
    pub metadata: VectorIndexMetadata,
    /// Multi-ledger watermarks
    pub watermark: GraphSourceWatermark,
    /// Property dependencies for incremental updates
    pub property_deps: VectorPropertyDeps,
    /// The files that hold it, when any do (`stored`)
    pub(crate) saved: Option<Saved>,
}

/// A document: its ledger's alias and its IRI.
pub(crate) type Document = (Arc<str>, Arc<str>);
pub(crate) type ChangesOf = BTreeMap<Document, Option<Vec<f32>>>;

/// What changes in an index: each document's vector, as compared, or none
/// when it goes.
#[derive(Debug, Default)]
pub struct VectorChanges {
    pub(crate) of: ChangesOf,
    /// How much of the index is built with them, when that changes.
    pub built: Option<Built>,
}

impl VectorChanges {
    /// How many documents change.
    pub fn len(&self) -> usize {
        self.of.len()
    }

    /// Whether none does.
    pub fn is_empty(&self) -> bool {
        self.of.is_empty()
    }
}

impl std::fmt::Debug for VectorIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VectorIndex")
            .field("metadata", &self.metadata)
            .field("watermark", &self.watermark)
            .field("property_deps", &self.property_deps)
            .field("documents", &self.len())
            .finish()
    }
}

impl VectorIndex {
    /// Create a new empty vector index.
    pub fn new(dimensions: usize, metric: DistanceMetric) -> Result<Self> {
        Ok(Self {
            inner: ExactVectors::new(dimensions, metric),
            names: Names::default(),
            metadata: VectorIndexMetadata::new(dimensions, metric, 0),
            watermark: GraphSourceWatermark::new(),
            property_deps: VectorPropertyDeps::default(),
            saved: None,
        })
    }

    /// Add a vector to the index, unless it has the document's already.
    pub fn add(&mut self, ledger_alias: &str, iri: &str, vector: &[f32]) -> Result<()> {
        let vector = self.as_compared(vector)?;
        if !self.contains(ledger_alias, iri) {
            self.inner.push(&vector);
            self.names.push((ledger_alias, iri));
            self.metadata.vector_count = self.len();
        }
        Ok(())
    }

    /// Remove a document's vector from the index, and say whether it had one.
    pub fn remove(&mut self, ledger_alias: &str, iri: &str) -> bool {
        let Some(place) = self.names.place((ledger_alias, iri)) else {
            return false;
        };
        self.inner.swap_remove(place);
        self.names.swap_remove(place);
        self.metadata.vector_count = self.len();
        true
    }

    /// `vector` as the index compares it.
    pub(crate) fn as_compared(&self, vector: &[f32]) -> Result<Vec<f32>> {
        if vector.len() != self.metadata.dimensions {
            return Err(VectorError::DimensionMismatch {
                expected: self.metadata.dimensions,
                actual: vector.len(),
            });
        }
        Ok(self.inner.as_compared(vector))
    }

    /// Make `changes`.
    pub fn apply(&mut self, changes: VectorChanges) {
        for ((ledger, iri), vector) in changes.of {
            self.remove(&ledger, &iri);
            if let Some(vector) = vector {
                self.inner.push(&vector);
                self.names.push((&ledger, &iri));
            }
        }
        self.metadata.vector_count = self.len();
        if let Some(built) = changes.built {
            self.metadata.built = built;
        }
    }

    /// Put a document's vector in the index by its codes, in full as it is in
    /// a file.
    pub(crate) fn add_away(
        &mut self,
        document: (&str, &str),
        row: Row,
        codes: &[u8],
        rounded: Rounded,
    ) {
        self.remove(document.0, document.1);
        self.inner.push_as(Full::Away(row), codes, rounded);
        self.names.push(document);
    }

    /// The vectors in full of the next block with any not read yet, from the
    /// `from`th on.
    pub(crate) fn wanted(&self, from: usize) -> Option<Wanted> {
        self.inner.wanted(from)
    }

    /// Hold those `wanted`; the block to look at next.
    pub(crate) fn read(&mut self, wanted: &Wanted, vectors: Vectors) -> usize {
        self.inner.read(wanted, vectors)
    }

    /// Every document (its ledger and IRI) and its vector, as compared.
    pub(crate) fn documents(&self) -> impl Iterator<Item = ((&str, &str), Full<&[f32]>)> {
        let each = self.inner.iter().enumerate();
        each.map(|(place, vector)| (self.names.at(place), vector))
    }

    /// The memory it needs, about: its vectors', and its documents' names.
    pub fn bytes(&self) -> usize {
        self.inner.bytes() + self.names.bytes()
    }

    /// Search for similar vectors, of an index whose vectors are all here: one
    /// held ([`super::HeldVectors::search`]) reads those it needs.
    ///
    /// Returns results ordered by similarity (best first).
    /// Scores are normalized so that higher is always better.
    pub fn search(&self, query: &[f32], limit: usize) -> Result<Vec<VectorSearchResult>> {
        self.search_with(query, limit, &Fetched::new())?
            .map_err(|rows| {
                VectorError::Storage(format!("{} vectors in full are not read yet", rows.len()))
            })
    }

    /// [`Self::search`], or the vectors in full it needs besides `fetched`.
    pub(crate) fn search_with(
        &self,
        query: &[f32],
        limit: usize,
        fetched: &Fetched,
    ) -> Result<std::result::Result<Vec<VectorSearchResult>, Vec<Row>>> {
        if query.len() != self.metadata.dimensions {
            return Err(VectorError::DimensionMismatch {
                expected: self.metadata.dimensions,
                actual: query.len(),
            });
        }

        let by_name = |a, b| self.names.at(a).cmp(&self.names.at(b));
        let matches = match self.inner.search(query, limit, fetched, by_name) {
            Ok(matches) => matches,
            Err(needed) => return Ok(Err(needed)),
        };
        let found = matches.into_iter().map(|(place, distance)| {
            let (ledger_alias, iri) = self.names.at(place);
            VectorSearchResult {
                iri: Arc::from(iri),
                ledger_alias: Arc::from(ledger_alias),
                score: self.normalize_score(distance),
            }
        });
        Ok(Ok(found.collect()))
    }

    /// Normalize distance to similarity score (higher is better).
    fn normalize_score(&self, distance: f32) -> f64 {
        let d = distance as f64;
        match self.metadata.metric {
            // Cosine: a search returns cosine distance in [0, 2]
            // Convert to similarity in [-1, 1] (or [0, 1] for normalized vectors)
            DistanceMetric::Cosine => 1.0 - d,
            // Dot product: a search returns negative inner product
            // Negate to get actual inner product (higher = more similar)
            DistanceMetric::Dot => -d,
            // Euclidean: distance in [0, inf)
            // Convert to similarity in (0, 1]
            DistanceMetric::Euclidean => 1.0 / (1.0 + d),
        }
    }

    /// Check if a document exists in the index.
    pub fn contains(&self, ledger_alias: &str, iri: &str) -> bool {
        self.names.place((ledger_alias, iri)).is_some()
    }

    /// Number of vectors in the index.
    pub fn len(&self) -> usize {
        self.names.len()
    }

    /// Check if the index is empty.
    pub fn is_empty(&self) -> bool {
        self.names.len() == 0
    }

    /// Get the index dimensions.
    pub fn dimensions(&self) -> usize {
        self.metadata.dimensions
    }

    /// Get the distance metric.
    pub fn metric(&self) -> DistanceMetric {
        self.metadata.metric
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vector_index_new() {
        let index = VectorIndex::new(384, DistanceMetric::Cosine).unwrap();
        assert_eq!(index.dimensions(), 384);
        assert_eq!(index.metric(), DistanceMetric::Cosine);
        assert!(index.is_empty());
    }

    #[test]
    fn test_vector_index_add_search() {
        let mut index = VectorIndex::new(3, DistanceMetric::Cosine).unwrap();

        // Add some vectors
        index
            .add("ledger:main", "http://example.org/doc1", &[1.0, 0.0, 0.0])
            .unwrap();
        index
            .add("ledger:main", "http://example.org/doc2", &[0.0, 1.0, 0.0])
            .unwrap();
        index
            .add(
                "ledger:main",
                "http://example.org/doc3",
                &[0.707, 0.707, 0.0],
            )
            .unwrap();

        assert_eq!(index.len(), 3);
        assert!(index.contains("ledger:main", "http://example.org/doc1"));
        assert!(!index.contains("ledger:main", "http://example.org/unknown"));

        // Search for vector similar to [1, 0, 0]
        let results = index.search(&[1.0, 0.0, 0.0], 3).unwrap();
        assert_eq!(results.len(), 3);

        // First result should be doc1 (exact match)
        assert_eq!(results[0].iri.as_ref(), "http://example.org/doc1");
        // Score should be high (close to 1.0 for cosine similarity)
        assert!(results[0].score > 0.9);
    }

    #[test]
    fn test_vector_index_dimension_mismatch() {
        let mut index = VectorIndex::new(3, DistanceMetric::Cosine).unwrap();

        let result = index.add("ledger:main", "http://example.org/doc1", &[1.0, 0.0]);
        assert!(matches!(
            result,
            Err(VectorError::DimensionMismatch {
                expected: 3,
                actual: 2
            })
        ));

        // Add a valid vector first
        index
            .add("ledger:main", "http://example.org/doc1", &[1.0, 0.0, 0.0])
            .unwrap();

        // Search with wrong dimensions
        let result = index.search(&[1.0, 0.0], 1);
        assert!(matches!(
            result,
            Err(VectorError::DimensionMismatch {
                expected: 3,
                actual: 2
            })
        ));
    }

    #[test]
    fn test_vector_index_remove() {
        let mut index = VectorIndex::new(3, DistanceMetric::Cosine).unwrap();

        index
            .add("ledger:main", "http://example.org/doc1", &[1.0, 0.0, 0.0])
            .unwrap();
        index
            .add("ledger:main", "http://example.org/doc2", &[0.0, 1.0, 0.0])
            .unwrap();

        assert_eq!(index.len(), 2);

        let removed = index.remove("ledger:main", "http://example.org/doc1");
        assert!(removed);
        assert_eq!(index.len(), 1);
        assert!(!index.contains("ledger:main", "http://example.org/doc1"));

        // Remove non-existent
        let removed = index.remove("ledger:main", "http://example.org/doc1");
        assert!(!removed);
    }

    #[test]
    fn test_vector_property_deps() {
        let deps = VectorPropertyDeps::new("http://example.org/embedding");
        assert_eq!(
            deps.embedding_property.as_ref(),
            "http://example.org/embedding"
        );

        let query = serde_json::json!({
            "@context": {"ex": "http://example.org/"},
            "where": [{"@id": "?x", "@type": "ex:Article"}],
            "select": {"?x": ["@id", "ex:title"]}
        });

        let deps = VectorPropertyDeps::from_query("http://example.org/embedding", &query);
        let props: Vec<_> = deps.all_properties().collect();

        // Should include embedding property, rdf:type (from @type), and ex:title
        assert!(props
            .iter()
            .any(|p| p.as_ref() == "http://example.org/embedding"));
        assert!(props.iter().any(|p| p.as_ref().contains("type")));
        assert!(props
            .iter()
            .any(|p| p.as_ref() == "http://example.org/title"));
    }

    #[test]
    fn test_score_normalization_cosine() {
        let index = VectorIndex::new(3, DistanceMetric::Cosine).unwrap();

        // Cosine distance 0 -> similarity 1
        assert!((index.normalize_score(0.0) - 1.0).abs() < 0.001);
        // Cosine distance 1 -> similarity 0
        assert!((index.normalize_score(1.0) - 0.0).abs() < 0.001);
        // Cosine distance 2 -> similarity -1
        assert!((index.normalize_score(2.0) - (-1.0)).abs() < 0.001);
    }

    #[test]
    fn test_score_normalization_euclidean() {
        let index = VectorIndex::new(3, DistanceMetric::Euclidean).unwrap();

        // Distance 0 -> similarity 1
        assert!((index.normalize_score(0.0) - 1.0).abs() < 0.001);
        // Distance 1 -> similarity 0.5
        assert!((index.normalize_score(1.0) - 0.5).abs() < 0.001);
        // Larger distance -> smaller similarity
        assert!(index.normalize_score(10.0) < index.normalize_score(1.0));
    }

    #[test]
    fn test_score_normalization_dot_product_ordering() {
        // This test verifies that dot product normalization produces
        // the correct ordering: higher actual similarity = higher score.
        //
        // A dot product's search returns a distance where smaller = more similar.
        // Our normalization converts this to a score where higher = more similar.
        let mut index = VectorIndex::new(3, DistanceMetric::Dot).unwrap();

        // Add vectors with known dot products relative to query [1, 0, 0]:
        // doc1: [1, 0, 0]     -> dot = 1.0 (most similar)
        // doc2: [0.5, 0.5, 0] -> dot = 0.5
        // doc3: [0, 1, 0]     -> dot = 0.0
        // doc4: [-1, 0, 0]    -> dot = -1.0 (least similar)
        index
            .add("ledger:main", "http://example.org/doc1", &[1.0, 0.0, 0.0])
            .unwrap();
        index
            .add("ledger:main", "http://example.org/doc2", &[0.5, 0.5, 0.0])
            .unwrap();
        index
            .add("ledger:main", "http://example.org/doc3", &[0.0, 1.0, 0.0])
            .unwrap();
        index
            .add("ledger:main", "http://example.org/doc4", &[-1.0, 0.0, 0.0])
            .unwrap();

        let results = index.search(&[1.0, 0.0, 0.0], 4).unwrap();

        // Verify ordering: doc1 (highest dot) should be first
        assert_eq!(
            results[0].iri.as_ref(),
            "http://example.org/doc1",
            "Expected doc1 (dot=1.0) first, got {}",
            results[0].iri
        );
        assert_eq!(
            results[1].iri.as_ref(),
            "http://example.org/doc2",
            "Expected doc2 (dot=0.5) second, got {}",
            results[1].iri
        );
        assert_eq!(
            results[2].iri.as_ref(),
            "http://example.org/doc3",
            "Expected doc3 (dot=0.0) third, got {}",
            results[2].iri
        );
        assert_eq!(
            results[3].iri.as_ref(),
            "http://example.org/doc4",
            "Expected doc4 (dot=-1.0) last, got {}",
            results[3].iri
        );

        // Verify scores are in descending order (CRITICAL: higher score = more similar)
        assert!(
            results[0].score >= results[1].score,
            "Score 0 ({}) should be >= score 1 ({})",
            results[0].score,
            results[1].score
        );
        assert!(
            results[1].score >= results[2].score,
            "Score 1 ({}) should be >= score 2 ({})",
            results[1].score,
            results[2].score
        );
        assert!(
            results[2].score >= results[3].score,
            "Score 2 ({}) should be >= score 3 ({})",
            results[2].score,
            results[3].score
        );

        // Verify the relative ordering of scores matches dot product ordering
        // Even if absolute values differ, doc1 should have highest score

        // Print scores for debugging (visible when test fails or run with --nocapture)
        println!(
            "Dot product scores: doc1={}, doc2={}, doc3={}, doc4={}",
            results[0].score, results[1].score, results[2].score, results[3].score
        );
    }

    /// Vectors apart from the rest are found among thousands of near copies,
    /// which leave them all but unlinked in the graph.
    #[test]
    fn what_lies_apart_is_found_among_near_copies() {
        use rand::{rngs::StdRng, Rng, SeedableRng};
        const DIMENSIONS: usize = 256;
        let mut rng = StdRng::seed_from_u64(7);
        let mut around = |center: &[f32], by: f32| -> Vec<f32> {
            center
                .iter()
                .map(|x| x + by * rng.gen_range(-1.0f32..1.0))
                .collect()
        };
        let origin = vec![0.0; DIMENSIONS];
        let apart: Vec<Vec<f32>> = (0..50).map(|_| around(&origin, 1.0)).collect();
        let copied: Vec<Vec<f32>> = (0..10).map(|_| around(&origin, 1.0)).collect();

        let mut index = VectorIndex::new(DIMENSIONS, DistanceMetric::Cosine).unwrap();
        for (i, v) in apart.iter().enumerate() {
            index.add("l:main", &format!("apart-{i}"), v).unwrap();
        }
        for i in 0..3_000 {
            let copy = around(&copied[i % copied.len()], 0.1);
            index.add("l:main", &format!("copy-{i}"), &copy).unwrap();
        }

        for (i, v) in apart.iter().enumerate() {
            let near = index.search(&around(v, 1.0), 10).unwrap();
            assert_eq!(&*near[0].iri, format!("apart-{i}"), "the nearest is first");
        }
    }
}
