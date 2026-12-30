//! Vector search backend implementation.
//!
//! This module provides the vector backend that handles:
//! - Vector indexes held in memory, each kept up with its head
//! - Similarity search execution
//! - Sync semantics (head-only; no time-travel)

use super::SearchBackend;
use crate::error::{Result, ServiceError};
use crate::sync::{wait_for_head, SyncConfig};
use async_trait::async_trait;
use fluree_db_query::vector::embedded::HeldVectors;
use fluree_search_protocol::{QueryVariant, SearchHit};
use std::sync::Arc;
use std::time::Duration;

/// Configuration for the vector backend.
#[derive(Debug, Clone)]
pub struct VectorBackendConfig {
    /// Default timeout for requests.
    pub default_timeout_ms: u64,
    /// Sync polling configuration.
    pub sync_config: SyncConfig,
}

impl Default for VectorBackendConfig {
    fn default() -> Self {
        Self {
            default_timeout_ms: 30_000,
            sync_config: SyncConfig::default(),
        }
    }
}

/// Where a backend's vector indexes come from.
///
/// Vector indexes are **head-only**: they do not support time-travel queries.
#[async_trait]
pub trait VectorIndexLoader: std::fmt::Debug + Send + Sync {
    /// The index of a graph source as of its newest head, held in memory
    /// ([`fluree_db_query::vector::embedded::HeldVectorIndexes`]).
    async fn index(&self, graph_source_id: &str) -> Result<Arc<HeldVectors>>;

    /// The transaction the newest head is as of; `None` if no index has been
    /// built yet.
    async fn get_index_head(&self, graph_source_id: &str) -> Result<Option<i64>>;
}

/// Vector search backend.
///
/// Vector indexes are head-only and do not support time-travel queries (`as_of_t`).
#[derive(Debug)]
pub struct VectorBackend<L: VectorIndexLoader> {
    loader: L,
    config: VectorBackendConfig,
}

impl<L: VectorIndexLoader> VectorBackend<L> {
    /// Create a new vector backend.
    pub fn new(loader: L, config: VectorBackendConfig) -> Self {
        Self { loader, config }
    }

    /// Create a new vector backend with default configuration.
    pub fn with_defaults(loader: L) -> Self {
        Self::new(loader, VectorBackendConfig::default())
    }

    /// The transaction the newest head is as of. If `sync` is true, waits for
    /// one to appear first.
    async fn resolve_index_t(
        &self,
        graph_source_id: &str,
        sync: bool,
        timeout: Duration,
    ) -> Result<i64> {
        if sync {
            wait_for_head(
                || async { self.loader.get_index_head(graph_source_id).await },
                None,
                timeout,
                &self.config.sync_config,
            )
            .await?;
        }

        self.loader
            .get_index_head(graph_source_id)
            .await?
            .ok_or_else(|| ServiceError::IndexNotBuilt {
                address: graph_source_id.to_string(),
            })
    }
}

#[async_trait]
impl<L: VectorIndexLoader> SearchBackend for VectorBackend<L> {
    async fn search(
        &self,
        graph_source_id: &str,
        query: &QueryVariant,
        limit: usize,
        as_of_t: Option<i64>,
        sync: bool,
        timeout_ms: Option<u64>,
    ) -> Result<(i64, Vec<SearchHit>)> {
        // Vector indexes are head-only: reject as_of_t
        if as_of_t.is_some() {
            return Err(ServiceError::InvalidRequest {
                message: format!(
                    "Vector index '{graph_source_id}' does not support time-travel queries (as_of_t). \
                     Only the latest snapshot is available."
                ),
            });
        }

        // Extract query vector and optional metric
        let (query_vector, requested_metric) = match query {
            QueryVariant::Vector { vector, metric } => (vector, metric.as_deref()),
            _ => {
                return Err(ServiceError::InvalidRequest {
                    message: format!(
                        "Vector backend only supports Vector queries, got {:?}",
                        std::mem::discriminant(query)
                    ),
                })
            }
        };

        let timeout = Duration::from_millis(timeout_ms.unwrap_or(self.config.default_timeout_ms));

        // Resolve which index snapshot to use (always head)
        let index_t = self.resolve_index_t(graph_source_id, sync, timeout).await?;

        let held = self.loader.index(graph_source_id).await?;
        // Validate metric if the client specified one
        if let Some(metric_str) = requested_metric {
            use fluree_db_query::vector::DistanceMetric;
            let requested =
                DistanceMetric::parse(metric_str).ok_or_else(|| ServiceError::InvalidRequest {
                    message: format!("Unknown distance metric: '{metric_str}'"),
                })?;
            let index_metric = held.read().await.metric();
            if requested != index_metric {
                return Err(ServiceError::InvalidRequest {
                    message: format!(
                        "Metric mismatch for '{graph_source_id}': request asks for {requested} but index uses {index_metric}"
                    ),
                });
            }
        }

        // Execute vector search
        let results =
            held.search(query_vector, limit)
                .await
                .map_err(|e| ServiceError::Internal {
                    message: format!("Vector search error: {e}"),
                })?;

        // Convert to SearchHit
        let hits: Vec<SearchHit> = results
            .into_iter()
            .map(|r| SearchHit::new(r.iri.to_string(), r.ledger_alias.to_string(), r.score))
            .collect();

        Ok((index_t, hits))
    }

    fn supports(&self, query: &QueryVariant) -> bool {
        // Only advertise support for Vector queries.
        // VectorSimilarTo requires server-side entity resolution (not yet implemented).
        matches!(query, QueryVariant::Vector { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fluree_db_query::vector::embedded::{HeldVectorIndexes, VectorIndex};
    use fluree_db_query::vector::DistanceMetric;
    use std::collections::HashMap;
    use std::sync::RwLock as StdRwLock;

    /// Gives the index each source was given.
    #[derive(Debug)]
    struct MockLoader {
        indexes: HeldVectorIndexes,
        heads: StdRwLock<HashMap<String, i64>>,
    }

    impl Default for MockLoader {
        fn default() -> Self {
            Self {
                indexes: HeldVectorIndexes::with_max_mb(16),
                heads: StdRwLock::default(),
            }
        }
    }

    impl MockLoader {
        async fn add_index(&self, graph_source_id: &str, index_t: i64, index: VectorIndex) {
            self.indexes.hold(graph_source_id, index).await;
            self.heads
                .write()
                .unwrap()
                .insert(graph_source_id.to_string(), index_t);
        }
    }

    #[async_trait]
    impl VectorIndexLoader for MockLoader {
        async fn index(&self, graph_source_id: &str) -> Result<Arc<HeldVectors>> {
            Ok(self.indexes.held(graph_source_id))
        }

        async fn get_index_head(&self, graph_source_id: &str) -> Result<Option<i64>> {
            Ok(self.heads.read().unwrap().get(graph_source_id).copied())
        }
    }

    fn build_test_index() -> VectorIndex {
        let mut index = VectorIndex::new(3, DistanceMetric::Cosine).unwrap();
        index
            .add("ledger:main", "http://example.org/doc1", &[0.9, 0.1, 0.05])
            .unwrap();
        index
            .add("ledger:main", "http://example.org/doc2", &[0.1, 0.9, 0.05])
            .unwrap();
        index
    }

    #[tokio::test]
    async fn test_vector_backend_basic_search() {
        let loader = MockLoader::default();
        loader
            .add_index("embeddings:main", 100, build_test_index())
            .await;

        let backend = VectorBackend::with_defaults(loader);

        let (index_t, hits) = backend
            .search(
                "embeddings:main",
                &QueryVariant::Vector {
                    vector: vec![0.85, 0.1, 0.05],
                    metric: Some("cosine".to_string()),
                },
                10,
                None,
                false,
                None,
            )
            .await
            .unwrap();

        assert_eq!(index_t, 100);
        assert!(!hits.is_empty());
        // First result should be doc1 (most similar to query)
        assert_eq!(hits[0].iri, "http://example.org/doc1");
    }

    #[tokio::test]
    async fn test_vector_backend_rejects_as_of_t() {
        let loader = MockLoader::default();
        loader
            .add_index("search:main", 100, build_test_index())
            .await;

        let backend = VectorBackend::with_defaults(loader);

        // Vector indexes are head-only: as_of_t must be rejected
        let result = backend
            .search(
                "search:main",
                &QueryVariant::Vector {
                    vector: vec![0.9, 0.1, 0.05],
                    metric: None,
                },
                10,
                Some(50),
                false,
                None,
            )
            .await;

        assert!(matches!(result, Err(ServiceError::InvalidRequest { .. })));
        let err = result.unwrap_err();
        assert!(
            err.to_string().contains("does not support time-travel"),
            "Error message should mention time-travel, got: {err}"
        );
    }

    #[tokio::test]
    async fn test_vector_backend_index_not_built() {
        let loader = MockLoader::default();
        // No indexes registered

        let backend = VectorBackend::with_defaults(loader);

        // Query without any index should return IndexNotBuilt
        let result = backend
            .search(
                "search:main",
                &QueryVariant::Vector {
                    vector: vec![0.5, 0.5, 0.0],
                    metric: None,
                },
                10,
                None,
                false,
                None,
            )
            .await;

        assert!(matches!(result, Err(ServiceError::IndexNotBuilt { .. })));
    }

    #[tokio::test]
    async fn test_vector_backend_supports() {
        let loader = MockLoader::default();
        let backend = VectorBackend::with_defaults(loader);

        assert!(backend.supports(&QueryVariant::Vector {
            vector: vec![1.0],
            metric: None
        }));
        // VectorSimilarTo is NOT supported (requires server-side entity resolution)
        assert!(!backend.supports(&QueryVariant::VectorSimilarTo {
            to_iri: "ex:item".to_string(),
            metric: None
        }));
        assert!(!backend.supports(&QueryVariant::Bm25 {
            text: "test".to_string()
        }));
    }

    #[tokio::test]
    async fn test_vector_backend_rejects_bm25_query() {
        let loader = MockLoader::default();
        loader
            .add_index("search:main", 100, build_test_index())
            .await;

        let backend = VectorBackend::with_defaults(loader);

        let result = backend
            .search(
                "search:main",
                &QueryVariant::Bm25 {
                    text: "test".to_string(),
                },
                10,
                None,
                false,
                None,
            )
            .await;

        assert!(matches!(result, Err(ServiceError::InvalidRequest { .. })));
    }
}
