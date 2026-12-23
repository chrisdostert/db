//! Embedded Vector Search
//!
//! Exact nearest neighbors, in process. It follows the same patterns as the BM25 module.
//!
//! # Module Structure
//!
//! - `exact` - the vectors, and the search that compares a query with every one
//! - `index` - VectorIndex struct, those with IRI mapping
//! - `builder` - VectorIndexBuilder and IncrementalVectorUpdater
//! - `serialize` - FVEC snapshot format for persistence
//! - `error` - VectorError type
//!
//! Build an index with `VectorIndexBuilder`, search with `index.search`, and persist with `serialize`.

pub mod builder;
pub mod error;
mod exact;
pub mod index;
pub mod serialize;

// Re-export commonly used types
pub use builder::{IncrementalVectorUpdateResult, IncrementalVectorUpdater, VectorIndexBuilder};
pub use error::{Result, VectorError};
pub use index::{
    PointIdAssigner, VectorIndex, VectorIndexMetadata, VectorPropertyDeps, VectorSearchResult,
};
pub use serialize::{deserialize, serialize};
