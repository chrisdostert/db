//! Embedded Vector Search
//!
//! Exact nearest neighbors, in process. It follows the same patterns as the BM25 module.
//!
//! # Module Structure
//!
//! - `exact` - the vectors, and the search that compares a query with every one
//! - `index` - VectorIndex struct, those and the documents they are of
//! - `names` - what the documents are called, by their places
//! - `builder` - VectorIndexBuilder and IncrementalVectorUpdater
//! - `held` - the indexes in memory, each read once and kept up with its head
//! - `stored` - the files that hold an index: what changed is written, never what did not
//! - `error` - VectorError type
//!
//! Build an index with `VectorIndexBuilder`, search with `index.search`, and persist with `index.save`.

pub mod builder;
pub mod error;
mod exact;
mod filed;
pub mod held;
pub mod index;
mod names;
pub mod stored;

// Re-export commonly used types
pub use builder::{IncrementalVectorUpdateResult, IncrementalVectorUpdater, VectorIndexBuilder};
pub use error::{Result, VectorError};
pub use held::{HeldVectorIndexes, HeldVectors};
pub use index::{
    Built, VectorChanges, VectorIndex, VectorIndexMetadata, VectorPropertyDeps, VectorSearchResult,
};
pub use stored::{every_file_of, segments_of, Newer, Stored};
