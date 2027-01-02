//! Embedded vector similarity search index operations.
//!
//! This module provides APIs for creating, loading, syncing, and dropping
//! embedded vector similarity search indexes.

#[cfg(feature = "vector")]
use super::helpers::source_view;
use crate::graph_source::config::VectorCreateConfig;
#[cfg(feature = "vector")]
use crate::graph_source::helpers::{
    expand_ids_in_results, expand_prefixed_iri, expand_properties_in_results, extract_prefix_map,
    latest_drop_read,
};
#[cfg(feature = "vector")]
use crate::graph_source::result::{
    VectorCreateResult, VectorDropResult, VectorStalenessCheck, VectorSyncResult,
};
#[cfg(feature = "vector")]
use crate::graph_source::scope::{scoped_to_subjects, subjects_query};
#[cfg(feature = "vector")]
use crate::graph_source::source_instance::{
    check_source_instance, instance_of, is_suspended, SOURCE_INSTANCE,
};
#[cfg(feature = "vector")]
use crate::view::GraphDb;
#[cfg(feature = "vector")]
use crate::Result;
#[cfg(feature = "vector")]
use fluree_db_core::{ledger_id::split_ledger_id, ContentId};
#[cfg(feature = "vector")]
use fluree_db_ledger::LedgerState;
#[cfg(feature = "vector")]
use fluree_db_nameservice::GraphSourceType;
#[cfg(feature = "vector")]
use fluree_db_query::vector::embedded::{
    Built, HeldVectors, IncrementalVectorUpdateResult, IncrementalVectorUpdater, Stored,
    VectorChanges, VectorError, VectorIndex, VectorIndexBuilder, VectorPropertyDeps,
};
#[cfg(feature = "vector")]
use serde_json::Value as JsonValue;
#[cfg(feature = "vector")]
use std::collections::HashSet;
#[cfg(feature = "vector")]
use std::sync::Arc;
#[cfg(feature = "vector")]
use tracing::{info, warn};

// =============================================================================
// Vector Index Creation
// =============================================================================

/// Slices of documents ([`scoped_to_subjects`]) a build reads between one
/// publish and the next: what it loses at most when it is stopped.
#[cfg(feature = "vector")]
const BUILD_STEP: usize = if cfg!(test) { 1 } else { 16 };

#[cfg(feature = "vector")]
impl crate::Fluree {
    /// Create a vector similarity search index.
    ///
    /// This operation:
    /// 1. Loads the source ledger
    /// 2. Executes the indexing query to get documents
    /// 3. Extracts embedding vectors from each document
    /// 4. Builds the vector index (exact)
    /// 5. Persists the index snapshot to storage
    /// 6. Publishes the graph source record to the nameservice
    ///
    /// # Arguments
    ///
    /// * `config` - Configuration specifying the index name, source ledger, query, and embedding property
    ///
    /// # Returns
    ///
    /// Result containing the created index metadata
    ///
    /// # Example
    ///
    /// ```ignore
    /// use fluree_db_api::VectorCreateConfig;
    /// use fluree_db_query::vector::DistanceMetric;
    ///
    /// let config = VectorCreateConfig::new(
    ///     "embeddings",
    ///     "docs:main",
    ///     json!({
    ///         "where": [{"@id": "?x", "@type": "Article"}],
    ///         "select": {"?x": ["@id", "embedding"]}
    ///     }),
    ///     "embedding",
    ///     768,
    /// ).with_metric(DistanceMetric::Cosine);
    ///
    /// let result = fluree.create_vector_index(config).await?;
    /// ```
    pub async fn create_vector_index(
        &self,
        config: VectorCreateConfig,
    ) -> Result<VectorCreateResult> {
        let graph_source_id = config.graph_source_id();
        info!(
            graph_source_id = %graph_source_id,
            ledger = %config.ledger,
            dimensions = config.dimensions,
            "Creating vector similarity search index"
        );

        // Check if graph source already exists (prevent duplicates)
        if let Some(existing) = self
            .nameservice()
            .lookup_graph_source(&graph_source_id)
            .await?
        {
            if !existing.retracted {
                return Err(crate::ApiError::Config(format!(
                    "Graph source '{graph_source_id}' already exists"
                )));
            }
        }

        // 1. Load source ledger
        let ledger = self.ledger_held(&config.ledger).await?;
        let source_t = ledger.t();

        info!(
            ledger = %config.ledger,
            t = source_t,
            "Loaded source ledger"
        );

        // 2. The index of what the indexing query answers: empty, for the sync
        // below to build in steps, each kept, where its documents can be read
        // apart; whole otherwise.
        let metric = config
            .metric
            .unwrap_or(fluree_db_query::vector::DistanceMetric::Cosine);
        let new = VectorIndexOf {
            ledger: &ledger,
            ledger_alias: &config.ledger,
            query: &config.query,
            embedding_property: &config.embedding_property,
            dimensions: config.dimensions,
            metric,
        };
        let in_steps = subjects_query(&config.query).is_some();
        let built = if in_steps {
            new.empty()?
        } else {
            self.built_vector_index(&new).await?
        };
        let mut skipped_count = built.skipped_count();
        let mut index = built.build();
        if in_steps {
            index.metadata.built = Built::To("".into());
        }

        // 3. Persist the index
        let store = self.graph_source_store(&graph_source_id)?;
        let none = VectorChanges::default();
        let stored = index
            .save(&none, index.watermark.clone(), None, &*store)
            .await?;
        let mut index_id = stored.head().clone();

        // 4. Publish graph source record to nameservice
        let config_json = serde_json::to_string(&serde_json::json!({
            SOURCE_INSTANCE: instance_of(ledger.storage_namespace().root()).to_string(),
            "embedding_property": config.embedding_property,
            "dimensions": config.dimensions,
            "metric": format!("{:?}", metric),
            "query": config.query
        }))?;

        // A source dropped under this name left its index head, which this
        // index may sit below: over a ledger that replaced the one it
        // indexed, its `t` starts again.
        self.publisher()?
            .reset_graph_source_index(&config.name, config.effective_branch())
            .await?;
        self.publisher()?
            .publish_graph_source(
                &config.name,
                config.effective_branch(),
                GraphSourceType::Vector,
                &config_json,
                std::slice::from_ref(&config.ledger),
            )
            .await?;

        // Publish index CID and watermark
        self.publisher()?
            .publish_graph_source_index(
                &config.name,
                config.effective_branch(),
                &index_id,
                source_t,
                &[source_view(&ledger)],
            )
            .await?;
        index.saved(stored, none);
        self.vector_indexes.hold(&graph_source_id, index).await;

        // 5. Build it
        let mut index_t = source_t;
        if in_steps {
            let synced = self.sync_vector_index(&graph_source_id).await?;
            (index_t, skipped_count) = (synced.new_watermark, synced.skipped);
            index_id = self.vector_head(&graph_source_id).await?;
        }
        let held = self.held_vectors(&graph_source_id, &index_id).await?;
        let vector_count = held.read().await.len();

        info!(
            graph_source_id = %graph_source_id,
            vector_count = vector_count,
            index_t = index_t,
            "Created vector similarity search index"
        );

        Ok(VectorCreateResult {
            graph_source_id,
            vector_count,
            skipped_count,
            dimensions: config.dimensions,
            index_t,
            index_id: Some(index_id),
        })
    }

    /// The index `new` describes, whole: a slice of its documents read, taken
    /// up and let go at a time where the query narrows to them
    /// ([`scoped_to_subjects`]): a corpus of any size, held at once as
    /// results, is many times its index.
    async fn built_vector_index(&self, new: &VectorIndexOf<'_>) -> Result<VectorIndexBuilder> {
        let prefix_map = prefixes_of(new.query);
        let mut builder = new.empty()?;
        let db = GraphDb::from_ledger_state(new.ledger);
        let subjects = self.subjects_to_index(&db, new.query).await?;
        for (query, _) in scoped_to_subjects(new.query, &subjects, new.ledger_alias) {
            let results = self.indexing_answers(&db, &query).await?;
            let results = expand_ids_in_results(results, &prefix_map);
            let results = expand_properties_in_results(results, &prefix_map);
            builder.add_results(&results)?;
        }
        Ok(builder)
    }

    /// The documents an indexing `query` answers with, by their full IRIs;
    /// none when it does not narrow to them.
    async fn subjects_to_index(
        &self,
        db: &GraphDb,
        query: &JsonValue,
    ) -> Result<HashSet<Arc<str>>> {
        let mut subjects = HashSet::new();
        let Some(only) = subjects_query(query) else {
            return Ok(subjects);
        };
        let prefix_map = prefixes_of(query);
        self.each_indexing_answer(db, &only, |found| {
            subjects.extend(found.iter().filter_map(JsonValue::as_str).map(|iri| {
                expand_prefixed_iri(iri, &prefix_map).map_or_else(|| iri.into(), Arc::from)
            }));
        })
        .await?;
        Ok(subjects)
    }
}

/// The prefixes an indexing query's `@context` declares: an index has full IRIs.
#[cfg(feature = "vector")]
fn prefixes_of(query: &JsonValue) -> std::collections::HashMap<String, String> {
    let context = query
        .get("@context")
        .cloned()
        .unwrap_or(serde_json::json!({}));
    extract_prefix_map(&context)
}

/// What an index is of.
#[cfg(feature = "vector")]
struct VectorIndexOf<'a> {
    ledger: &'a LedgerState,
    ledger_alias: &'a str,
    query: &'a JsonValue,
    embedding_property: &'a str,
    dimensions: usize,
    metric: fluree_db_query::vector::DistanceMetric,
}

#[cfg(feature = "vector")]
impl VectorIndexOf<'_> {
    /// The index with nothing in it yet.
    fn empty(&self) -> Result<VectorIndexBuilder> {
        let property = expand_prefixed_iri(self.embedding_property, &prefixes_of(self.query))
            .unwrap_or_else(|| self.embedding_property.to_string());
        Ok(
            VectorIndexBuilder::new(self.ledger_alias, self.dimensions, self.metric)?
                .with_property_deps(VectorPropertyDeps::from_query(&property, self.query))
                .with_embedding_property(property)
                .with_watermark(self.ledger.t()),
        )
    }
}

// =============================================================================
// Vector Index Loading (for queries)
// =============================================================================

#[cfg(feature = "vector")]
impl crate::Fluree {
    /// Load a vector index from storage (its head), apart from the one held
    /// for searches.
    ///
    /// Vector indexes are head-only and do not support time-travel queries.
    pub async fn load_vector_index(&self, graph_source_id: &str) -> Result<Arc<VectorIndex>> {
        let graph_source_id = &crate::LedgerId::parse(graph_source_id)?;

        // Look up graph source record
        let record = self
            .nameservice()
            .lookup_graph_source(graph_source_id)
            .await?
            .ok_or_else(|| {
                crate::ApiError::NotFound(format!("Graph source not found: {graph_source_id}"))
            })?;
        self.check_index_query(&record).await?;

        // Get index CID
        let index_cid = record.index_id.ok_or_else(|| {
            crate::ApiError::NotFound(format!("No index for graph source: {graph_source_id}"))
        })?;

        // Load from content store
        let store = self.graph_source_store(graph_source_id)?;
        Ok(Arc::new(VectorIndex::load(&*store, &index_cid).await?))
    }

    /// Have `graph_source_id`'s index in memory before a search needs it.
    /// False when it has none.
    pub async fn hold_vector_index(&self, graph_source_id: &str) -> Result<bool> {
        let head = match self.vector_head(graph_source_id).await {
            Ok(head) => head,
            Err(crate::ApiError::NotFound(_)) => return Ok(false),
            Err(e) => return Err(e),
        };
        self.held_vectors(graph_source_id, &head).await?;
        Ok(true)
    }

    /// `graph_source_id`'s index in memory, as of `head` or a later one.
    pub(crate) async fn held_vectors(
        &self,
        graph_source_id: &str,
        head: &ContentId,
    ) -> Result<Arc<HeldVectors>> {
        let store = self.graph_source_store(graph_source_id)?;
        let newest = self.vector_head(graph_source_id);
        self.vector_indexes
            .at(graph_source_id, head, newest, &store)
            .await
    }

    /// The head `graph_source_id` has now.
    async fn vector_head(&self, graph_source_id: &str) -> Result<ContentId> {
        self.nameservice()
            .lookup_graph_source(graph_source_id)
            .await?
            .filter(|record| !record.retracted)
            .and_then(|record| record.index_id)
            .ok_or_else(|| {
                crate::ApiError::NotFound(format!("No index for graph source: {graph_source_id}"))
            })
    }

    /// Check if a vector index is stale relative to its source ledger.
    ///
    /// This is a lightweight check that only looks up nameservice records.
    pub async fn check_vector_staleness(
        &self,
        graph_source_id: &str,
    ) -> Result<VectorStalenessCheck> {
        let graph_source_id = &crate::LedgerId::parse(graph_source_id)?;
        // Look up graph source record
        let record = self
            .nameservice()
            .lookup_graph_source(graph_source_id)
            .await?
            .ok_or_else(|| {
                crate::ApiError::NotFound(format!("Graph source not found: {graph_source_id}"))
            })?;

        // Get source ledger from dependencies
        let source_ledger = record
            .dependencies
            .first()
            .ok_or_else(|| {
                crate::ApiError::Config("Graph source has no source ledger".to_string())
            })?
            .clone();

        // Check minimum head across all dependencies
        let mut ledger_t: Option<i64> = None;
        let mut suspended = false;
        for dep in &record.dependencies {
            let ledger_record = self.nameservice().lookup(dep).await?.ok_or_else(|| {
                crate::ApiError::NotFound(format!("Source ledger not found: {dep}"))
            })?;
            if *dep == source_ledger {
                suspended = is_suspended(&record, dep, &ledger_record.storage_root())?;
            }
            ledger_t = Some(match ledger_t {
                Some(cur) => cur.min(ledger_record.commit_t),
                None => ledger_record.commit_t,
            });
        }
        let ledger_t = ledger_t.unwrap_or(0);

        // Another ledger's head says nothing about how far behind this index is.
        let index_t = record.index_t;
        let is_stale = !suspended && index_t < ledger_t;
        let lag = if suspended { 0 } else { ledger_t - index_t };

        Ok(VectorStalenessCheck {
            graph_source_id: graph_source_id.to_string(),
            source_ledger,
            index_t,
            ledger_t,
            is_stale,
            lag,
            suspended,
        })
    }
}

/// What a vector index's new head takes the place of.
#[cfg(feature = "vector")]
#[derive(Clone, Copy)]
enum Over<'a> {
    /// The head it was made from.
    Loaded(&'a ContentId),
    /// Any before its `t`.
    Earlier,
    /// Any, at its own `t` too.
    Same,
}

#[cfg(feature = "vector")]
fn moved(graph_source_id: &str) -> crate::ApiError {
    fluree_db_nameservice::NameServiceError::conflict(format!(
        "{graph_source_id}'s index moved during the sync"
    ))
    .into()
}

// =============================================================================
// Vector Index Sync (Maintenance)
// =============================================================================

#[cfg(feature = "vector")]
impl crate::Fluree {
    /// Sync a vector index to catch up with ledger updates.
    ///
    /// This operation performs incremental updates when possible,
    /// falling back to full resync if needed.
    pub async fn sync_vector_index(&self, graph_source_id: &str) -> Result<VectorSyncResult> {
        let mut attempts = 0;
        loop {
            match self.sync_vector_index_once(graph_source_id).await {
                Err(crate::ApiError::NameService(
                    fluree_db_nameservice::NameServiceError::Conflict(_),
                )) if attempts < 3 => attempts += 1,
                result => return result,
            }
        }
    }

    /// Publish `stored` as `graph_source_id`'s head: over `loaded`, unless
    /// that is no longer the head (a purge's rebuild moved it, and publishing
    /// would bring back what that left out); or, built anew, even at the same
    /// `t` when it is to `replace` the head. One that conflicts leaves no
    /// file behind.
    async fn publish_vector_head(
        &self,
        graph_source_id: &str,
        over: Over<'_>,
        stored: &Stored,
        ledger: &LedgerState,
        t: i64,
    ) -> Result<()> {
        let published = self
            .publish_vector_head_once(graph_source_id, over, stored, ledger, t)
            .await;
        if let Err(crate::ApiError::NameService(
            fluree_db_nameservice::NameServiceError::Conflict(_),
        )) = &published
        {
            let store = self.graph_source_store(graph_source_id)?;
            for (id, e) in store.release_many(&stored.written).await {
                warn!(%graph_source_id, %id, error = %e, "An unpublished vector file is not released");
            }
        }
        published
    }

    async fn publish_vector_head_once(
        &self,
        graph_source_id: &str,
        over: Over<'_>,
        stored: &Stored,
        ledger: &LedgerState,
        t: i64,
    ) -> Result<()> {
        let (name, branch) = split_ledger_id(graph_source_id).map_err(|e| {
            crate::ApiError::config(format!("Invalid graph source ID '{graph_source_id}': {e}"))
        })?;
        let _heads = self.source_heads_lock().await;
        if let Over::Loaded(loaded) = over {
            // Dropped, it has no head: nothing brings it back.
            match self.vector_head(graph_source_id).await {
                Ok(head) if head == *loaded => {}
                Ok(_) | Err(crate::ApiError::NotFound(_)) => return Err(moved(graph_source_id)),
                Err(e) => return Err(e),
            }
        }
        let written: Vec<&ContentId> = stored.written.iter().collect();
        self.still_stored(graph_source_id, &written).await?;
        let publisher = self.publisher()?;
        let (head, sources) = (stored.head(), [source_view(ledger)]);
        // A build's steps are all as of when it began.
        if matches!(over, Over::Same | Over::Loaded(_)) {
            publisher
                .publish_graph_source_index_allow_equal(&name, &branch, head, t, &sources)
                .await?;
        } else {
            publisher
                .publish_graph_source_index(&name, &branch, head, t, &sources)
                .await?;
        }
        Ok(())
    }

    async fn sync_vector_index_once(&self, graph_source_id: &str) -> Result<VectorSyncResult> {
        use fluree_db_core::trace_first_parent_commits_by_id;
        use fluree_db_query::bm25::CompiledPropertyDeps;
        use futures::StreamExt;
        let graph_source_id = &crate::LedgerId::parse(graph_source_id)?;

        info!(graph_source_id = %graph_source_id, "Starting vector index sync");

        // 1. Look up graph source record to get config and index address
        let record = self
            .nameservice()
            .lookup_graph_source(graph_source_id)
            .await?
            .ok_or_else(|| {
                crate::ApiError::NotFound(format!("Graph source not found: {graph_source_id}"))
            })?;

        // Check if graph source has been dropped
        if record.retracted {
            return Err(crate::ApiError::GraphSourceRetracted(format!(
                "Cannot sync retracted graph source: {graph_source_id}"
            )));
        }

        let index_cid = match &record.index_id {
            Some(cid) => cid.clone(),
            None => {
                // No index yet - need full resync
                return self.resync_vector_index(graph_source_id).await;
            }
        };

        // Parse config to get query
        let config: JsonValue = serde_json::from_str(&record.config)?;
        let query = config
            .get("query")
            .cloned()
            .unwrap_or(serde_json::json!({}));

        // Get source ledger alias from dependencies
        let source_ledger_alias = record
            .dependencies
            .first()
            .ok_or_else(|| {
                crate::ApiError::Config("Graph source has no source ledger".to_string())
            })?
            .clone();

        // 2. Load source ledger to get current state
        let ledger = self.ledger_held(&source_ledger_alias).await?;
        check_source_instance(
            &record,
            &source_ledger_alias,
            ledger.storage_namespace().root(),
        )?;
        let ledger_t = ledger.t();

        // 3. The index as it is
        let held = match self.held_vectors(graph_source_id, &index_cid).await {
            // Another version's files, or torn ones: it is built anew.
            Err(crate::ApiError::Vector(VectorError::InvalidFormat(e))) => {
                warn!(%graph_source_id, error = %e, "A vector index cannot be read: it is built anew");
                return self.resync_vector_index_with(graph_source_id, true).await;
            }
            held => held?,
        };
        let (mut index_cid, old_watermark) = {
            let index = held.read().await;
            (
                index.head().cloned().unwrap_or(index_cid),
                index.watermark.get(&source_ledger_alias).unwrap_or(0),
            )
        };

        // Its build is gone on with first, from where it got to. What changed
        // since it began, in the documents it had read, is what follows.
        let built = self
            .build_on(
                graph_source_id,
                &held,
                &mut index_cid,
                &query,
                &ledger,
                &source_ledger_alias,
                old_watermark,
            )
            .await?;

        // Already up to date?
        if ledger_t <= old_watermark {
            info!(graph_source_id = %graph_source_id, ledger_t = ledger_t, "Index already up to date");
            return Ok(VectorSyncResult {
                graph_source_id: graph_source_id.to_string(),
                upserted: built.upserted,
                removed: built.removed,
                skipped: built.skipped,
                old_watermark,
                new_watermark: old_watermark,
                was_full_resync: false,
            });
        }

        // A drop since the last sync of a graph the query reads takes the full
        // rebuild, as in `sync_bm25_index`: the commit walk cannot find what it
        // took. The index keeps no history to retire.
        if let Some(floor) =
            latest_drop_read(&ledger.snapshot, &query).filter(|floor| *floor > old_watermark)
        {
            info!(
                graph_source_id = %graph_source_id,
                old_watermark = old_watermark,
                drop_t = floor,
                "A graph the indexing query reads was dropped since the last sync; running a full resync"
            );
            return self.resync_vector_index(graph_source_id).await;
        }

        // 4. Get head commit CID for tracing
        let head_commit_id = ledger
            .head_commit_id
            .clone()
            .ok_or_else(|| crate::ApiError::NotFound("No commit head for ledger".to_string()))?;

        // 5. Decide whether this query can be synced incrementally at all —
        //    the same gate, for the same reasons, as step 5 of
        //    `sync_bm25_index`. The embedding property is a dependency whether
        //    or not the query selects it, exactly as `VectorPropertyDeps::from_query`
        //    records it at build time.
        let analysis = crate::graph_source::helpers::indexed_properties(&record);
        if let Some(reason) = &analysis.incomplete {
            warn!(
                graph_source_id = %graph_source_id,
                old_watermark = old_watermark,
                ledger_t = ledger_t,
                reason = %reason,
                "Indexing query cannot be tracked incrementally; running a full resync. \
                 Name the indexed properties explicitly in the select and root every \
                 where pattern at the document variable to sync incrementally"
            );
            return self.resync_vector_index(graph_source_id).await;
        }

        // Compiled against the ledger at `ledger_t`, and sound for the reason
        // given at the matching step in `sync_bm25_index`: namespaces are
        // append-only, so a predicate with a flake in the window encodes here.
        let compiled_deps = CompiledPropertyDeps::compile(&analysis.deps, |iri: &str| {
            ledger.snapshot.encode_iri(iri)
        });

        // 6. Trace commits and collect affected subjects. Branch-aware
        //    store so the walk can resolve pre-fork ancestors when the
        //    ledger is a branch.
        let mut affected_sids: HashSet<fluree_db_core::Sid> = HashSet::new();
        let commit_store = self
            .content_store_for_record_or_id(ledger.ns_record.as_ref(), &ledger.storage_namespace())
            .await?;
        let stream =
            trace_first_parent_commits_by_id(commit_store, head_commit_id.clone(), old_watermark);
        futures::pin_mut!(stream);

        while let Some(result) = stream.next().await {
            let commit = result?;
            let subjects = compiled_deps.affected_subjects(&commit.flakes);
            affected_sids.extend(subjects);
        }

        // Nothing the index covers changed in this window. Same reasoning, and the
        // same fix, as the BM25 path in `bm25.rs` — see the long comment there for
        // the production incident that motivated it. An empty set here is the walk
        // succeeding and reporting no indexed property was touched, not a failure
        // to determine one — step 5 already declined every query whose
        // dependencies cannot be tracked — so the index is already correct as of
        // `ledger_t` and rebuilding it is pure waste. Vector rebuilds are dearer
        // than BM25 ones, because a resync re-embeds every document.
        if affected_sids.is_empty() {
            self.advance_vector_index(
                graph_source_id,
                &held,
                &index_cid,
                VectorChanges::default(),
                &ledger,
                &source_ledger_alias,
                ledger_t,
            )
            .await?;
            info!(
                graph_source_id = %graph_source_id,
                old_watermark = old_watermark,
                ledger_t = ledger_t,
                "No indexed properties changed in this window; advancing watermark without a resync"
            );
            return Ok(VectorSyncResult {
                graph_source_id: graph_source_id.to_string(),
                upserted: built.upserted,
                removed: built.removed,
                skipped: built.skipped,
                old_watermark,
                new_watermark: ledger_t,
                was_full_resync: false,
            });
        }

        // 7. Convert affected Sids to IRIs
        let affected_iris: HashSet<Arc<str>> = affected_sids
            .into_iter()
            .filter_map(|sid| {
                ledger
                    .snapshot
                    .decode_sid(&sid)
                    .map(|s| Arc::from(s.as_str()))
            })
            .collect();

        info!(
            graph_source_id = %graph_source_id,
            affected_count = affected_iris.len(),
            "Found affected subjects for incremental update"
        );

        // 8. Re-run the indexing query over the affected subjects, and collect
        //    what changes: one slice's documents are let go before the next.
        let context = query
            .get("@context")
            .cloned()
            .unwrap_or(serde_json::json!({}));
        let prefix_map = extract_prefix_map(&context);
        let mut changes = VectorChanges::default();
        let mut update_result = built;
        let db = GraphDb::from_ledger_state(&ledger);
        for (query, subjects) in scoped_to_subjects(&query, &affected_iris, graph_source_id) {
            let results = self.indexing_answers(&db, &query).await?;
            // Full IRIs, as the index and the affected subjects have them.
            let results = expand_ids_in_results(results, &prefix_map);
            let results = expand_properties_in_results(results, &prefix_map);

            let index = held.read().await;
            let applied =
                IncrementalVectorUpdater::new(source_ledger_alias.as_str(), &index, &mut changes)
                    .apply_update(&results, &subjects);
            update_result.upserted += applied.upserted;
            update_result.removed += applied.removed;
            update_result.skipped += applied.skipped;
        }

        info!(
            graph_source_id = %graph_source_id,
            upserted = update_result.upserted,
            removed = update_result.removed,
            skipped = update_result.skipped,
            "Computed incremental update"
        );

        // 9. Persist it, publish it, and make it in the index held
        let new_index_id = self
            .advance_vector_index(
                graph_source_id,
                &held,
                &index_cid,
                changes,
                &ledger,
                &source_ledger_alias,
                ledger_t,
            )
            .await?;

        info!(
            graph_source_id = %graph_source_id,
            index_id = %new_index_id,
            ledger_t = ledger_t,
            "Persisted synced vector index"
        );

        Ok(VectorSyncResult {
            graph_source_id: graph_source_id.to_string(),
            upserted: update_result.upserted,
            removed: update_result.removed,
            skipped: update_result.skipped,
            old_watermark,
            new_watermark: ledger_t,
            was_full_resync: false,
        })
    }

    /// Go on with a build that has not read every document yet: those after
    /// the last it read, a [`BUILD_STEP`] at a time, each published before
    /// the next, with how far it got. Stopped at any point, by a restart or a
    /// move to another server, it loses a step at most. The index stays as of
    /// `t`, when it was begun, and what was read later than that is read
    /// again by the sync from there.
    #[allow(clippy::too_many_arguments)]
    async fn build_on(
        &self,
        graph_source_id: &str,
        held: &HeldVectors,
        head: &mut ContentId,
        query: &JsonValue,
        ledger: &LedgerState,
        source_ledger_alias: &str,
        t: i64,
    ) -> Result<IncrementalVectorUpdateResult> {
        let mut all = IncrementalVectorUpdateResult::default();
        let Built::To(last) = held.read().await.metadata.built.clone() else {
            return Ok(all);
        };
        let prefix_map = prefixes_of(query);
        let db = GraphDb::from_ledger_state(ledger);
        let mut left = self.subjects_to_index(&db, query).await?;
        left.retain(|iri| *iri > last);
        info!(graph_source_id = %graph_source_id, left = left.len(), "Building vector index");

        let mut slices = scoped_to_subjects(query, &left, graph_source_id).peekable();
        loop {
            let mut changes = VectorChanges::default();
            let mut last = None;
            for (query, subjects) in slices.by_ref().take(BUILD_STEP) {
                let results = self.indexing_answers(&db, &query).await?;
                let results = expand_ids_in_results(results, &prefix_map);
                let results = expand_properties_in_results(results, &prefix_map);
                let index = held.read().await;
                let applied =
                    IncrementalVectorUpdater::new(source_ledger_alias, &index, &mut changes)
                        .apply_update(&results, &subjects);
                all.upserted += applied.upserted;
                all.removed += applied.removed;
                all.skipped += applied.skipped;
                last = subjects.into_iter().max();
            }
            let more = slices.peek().is_some();
            changes.built = Some(match last {
                Some(last) if more => Built::To(last),
                _ => Built::Whole,
            });
            *head = self
                .advance_vector_index(
                    graph_source_id,
                    held,
                    head,
                    changes,
                    ledger,
                    source_ledger_alias,
                    t,
                )
                .await?;
            if !more {
                return Ok(all);
            }
        }
    }

    /// Store what `changes` makes of the index held as of `loaded`, publish
    /// it as of `t`, and only then make it so in memory. Returns its head.
    #[allow(clippy::too_many_arguments)]
    async fn advance_vector_index(
        &self,
        graph_source_id: &str,
        held: &HeldVectors,
        loaded: &ContentId,
        changes: VectorChanges,
        ledger: &LedgerState,
        source_ledger_alias: &str,
        t: i64,
    ) -> Result<ContentId> {
        let store = self.graph_source_store(graph_source_id)?;
        let stored = {
            let index = held.read().await;
            // `changes` are of the index as of `loaded`: each says what a
            // document becomes, whatever it was.
            if index.head() != Some(loaded) {
                return Err(moved(graph_source_id));
            }
            let mut watermark = index.watermark.clone();
            watermark.update(source_ledger_alias, t);
            index.save(&changes, watermark, None, &*store).await?
        };
        let head = stored.head().clone();
        let _moving = held.moving().await;
        self.publish_vector_head(graph_source_id, Over::Loaded(loaded), &stored, ledger, t)
            .await?;
        held.published(loaded, stored, changes).await;
        Ok(head)
    }

    /// Full resync of a vector index.
    ///
    /// Rebuilds the entire index from scratch by re-running the indexing query.
    pub async fn resync_vector_index(&self, graph_source_id: &str) -> Result<VectorSyncResult> {
        self.resync_vector_index_with(graph_source_id, false).await
    }

    /// [`Self::resync_vector_index`], replacing the head even at the same
    /// `t` when `replace`, as a purge rebuilds an index that held erased
    /// values.
    pub(crate) async fn resync_vector_index_with(
        &self,
        graph_source_id: &str,
        replace: bool,
    ) -> Result<VectorSyncResult> {
        let graph_source_id = &crate::LedgerId::parse(graph_source_id)?;

        info!(graph_source_id = %graph_source_id, "Starting full vector index resync");

        // 1. Look up graph source record
        let record = self
            .nameservice()
            .lookup_graph_source(graph_source_id)
            .await?
            .ok_or_else(|| {
                crate::ApiError::NotFound(format!("Graph source not found: {graph_source_id}"))
            })?;

        if record.retracted {
            return Err(crate::ApiError::GraphSourceRetracted(format!(
                "Cannot resync retracted graph source: {graph_source_id}"
            )));
        }

        // Parse config
        let config: JsonValue = serde_json::from_str(&record.config)?;
        let query = config
            .get("query")
            .cloned()
            .unwrap_or(serde_json::json!({}));
        let embedding_property = config
            .get("embedding_property")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                crate::ApiError::Config(
                    "Missing embedding_property in graph source config".to_string(),
                )
            })?;
        let dimensions = config
            .get("dimensions")
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| {
                crate::ApiError::Config("Missing dimensions in graph source config".to_string())
            })? as usize;

        // Get source ledger
        let source_ledger_alias = record
            .dependencies
            .first()
            .ok_or_else(|| {
                crate::ApiError::Config("Graph source has no source ledger".to_string())
            })?
            .clone();

        // 2. Load source ledger
        let ledger = self.ledger_held(&source_ledger_alias).await?;
        check_source_instance(
            &record,
            &source_ledger_alias,
            ledger.storage_namespace().root(),
        )?;
        let ledger_t = ledger.t();

        // 3. What it replaces is as of
        let old_watermark = record.index_t;

        // 4. Build new index
        // Parse metric from config
        let metric_str = config
            .get("metric")
            .and_then(|v| v.as_str())
            .unwrap_or("Cosine");
        let metric = match metric_str {
            "Dot" => fluree_db_query::vector::DistanceMetric::Dot,
            "Euclidean" => fluree_db_query::vector::DistanceMetric::Euclidean,
            _ => fluree_db_query::vector::DistanceMetric::Cosine,
        };
        let built = self
            .built_vector_index(&VectorIndexOf {
                ledger: &ledger,
                ledger_alias: &source_ledger_alias,
                query: &query,
                embedding_property,
                dimensions,
                metric,
            })
            .await?;
        let upserted = built.indexed_count();
        let skipped = built.skipped_count();
        let mut index = built.build();

        info!(
            graph_source_id = %graph_source_id,
            upserted = upserted,
            skipped = skipped,
            "Built new vector index"
        );

        // 5. Persist new index and update head pointer
        let store = self.graph_source_store(graph_source_id)?;
        let none = VectorChanges::default();
        let stored = index
            .save(
                &none,
                index.watermark.clone(),
                record.index_id.as_ref(),
                &*store,
            )
            .await?;
        let new_index_id = stored.head().clone();

        // 6. Update graph source index record (head pointer): built fresh
        // from the ledger, so a purge's rebuild replaces one at the same `t`.
        let over = if replace { Over::Same } else { Over::Earlier };
        self.publish_vector_head(graph_source_id, over, &stored, &ledger, ledger_t)
            .await?;
        index.saved(stored, none);
        self.vector_indexes.hold(graph_source_id, index).await;

        info!(
            graph_source_id = %graph_source_id,
            index_id = %new_index_id,
            ledger_t = ledger_t,
            "Completed full vector index resync"
        );

        Ok(VectorSyncResult {
            graph_source_id: graph_source_id.to_string(),
            upserted,
            removed: 0, // Full resync doesn't track removals
            skipped,
            old_watermark,
            new_watermark: ledger_t,
            was_full_resync: true,
        })
    }

    /// Drop a vector index.
    ///
    /// This marks the graph source as retracted in the nameservice, and
    /// deletes its files.
    pub async fn drop_vector_index(&self, graph_source_id: &str) -> Result<VectorDropResult> {
        let graph_source_id = &crate::LedgerId::parse(graph_source_id)?;
        info!(graph_source_id = %graph_source_id, "Dropping vector index");

        // Look up graph source record
        let record = self
            .nameservice()
            .lookup_graph_source(graph_source_id)
            .await?
            .ok_or_else(|| {
                crate::ApiError::NotFound(format!("Graph source not found: {graph_source_id}"))
            })?;

        if record.retracted {
            return Ok(VectorDropResult {
                graph_source_id: graph_source_id.to_string(),
                deleted_snapshots: 0,
                was_already_retracted: true,
            });
        }

        // Mark as retracted
        let (name, branch) = split_ledger_id(graph_source_id).map_err(|e| {
            crate::ApiError::config(format!("Invalid graph source ID '{graph_source_id}': {e}"))
        })?;

        self.publisher()?
            .retract_graph_source(&name, &branch)
            .await?;
        let (deleted_snapshots, _) = self.release_vector_files(&record).await;

        info!(graph_source_id = %graph_source_id, "Marked vector index as retracted");

        Ok(VectorDropResult {
            graph_source_id: graph_source_id.to_string(),
            deleted_snapshots,
            was_already_retracted: false,
        })
    }

    /// Delete every file of dropped vector index `record`. Returns how many,
    /// and why any was not: a file left behind is no reason to keep the index.
    pub(crate) async fn release_vector_files(
        &self,
        record: &fluree_db_nameservice::GraphSourceRecord,
    ) -> (usize, Vec<String>) {
        use fluree_db_query::vector::embedded::every_file_of;
        self.vector_indexes.forget(&record.graph_source_id);
        let Some(head) = &record.index_id else {
            return (0, vec![]);
        };
        let released = async {
            let store = self.graph_source_store(&record.graph_source_id)?;
            let files = every_file_of(&*store, head).await?;
            let failed = store.release_many(&files).await;
            let why = failed.iter().map(|(id, e)| format!("{id}: {e}")).collect();
            Ok::<_, crate::ApiError>((files.len() - failed.len(), why))
        }
        .await;
        let (deleted, why) = released.unwrap_or_else(|e| (0, vec![e.to_string()]));
        for why in &why {
            warn!(graph_source_id = %record.graph_source_id, %why, "A vector index's file is not deleted");
        }
        (deleted, why)
    }
}

#[cfg(all(test, feature = "native", feature = "vector"))]
mod tests {
    use super::*;
    use crate::FlureeBuilder;
    use serde_json::json;

    /// A build stopped on its way, as a server is that goes away, is gone on
    /// with by the next sync from the last step published. What changed in
    /// between is in the index too, whether the build had read it or not.
    #[tokio::test]
    async fn a_build_stopped_on_its_way_goes_on_from_there() {
        const DOCS: usize = 4_500;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().to_string_lossy().to_string();
        let fluree = FlureeBuilder::file(&path).build_async().await.unwrap();
        fluree.create_ledger("docs").await.unwrap();
        let doc = |n: usize, is: f32| {
            json!({ "@id": format!("urn:doc:{n:04}"),
                    "urn:is": { "@value": [is, 1.0, 2.0], "@type": "@vector" } })
        };
        let ledger = fluree.ledger("docs:main").await.unwrap();
        let docs: Vec<_> = (0..DOCS).map(|n| doc(n, n as f32)).collect();
        let docs = json!({ "@graph": docs });
        fluree.insert(ledger, &docs).await.unwrap();

        let query = json!({
            "where": [{ "@id": "?x", "urn:is": "?v" }],
            "select": { "?x": ["@id", "urn:is"] }
        });
        let config = VectorCreateConfig::new("found", "docs:main", query, "urn:is", 3);
        let part_built = async {
            loop {
                tokio::task::yield_now().await;
                if let Ok(index) = fluree.load_vector_index("found:main").await {
                    if !index.is_empty() {
                        return (index.len(), index.metadata.built.clone());
                    }
                }
            }
        };
        let (had, built) = tokio::select! {
            created = fluree.create_vector_index(config) => panic!("not stopped: {created:?}"),
            part = part_built => part,
        };
        assert!(
            matches!(built, Built::To(_)) && had < DOCS,
            "{had}: {built:?}"
        );
        drop(fluree);

        // One it had read changes and one goes; one is new, before where it
        // got to, and one after.
        let fluree = FlureeBuilder::file(&path).build_async().await.unwrap();
        let ledger = fluree.ledger("docs:main").await.unwrap();
        let mut early = doc(0, 0.0);
        early["@id"] = json!("urn:doc:0000a");
        let changed = json!({ "@graph": [doc(1, -5.0), early, doc(DOCS, 7.0)] });
        let ledger = fluree.upsert(ledger, &changed).await.unwrap().ledger;
        let gone = json!({ "where": { "@id": "urn:doc:0002", "?p": "?o" },
                           "delete": { "@id": "urn:doc:0002", "?p": "?o" } });
        let ledger = fluree.update(ledger, &gone).await.unwrap().ledger;

        let synced = fluree.sync_vector_index("found:main").await.unwrap();
        assert!(!synced.was_full_resync);
        // Those not read, the last one new among them; then the three changed.
        assert_eq!(synced.upserted, DOCS + 1 - had + 3);
        let index = fluree.load_vector_index("found:main").await.unwrap();
        assert_eq!(index.metadata.built, Built::Whole);
        assert_eq!(index.watermark.get("docs:main"), Some(ledger.t()));
        assert_eq!(index.len(), DOCS + 1);
        let holds = |iri: &str| index.contains("docs:main", iri);
        assert!(holds("urn:doc:0000a") && holds(&format!("urn:doc:{DOCS}")));
        assert!(!holds("urn:doc:0002"));
        let near = index.search(&[-5.0, 1.0, 2.0], 1).unwrap();
        assert_eq!(&*near[0].iri, "urn:doc:0001", "as it is now");

        // Nothing is left to build.
        let again = fluree.sync_vector_index("found:main").await.unwrap();
        assert_eq!(again.upserted, 0);
    }
}
