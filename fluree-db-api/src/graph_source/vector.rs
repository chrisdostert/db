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
use crate::graph_source::scope::scoped_to_subjects;
#[cfg(feature = "vector")]
use crate::graph_source::source_instance::{
    check_source_instance, instance_of, is_suspended, SOURCE_INSTANCE,
};
#[cfg(feature = "vector")]
use crate::Result;
#[cfg(feature = "vector")]
use fluree_db_core::{ledger_id::split_ledger_id, ContentId};
#[cfg(feature = "vector")]
use fluree_db_ledger::LedgerState;
#[cfg(feature = "vector")]
use fluree_db_nameservice::GraphSourceType;
#[cfg(feature = "vector")]
use fluree_db_query::parse::parse_query;
#[cfg(feature = "vector")]
use fluree_db_query::vector::embedded::{
    HeldVectors, IncrementalVectorUpdateResult, IncrementalVectorUpdater, Stored, VectorChanges,
    VectorIndex, VectorIndexBuilder, VectorPropertyDeps,
};
#[cfg(feature = "vector")]
use fluree_db_query::{execute, ContextConfig, ExecutableQuery, QueryOutput, VarRegistry};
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
        let ledger = self.ledger(&config.ledger).await?;
        let source_t = ledger.t();

        info!(
            ledger = %config.ledger,
            t = source_t,
            "Loaded source ledger"
        );

        // 2. Execute indexing query
        let results = self
            .execute_vector_indexing_query(&ledger, &config.query)
            .await?;

        info!(result_count = results.len(), "Executed indexing query");

        // 2b. Expand prefixed IRIs in @id fields and property names to full IRIs
        let context = config
            .query
            .get("@context")
            .cloned()
            .unwrap_or(serde_json::json!({}));
        let prefix_map = extract_prefix_map(&context);
        let results = expand_ids_in_results(results, &prefix_map);
        let results = expand_properties_in_results(results, &prefix_map);

        // 2c. Expand embedding property name if prefixed
        let embedding_property = expand_prefixed_iri(&config.embedding_property, &prefix_map)
            .unwrap_or_else(|| config.embedding_property.clone());

        // 3. Build vector index
        let property_deps = VectorPropertyDeps::from_query(&embedding_property, &config.query);
        let metric = config
            .metric
            .unwrap_or(fluree_db_query::vector::DistanceMetric::Cosine);

        let mut builder =
            VectorIndexBuilder::new(config.ledger.as_str(), config.dimensions, metric)?
                .with_embedding_property(&embedding_property)
                .with_property_deps(property_deps)
                .with_watermark(source_t);

        for result in &results {
            builder.add_result(result)?;
        }

        let vector_count = builder.indexed_count();
        let skipped_count = builder.skipped_count();
        let mut index = builder.build();

        info!(
            vector_count = vector_count,
            skipped_count = skipped_count,
            dimensions = config.dimensions,
            "Built vector index"
        );

        // 4. Persist the index
        let store = self.graph_source_store(&graph_source_id)?;
        let none = VectorChanges::default();
        let stored = index
            .save(&none, index.watermark.clone(), None, &*store)
            .await?;
        let index_id = stored.head().clone();

        info!(
            index_id = %index_id,
            index_t = source_t,
            "Persisted vector index"
        );

        // 5. Publish graph source record to nameservice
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

        info!(
            graph_source_id = %graph_source_id,
            vector_count = vector_count,
            index_t = source_t,
            "Created vector similarity search index"
        );

        Ok(VectorCreateResult {
            graph_source_id,
            vector_count,
            skipped_count,
            dimensions: config.dimensions,
            index_t: source_t,
            index_id: Some(index_id),
        })
    }

    /// Execute the indexing query and return JSON-LD results.
    ///
    /// Executes the query and formats results as JSON-LD objects suitable for indexing.
    /// Each result object will have an `@id` field identifying the document.
    pub(crate) async fn execute_vector_indexing_query(
        &self,
        ledger: &LedgerState,
        query_json: &JsonValue,
    ) -> Result<Vec<JsonValue>> {
        // Parse the query
        let mut vars = VarRegistry::new();
        let parsed = parse_query(query_json, ledger.snapshot.as_ref(), &mut vars, None)?;

        // Execute with a wildcard select so the operator pipeline does not project away
        // bindings we need for indexing (Wildcard naturally drops any hydration).
        let mut parsed_for_exec = parsed.clone();
        parsed_for_exec.output = QueryOutput::wildcard();

        let executable = ExecutableQuery::simple(parsed_for_exec);

        let db = ledger.as_graph_db_ref(0);
        let batches = execute(db, &vars, &executable, ContextConfig::default()).await?;

        // Format using the standard JSON-LD formatter
        let result = crate::query::helpers::build_query_result(
            vars,
            parsed,
            batches,
            Some(ledger.t()),
            Some(ledger.novelty.clone()),
            None,
        );

        let json = result.to_jsonld_async(ledger.as_graph_db_ref(0)).await?;
        match json {
            JsonValue::Array(arr) => Ok(arr),
            JsonValue::Object(_) => Ok(vec![json]),
            _ => Ok(Vec::new()),
        }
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
            .at(graph_source_id, head, newest, &*store)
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
    ) -> Result<()> {
        let published = self
            .publish_vector_head_once(graph_source_id, over, stored, ledger)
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
        let (head, t, sources) = (stored.head(), ledger.t(), [source_view(ledger)]);
        if matches!(over, Over::Same) {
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
        let held = self.held_vectors(graph_source_id, &index_cid).await?;
        let (index_cid, old_watermark) = {
            let index = held.read().await;
            (
                index.head().cloned().unwrap_or(index_cid),
                index.watermark.get(&source_ledger_alias).unwrap_or(0),
            )
        };

        // Already up to date?
        if ledger_t <= old_watermark {
            info!(graph_source_id = %graph_source_id, ledger_t = ledger_t, "Index already up to date");
            return Ok(VectorSyncResult {
                graph_source_id: graph_source_id.to_string(),
                upserted: 0,
                removed: 0,
                skipped: 0,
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
                upserted: 0,
                removed: 0,
                skipped: 0,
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

        // 8. Re-run the indexing query over the affected subjects.
        let context = query
            .get("@context")
            .cloned()
            .unwrap_or(serde_json::json!({}));
        let prefix_map = extract_prefix_map(&context);
        let mut updates = vec![];
        for (query, subjects) in scoped_to_subjects(&query, &affected_iris, graph_source_id) {
            let results = self.execute_vector_indexing_query(&ledger, &query).await?;
            // Full IRIs, as the index and the affected subjects have them.
            let results = expand_ids_in_results(results, &prefix_map);
            let results = expand_properties_in_results(results, &prefix_map);

            updates.push((results, subjects));
        }

        // 9. Collect what changes
        let mut update_result = IncrementalVectorUpdateResult::default();
        let changes = {
            let index = held.read().await;
            let mut updater = IncrementalVectorUpdater::new(source_ledger_alias.as_str(), &index);
            for (results, subjects) in &updates {
                let applied = updater.apply_update(results, subjects);
                update_result.upserted += applied.upserted;
                update_result.removed += applied.removed;
                update_result.skipped += applied.skipped;
            }
            updater.into_changes()
        };

        info!(
            graph_source_id = %graph_source_id,
            upserted = update_result.upserted,
            removed = update_result.removed,
            skipped = update_result.skipped,
            "Computed incremental update"
        );

        // 10. Persist it, publish it, and make it in the index held
        let new_index_id = self
            .advance_vector_index(
                graph_source_id,
                &held,
                &index_cid,
                changes,
                &ledger,
                &source_ledger_alias,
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

    /// Store what `changes` makes of the index held as of `loaded`, publish
    /// it as of `ledger`, and only then make it so in memory. Returns its
    /// head.
    async fn advance_vector_index(
        &self,
        graph_source_id: &str,
        held: &HeldVectors,
        loaded: &ContentId,
        changes: VectorChanges,
        ledger: &LedgerState,
        source_ledger_alias: &str,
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
            watermark.update(source_ledger_alias, ledger.t());
            index.save(&changes, watermark, None, &*store).await?
        };
        let head = stored.head().clone();
        let _moving = held.moving().await;
        self.publish_vector_head(graph_source_id, Over::Loaded(loaded), &stored, ledger)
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
        let ledger = self.ledger(&source_ledger_alias).await?;
        check_source_instance(
            &record,
            &source_ledger_alias,
            ledger.storage_namespace().root(),
        )?;
        let ledger_t = ledger.t();

        // 3. What it replaces is as of
        let old_watermark = record.index_t;

        // 4. Execute indexing query
        let results = self.execute_vector_indexing_query(&ledger, &query).await?;

        // Expand prefix map for @id fields and property names
        let context = query
            .get("@context")
            .cloned()
            .unwrap_or(serde_json::json!({}));
        let prefix_map = extract_prefix_map(&context);
        let results = expand_ids_in_results(results, &prefix_map);
        let results = expand_properties_in_results(results, &prefix_map);

        // Expand embedding property name if prefixed
        let embedding_property_expanded = expand_prefixed_iri(embedding_property, &prefix_map)
            .unwrap_or_else(|| embedding_property.to_string());

        // 5. Build new index
        let property_deps = VectorPropertyDeps::from_query(&embedding_property_expanded, &query);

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

        let mut builder =
            VectorIndexBuilder::new(source_ledger_alias.as_str(), dimensions, metric)?
                .with_embedding_property(&embedding_property_expanded)
                .with_property_deps(property_deps)
                .with_watermark(ledger_t);

        for result in &results {
            builder.add_result(result)?;
        }

        let upserted = builder.indexed_count();
        let skipped = builder.skipped_count();
        let mut index = builder.build();

        info!(
            graph_source_id = %graph_source_id,
            upserted = upserted,
            skipped = skipped,
            "Built new vector index"
        );

        // 6. Persist new index and update head pointer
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

        // 7. Update graph source index record (head pointer): built fresh
        // from the ledger, so a purge's rebuild replaces one at the same `t`.
        let over = if replace { Over::Same } else { Over::Earlier };
        self.publish_vector_head(graph_source_id, over, &stored, &ledger)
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
