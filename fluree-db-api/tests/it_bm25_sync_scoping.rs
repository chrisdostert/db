//! The guard on the incremental-sync query narrowing.
//!
//! Everything else about that optimisation is invisible from outside. A scoped
//! sync and an unscoped one are *required* to produce identical indexes, so no
//! correctness assertion can tell them apart, and the fuel comparison in
//! `it_graph_source_bm25.rs` measures the query engine rather than this code
//! path — it passes with the whole change reverted. That left the optimisation
//! unguarded: forcing `scoped = None` in `sync_bm25_index` so the full query
//! always ran left every unit and integration test green.
//!
//! So assert on the one thing the sync path does differently: it reports which
//! branch it took. `sync_bm25_index` is driven end to end and the scoped-path
//! event has to appear while the decline event does not. Forcing the fallback,
//! deleting the call site, or making the guard reject a shape it should accept
//! all fail here.
//!
//! Its own `[[test]]` binary predates the shared capture helper, which keeps a
//! sibling test from leaving these callsites disabled. The capture is still
//! thread-local, so the assertion is sound only while the asserted event is
//! emitted on this thread.

mod support;

use fluree_db_api::{Bm25CreateConfig, FlureeBuilder};
use serde_json::json;

/// Message emitted by `sync_bm25_index` when it narrows the indexing query.
const SCOPED: &str = "Scoped indexing query to affected subjects";
/// Message emitted when it declines and falls back to the full scan.
const DECLINED: &str = "Indexing query not narrowed; falling back to the full scan";

#[tokio::test(flavor = "current_thread")]
async fn incremental_sync_actually_scopes_the_indexing_query() {
    let fluree = FlureeBuilder::memory().build_memory();

    let ledger_id = "bm25/scoping:main";
    let ledger0 = support::genesis_ledger(&fluree, ledger_id).await;
    let seed = json!({
        "@context": { "ex":"http://example.org/" },
        "@graph": [
            { "@id":"ex:doc1", "@type":"ex:Doc", "ex:title":"alpha beta" },
            { "@id":"ex:doc2", "@type":"ex:Doc", "ex:title":"beta gamma" },
            { "@id":"ex:doc3", "@type":"ex:Doc", "ex:title":"gamma delta" }
        ]
    });
    let ledger1 = fluree.insert(ledger0, &seed).await.unwrap().ledger;

    let query = json!({
        "@context": { "ex":"http://example.org/" },
        "where": [{ "@id":"?x", "@type":"ex:Doc", "ex:title":"?title" }],
        "select": { "?x": ["@id", "ex:title"] }
    });
    let created = fluree
        .create_full_text_index(Bm25CreateConfig::new("scoping", ledger_id, query))
        .await
        .expect("index creation");

    // One document of three changes, so the affected set is a strict subset and
    // the narrowing is load bearing rather than incidentally equal to
    // "everything".
    let delta = json!({
        "@context": { "ex":"http://example.org/" },
        "@graph": [{ "@id":"ex:doc2", "@type":"ex:Doc", "ex:title":"beta gamma omega" }]
    });
    let _ledger2 = fluree.insert(ledger1, &delta).await.unwrap().ledger;

    // Installed only around the sync, so nothing from setup is captured.
    let (store, guard) = support::span_capture::init_test_tracing();
    let sync = fluree
        .sync_bm25_index(&created.graph_source_id)
        .await
        .expect("incremental sync");
    drop(guard);

    assert!(
        !sync.was_full_resync,
        "this test is meaningless if the sync fell back to a full resync"
    );

    let seen = || {
        store
            .all_events()
            .iter()
            .map(|e| e.message().to_string())
            .collect::<Vec<_>>()
            .join("\n  ")
    };
    assert!(
        store.has_event(SCOPED),
        "the sync did not narrow its indexing query — the optimisation is not \
         wired into `sync_bm25_index`. Events seen:\n  {}",
        seen()
    );
    assert!(
        !store.has_event(DECLINED),
        "the sync declined to narrow a query shape it is supposed to accept. \
         Events seen:\n  {}",
        seen()
    );

    // The affected set is what gets bound, so an off-by-everything (binding the
    // whole corpus) would still emit the event above. Pin the count too.
    let scoped_event = store
        .find_events(SCOPED)
        .into_iter()
        .next()
        .expect("the scoped event was asserted present above");
    assert_eq!(
        scoped_event
            .fields
            .get("affected_count")
            .map(String::as_str),
        Some("1"),
        "one document changed, so exactly one subject should have been bound: {:?}",
        scoped_event.fields
    );
}

/// A window that touches more subjects than one slice is read and applied a
/// slice at a time, and comes to the index one apply would: every changed
/// document upserted, and one that no longer matches removed, whichever
/// slice it falls in.
#[tokio::test(flavor = "current_thread")]
async fn a_wide_sync_reads_and_applies_a_slice_at_a_time() {
    let fluree = FlureeBuilder::memory().build_memory();
    let ledger_id = "bm25/slices:main";
    let ledger0 = support::genesis_ledger(&fluree, ledger_id).await;
    let seed = json!({
        "@context": { "ex":"http://example.org/" },
        "@graph": [{ "@id":"ex:doc0", "@type":"ex:Doc", "ex:title":"first" }]
    });
    let ledger1 = fluree.insert(ledger0, &seed).await.unwrap().ledger;
    let query = json!({
        "@context": { "ex":"http://example.org/" },
        "where": [{ "@id":"?x", "@type":"ex:Doc", "ex:title":"?title" }],
        "select": { "?x": ["@id", "ex:title"] }
    });
    let created = fluree
        .create_full_text_index(Bm25CreateConfig::new("slices", ledger_id, query))
        .await
        .expect("index creation");

    // 2,500 new documents: three slices of a thousand at most.
    let docs: Vec<_> = (1..=2500)
        .map(|i| json!({ "@id": format!("ex:doc{i}"), "@type":"ex:Doc", "ex:title": format!("title {i}") }))
        .collect();
    let ledger2 = fluree
        .insert(
            ledger1,
            &json!({ "@context": { "ex":"http://example.org/" }, "@graph": docs }),
        )
        .await
        .unwrap()
        .ledger;
    let (store, guard) = support::span_capture::init_test_tracing();
    let sync = fluree
        .sync_bm25_index(&created.graph_source_id)
        .await
        .expect("sync");
    drop(guard);
    assert!(!sync.was_full_resync);
    assert_eq!(
        (sync.affected_subjects, sync.upserted, sync.removed),
        (2500, 2500, 0)
    );
    let mut slices: Vec<String> = store
        .find_events(SCOPED)
        .into_iter()
        .filter_map(|e| e.fields.get("affected_count").cloned())
        .collect();
    slices.sort();
    assert_eq!(slices, ["1000", "1000", "500"]);

    // One document of each slice no longer matches.
    let gone = ["ex:doc1", "ex:doc1500", "ex:doc2500"];
    let mut ledger = ledger2;
    for g in gone {
        let delete = json!({
            "@context": { "ex":"http://example.org/" },
            "where": { "@id": g, "ex:title":"?t" },
            "delete": { "@id": g, "ex:title":"?t" }
        });
        ledger = fluree.update(ledger, &delete).await.unwrap().ledger;
    }
    drop(ledger);
    let sync = fluree
        .sync_bm25_index(&created.graph_source_id)
        .await
        .expect("sync");
    assert_eq!(
        (sync.affected_subjects, sync.upserted, sync.removed),
        (3, 0, 3)
    );
}
