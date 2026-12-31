//! An index an embedder prepares (`LedgerManagerConfig::prepares_indexes`):
//! the ledger is read from the one before until it is installed, commits are
//! applied meanwhile, and what was read of it ahead is what is read after.

use fluree_db_api::{Fluree, FlureeBuilder, LedgerManagerConfig, TriggerIndexOptions};
use serde_json::{json, Value};

const LEDGER: &str = "it/next-index:main";

async fn insert(fluree: &Fluree, doc: Value) {
    let graph = fluree.graph(LEDGER);
    graph
        .transact()
        .insert(&doc)
        .index_config(fluree.default_index_config())
        .commit()
        .await
        .expect("insert");
}

async fn update(fluree: &Fluree, sparql: &str) {
    let graph = fluree.graph(LEDGER);
    (graph
        .transact()
        .sparql_update(sparql)
        .index_config(fluree.default_index_config())
        .commit()
        .await)
        .expect("update");
}

fn people(from: usize, to: usize) -> Value {
    let people: Vec<_> = (from..to)
        .map(|i| {
            json!({
                "@id": format!("http://example.org/p{i}"),
                "http://example.org/name": format!("Person {i}"),
                "http://example.org/worksFor": {
                    "@id": format!("http://example.org/org{}", i % 7),
                    "@annotation": { "http://example.org/since": i },
                },
            })
        })
        .collect();
    json!({ "@graph": people })
}

/// What a view answers of names, their words and annotated links.
async fn answers(fluree: &Fluree, view: &fluree_db_api::GraphDb) -> Vec<String> {
    let mut all = vec![];
    for q in [
        "SELECT ?s ?n ?w WHERE { ?s <http://example.org/name> ?n BIND(fulltext(?n, \"person\") AS ?w) FILTER(?w > 0) }",
        "SELECT ?s ?o ?n WHERE { ?s <http://example.org/worksFor> ?o {| <http://example.org/since> ?n |} }",
        "SELECT ?s ?p ?o WHERE { ?s ?p ?o }",
    ] {
        let found = fluree.query(view, q).await.unwrap_or_else(|e| panic!("{q}: {e}"));
        let rows = found.to_jsonld(&view.snapshot).expect("rows");
        let mut rows: Vec<String> = rows.as_array().unwrap().iter().map(ToString::to_string).collect();
        assert!(!rows.is_empty(), "{q}");
        rows.sort();
        all.extend(rows);
    }
    all
}

async fn build(fluree: &Fluree) -> i64 {
    let options = TriggerIndexOptions::default().with_timeout(60_000);
    let built = fluree.trigger_index(LEDGER, options).await.expect("index");
    // Whatever would install it by itself has had the time to.
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    built.index_t
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_index_is_read_ahead_and_then_installed() {
    let dir = tempfile::tempdir().unwrap();
    let config = LedgerManagerConfig {
        prepares_indexes: true,
        ..Default::default()
    };
    let fluree = FlureeBuilder::file(dir.path().to_string_lossy())
        .with_indexing_thresholds(64 << 20, 256 << 30)
        .with_ledger_cache_config(config)
        // Only the builds asked for below.
        .with_indexer_config(fluree_db_indexer::IndexerConfig::default().with_catchup_sweeps(false))
        .build_async()
        .await
        .expect("build");
    fluree.create_ledger(LEDGER).await.expect("create");
    let held = fluree.ledger_cached(LEDGER).await.expect("held");
    update(
        &fluree,
        &format!(
            "PREFIX f: <https://ns.flur.ee/db#> INSERT DATA {{ GRAPH <urn:fluree:{LEDGER}#config> {{
                <urn:c> a f:LedgerConfig ; f:fullTextDefaults <urn:ft> .
                <urn:ft> a f:FullTextDefaults ; f:property <urn:ft:name> .
                <urn:ft:name> a f:FullTextProperty ; f:target <http://example.org/name> }} }}"
        ),
    )
    .await;
    let store = |db: &fluree_db_api::GraphDb| db.binary_store().map(|s| s.store_id());

    assert!(
        fluree.next_index(LEDGER).await.unwrap().is_none(),
        "none is published"
    );
    // A ledger never indexed has no words to search.
    insert(&fluree, people(500, 510)).await;
    build(&fluree).await;
    let (first, _) = (fluree.next_index(LEDGER).await.unwrap()).expect("published");
    assert!(first.install().await.unwrap());

    // Each round commits while its index is prepared; the last ends an
    // indexed link.
    for round in 0..3 {
        insert(&fluree, people(round * 100, round * 100 + 60)).await;
        let before = held.index_t().await;
        let built = build(&fluree).await;
        insert(&fluree, people(round * 100 + 60, round * 100 + 70)).await;
        fluree
            .refresh(LEDGER, Default::default())
            .await
            .expect("refresh");
        assert!(
            built > before && held.index_t().await == before,
            "no one installed it"
        );

        let (next, ahead) = fluree.next_index(LEDGER).await.unwrap().expect("published");
        let now = fluree.db(LEDGER).await.unwrap();
        assert_eq!(ahead.t, now.t, "it is read at the ledger's commit");
        assert_ne!(store(&ahead), store(&now));
        assert_eq!(answers(&fluree, &ahead).await, answers(&fluree, &now).await);

        insert(&fluree, people(round * 100 + 70, round * 100 + 80)).await;
        if round == 2 {
            update(
                &fluree,
                "DELETE { ?r ?p ?o } WHERE { ?r <http://example.org/since> 3 ; ?p ?o }",
            )
            .await;
            insert(&fluree, people(280, 290)).await;
        }
        let expected = answers(&fluree, &fluree.db(LEDGER).await.unwrap()).await;
        assert_eq!(held.index_t().await, before);
        assert!(next.install().await.unwrap());
        assert_eq!(held.index_t().await, built);
        let after = fluree.db(LEDGER).await.unwrap();
        assert_eq!(store(&after), store(&ahead), "what was read ahead is held");
        assert_eq!(answers(&fluree, &after).await, expected, "round {round}");
        assert!(
            fluree.next_index(LEDGER).await.unwrap().is_none(),
            "it is installed"
        );
    }

    // One a newer one replaced is not installed over it.
    insert(&fluree, people(400, 420)).await;
    build(&fluree).await;
    let (older, _) = fluree.next_index(LEDGER).await.unwrap().expect("published");
    insert(&fluree, people(420, 440)).await;
    let newest = build(&fluree).await;
    let (newer, _) = fluree.next_index(LEDGER).await.unwrap().expect("published");
    assert!(newer.install().await.unwrap());
    assert!(!older.install().await.unwrap_or(false));
    assert_eq!(held.index_t().await, newest);
}
