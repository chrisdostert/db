//! A reindex of a live ledger: commits made while it rebuilds stay novelty
//! above the rebuilt index, as above any index, and the reindex publishes.

#![cfg(feature = "native")]

use crate::support::genesis_ledger_for_fluree;
use fluree_db_api::{FlureeBuilder, ReindexOptions};
use serde_json::json;

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_reindex_publishes_while_commits_land() {
    let fluree = FlureeBuilder::memory().build_memory();
    let ledger_id = "it/reindex-live:main";
    let ctx = json!({ "ex": "http://example.org/" });

    let mut ledger = genesis_ledger_for_fluree(&fluree, ledger_id).await;
    for batch in 0..20 {
        let graph: Vec<_> = (0..1_000)
            .map(|i| json!({ "@id": format!("ex:s{batch}-{i}"), "ex:n": i, "ex:label": format!("thing {batch} {i}") }))
            .collect();
        ledger = fluree
            .insert(ledger, &json!({ "@context": ctx, "@graph": graph }))
            .await
            .expect("insert")
            .ledger;
    }
    let before = ledger.t();

    let writer = {
        let (fluree, ctx) = (fluree.clone(), ctx.clone());
        async move {
            let mut ledger = fluree.ledger(ledger_id).await.expect("ledger");
            for i in 0..40 {
                ledger = fluree
                    .insert(
                        ledger,
                        &json!({ "@context": ctx, "@id": format!("ex:live{i}"), "ex:n": i }),
                    )
                    .await
                    .expect("a commit while the reindex runs")
                    .ledger;
            }
            ledger.t()
        }
    };
    let (rebuilt, last) =
        tokio::join!(fluree.reindex(ledger_id, ReindexOptions::default()), writer);
    let rebuilt = rebuilt.expect("the reindex publishes though commits landed");
    assert!(
        rebuilt.index_t >= before,
        "it rebuilt what was committed when it began"
    );
    assert_eq!(last, before + 40);

    // Every commit is read: what the index holds and what came after it.
    let loaded = fluree.ledger(ledger_id).await.expect("load");
    assert_eq!(loaded.t(), last);
    let rows = crate::support::query_sparql(
        &fluree,
        &loaded,
        "PREFIX ex: <http://example.org/> SELECT (COUNT(?s) AS ?c) WHERE { ?s ex:n ?n }",
    )
    .await
    .expect("count")
    .to_jsonld(&loaded.snapshot)
    .expect("jsonld");
    assert_eq!(rows, json!([[20_040]]), "every subject, indexed or not");
}
