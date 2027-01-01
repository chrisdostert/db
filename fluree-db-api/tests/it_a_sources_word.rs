//! What a source says of a few things, of all it ever said: read by the
//! things asked of, however few its reports and however much each says.

#![cfg(feature = "native")]

use fluree_db_api::{
    CommitOpts, Fluree, FlureeBuilder, IndexConfig, QueryExecutionOptions, TxnOpts,
};
use serde_json::Value;

/// The most rows an operator of the plan handed on.
fn most_rows(node: &Value) -> u64 {
    let beneath = node["children"]
        .as_array()
        .into_iter()
        .flatten()
        .map(most_rows);
    beneath
        .chain(node["actual"]["rows"].as_u64())
        .max()
        .unwrap_or(0)
}

/// `reports` of one source, each of `each` things.
async fn reported(reports: usize, each: usize, indexed: bool) -> Fluree {
    let fluree = FlureeBuilder::memory().build_memory();
    let ledger = fluree.create_ledger("t:main").await.unwrap();
    let mut ttl = String::from(
        "@prefix ex: <http://example.org/ns/> .
         @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n",
    );
    for r in 0..reports {
        ttl += &format!("ex:r{r} ex:by ex:source ; ex:at {r} .\n");
        for i in 0..each {
            let fact = format!("ex:t{r}-{i} ex:name \"n{i}\"");
            ttl += &format!("{fact} . ex:r{r} rdf:reifies <<( {fact} )>> .\n");
        }
    }
    let config = IndexConfig {
        reindex_min_bytes: usize::MAX,
        reindex_max_bytes: usize::MAX,
    };
    let (txn, commit) = (TxnOpts::default(), CommitOpts::default());
    fluree
        .insert_turtle_with_opts(ledger, &ttl, txn, commit, &config, None)
        .await
        .unwrap();
    if indexed {
        fluree.reindex("t:main", Default::default()).await.unwrap();
    }
    fluree
}

#[tokio::test(flavor = "current_thread")]
async fn a_sources_word_is_read_by_the_things_asked_of() {
    for indexed in [false, true] {
        for (reports, each) in [(1, 2000), (4, 2000), (4, 4000)] {
            let fluree = reported(reports, each, indexed).await;
            let db = fluree.db("t:main").await.unwrap();
            for n in [1, 5, 40] {
                let of: String = (0..n).map(|i| format!("ex:t0-{i} ")).collect();
                let query = format!(
                    "PREFIX ex: <http://example.org/ns/>
                     PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
                     SELECT ?s ?p ?o ?said ?ended WHERE {{ VALUES ?s {{ {of} }}
                       ?r rdf:reifies <<( ?s ?p ?o )>> ; ex:by ex:source .
                       OPTIONAL {{ ?r ex:at ?said }} OPTIONAL {{ ?r ex:end ?ended }} }}"
                );
                let rows = fluree.query(&db, query.as_str()).await.unwrap().row_count();
                assert_eq!(rows, n);
                let report = fluree
                    .explain_analyze(&db, query.as_str(), QueryExecutionOptions::default())
                    .await
                    .unwrap();
                let roots = report["analyze"]["roots"].as_array().unwrap();
                let most = roots.iter().map(most_rows).max().unwrap();
                assert!(
                    most <= n as u64,
                    "{n} things, {reports} reports of {each}, indexed {indexed}: {most} rows handed on"
                );
            }
        }
    }
}
