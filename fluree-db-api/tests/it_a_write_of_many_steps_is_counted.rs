//! What a write of many steps leaves is planned from all it wrote, not from
//! what it had come to when its own steps were planned.

#![cfg(feature = "native")]

use fluree_db_api::{FlureeBuilder, QueryExecutionOptions};
use serde_json::{json, Value};

const FIRST: usize = 300;
const LAST: usize = 5000;

/// The most rows any pattern of the plan was thought to have.
fn most_expected(node: &Value) -> f64 {
    let own = node["details"]["estimate"]["pattern-rows"].as_f64();
    let beneath = node["children"].as_array().into_iter().flatten();
    beneath.map(most_expected).chain(own).fold(0.0, f64::max)
}

#[tokio::test(flavor = "current_thread")]
async fn what_a_write_of_many_steps_leaves_is_counted_whole() {
    let fluree = FlureeBuilder::memory().build_memory();
    let ledger = fluree.create_ledger("t:main").await.unwrap();
    let held = json!({ "@context": { "ex": "http://example.org/ns/" }, "@id": "ex:held", "ex:name": "held" });
    fluree.insert(ledger, &held).await.unwrap();
    fluree.reindex("t:main", Default::default()).await.unwrap();

    let step = |from: usize, to: usize| {
        let facts: String = (from..to)
            .map(|i| format!("ex:t{i} ex:in ex:g{i} . "))
            .collect();
        format!("INSERT DATA {{ {facts} }}")
    };
    let write = format!(
        "PREFIX ex: <http://example.org/ns/> {} ; {}",
        step(0, FIRST),
        step(FIRST, LAST)
    );
    fluree
        .graph("t:main")
        .transact()
        .sparql_update(&write)
        .commit()
        .await
        .unwrap();

    let db = fluree.db("t:main").await.unwrap();
    let query = "PREFIX ex: <http://example.org/ns/> SELECT * WHERE { ?a ex:in ?b . ?b ex:in ?c }";
    let report = fluree
        .explain_analyze(&db, query, QueryExecutionOptions::default())
        .await
        .unwrap();
    let roots = report["analyze"]["roots"].as_array().unwrap();
    let expected = roots.iter().map(most_expected).fold(0.0, f64::max);
    assert!(
        expected >= LAST as f64 / 2.0,
        "{LAST} facts are held, and {expected} expected"
    );
}
