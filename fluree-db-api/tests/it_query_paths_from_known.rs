//! A transitive path starts from what is known: a constant, or what the
//! patterns before it found.

use crate::support;
use crate::support::{genesis_ledger, graphdb_from_ledger};
use fluree_db_api::FlureeBuilder;
use serde_json::{json, Value};

/// Actions whose shapes are not to meet another, among many classes whose
/// shapes nest as theirs do.
fn shapes() -> Value {
    let mut graph: Vec<Value> = (0..600)
        .map(|i| {
            if i >= 3 {
                return json!({ "@id": format!("ex:action{i}"), "@type": "ex:Action", "ex:property": (0..4).map(|j| json!({
                    "@id": format!("ex:input{i}-{j}"), "ex:name": "input", "ex:property": {
                        "@id": format!("ex:asks{i}-{j}"), "ex:name": "asks" } })).collect::<Vec<_>>() });
            }
            json!({ "@id": format!("ex:action{i}"), "@type": "ex:Action", "ex:property": {
                "@id": format!("ex:input{i}"), "ex:name": "input", "ex:not": {
                    "@id": format!("ex:never{i}"), "ex:property": {
                        "@id": format!("ex:held{i}"), "ex:name": "held", "ex:property": {
                            "@id": format!("ex:kind{i}"), "ex:name": "kind" } } } } })
        })
        .collect();
    graph.extend((0..400).map(|i| {
        json!({ "@id": format!("ex:class{i}"), "@type": "ex:Class", "ex:property": (0..5).map(|j| json!({
            "@id": format!("ex:p{i}-{j}"), "ex:name": "of a class", "ex:property": {
                "@id": format!("ex:q{i}-{j}"), "ex:name": "nested" } })).collect::<Vec<_>>() })
    }));
    json!({ "@context": { "ex": "http://example.org/" }, "@graph": graph })
}

#[tokio::test]
async fn a_path_from_a_known_thing_is_walked_once() {
    let fluree = FlureeBuilder::memory().build_memory();
    let ledger = fluree
        .insert(
            genesis_ledger(&fluree, "paths-from-known:main").await,
            &shapes(),
        )
        .await
        .unwrap()
        .ledger;
    let db = graphdb_from_ledger(&ledger);
    let first =
        "{ ex:action0 ex:property+ ?s } UNION { ex:action0 ex:property+/ex:not/ex:property+ ?s }";
    let of_each = "{ VALUES ?p { ex:name ex:not ex:or } ?s ?p ?o } UNION { VALUES ?p { ex:either } ?s ex:path ?path . ?path ?p ?o }";
    for (rest, rows) in [
        (String::new(), 3),
        ("?parent ex:property ?s .".to_string(), 3),
        (of_each.to_string(), 4),
        (format!("?parent ex:property ?s . {of_each}"), 4),
    ] {
        let sparql =
            format!("PREFIX ex: <http://example.org/> SELECT * WHERE {{ {first} {rest} }}");
        let plan = fluree.explain_sparql(&db, &sparql).await.unwrap();
        let plan = plan["plan"]["physical"].to_string();
        // Read first, every property there is would have the paths walked again for each.
        assert!(
            !plan.contains("\"input-rows\":1,"),
            "{rest}: a scan leads\n{plan}"
        );
        let found = support::query_sparql(&fluree, &ledger, &sparql)
            .await
            .unwrap();
        let found = found.to_jsonld(&ledger.snapshot).unwrap();
        assert_eq!(found.as_array().unwrap().len(), rows, "{rest}");
    }
}
