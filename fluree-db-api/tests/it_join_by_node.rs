//! Rows that ask one node for several predicates share a scan of it.
//! Standalone: routing capture and the process-global fast-path switch.
#![cfg(feature = "native")]
mod support;

use fluree_db_api::{set_fast_paths_disabled, DataSetDb, Fluree, FlureeBuilder, ReindexOptions};
use serde_json::{json, Value};

const PREFIX: &str =
    "PREFIX ex: <http://example.org/> PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> ";
const EVENT: &str = "node read once";

struct Reset;
impl Drop for Reset {
    fn drop(&mut self) {
        set_fast_paths_disabled(false);
    }
}

fn normalized(result: &Value) -> Vec<String> {
    let bindings = result["results"]["bindings"].as_array().unwrap();
    let mut rows: Vec<_> = bindings.iter().map(ToString::to_string).collect();
    rows.sort();
    rows
}

/// `query`'s rows are `expected` many and those a scan per pair answers; a
/// shared scan answered them if `shared`.
async fn check(fluree: &Fluree, ds: &DataSetDb, query: &str, expected: usize, shared: bool) {
    let query = format!("{PREFIX}{query}");
    let mut answers = Vec::new();
    for off in [false, true] {
        let (spans, _guard) = support::span_capture::init_test_tracing();
        set_fast_paths_disabled(off);
        let result = fluree.query_dataset(ds, &query).await.expect(&query);
        let answer = result.to_sparql_json(&ds.primary().unwrap().snapshot);
        answers.push(normalized(&answer.unwrap()));
        assert_eq!(spans.has_event(EVENT), shared && !off, "off {off}: {query}");
    }
    assert_eq!(answers[0].len(), expected, "{query}: {:?}", answers[0]);
    assert_eq!(answers[0], answers[1], "{query}");
}

#[tokio::test(flavor = "current_thread")]
async fn one_scan_of_a_node_answers_as_one_a_pair_does() {
    assert!(std::env::var_os("FLUREE_DISABLE_QUERY_FAST_PATHS").is_none());
    let _reset = Reset;
    let dir = tempfile::tempdir().unwrap();
    let fluree = FlureeBuilder::file(dir.path().to_string_lossy().to_string())
        .build()
        .unwrap();
    let many: Vec<Value> = (0..1500).map(|n| json!(n)).collect();
    let crowd: Vec<Value> = (0..1500)
        .map(|n| json!({"@id": format!("ex:one{n}")}))
        .collect();
    let graph = |of: &str| {
        json!({
            "@context": {"ex":"http://example.org/"},
            "@graph": [
                {"@id":"ex:a", "@type":["ex:Person", "ex:Friend"], "ex:name":of, "ex:age":7,
                 "ex:edge":{"@id":"ex:b", "@annotation":{"@id":"ex:ann", "ex:source":"paper", "ex:name":"N"}},
                 "ex:label":[{"@value":"bonjour", "@language":"fr"}, {"@value":"hello", "@language":"en"}, "hello"]},
                {"@id":"ex:b", "@type":"ex:Person", "ex:name":"B", "ex:edge":{"@id":"ex:a"}},
                {"@id":"ex:wide", "ex:name":"W", "ex:age":9, "ex:n":many},
                {"@id":"ex:hub", "ex:boss":{"@id":"ex:hub"}, "@reverse":{"ex:at":crowd}}
            ]
        })
    };
    for alias in ["by/subject:main", "by/public:main"] {
        let ledger = fluree.create_ledger(alias).await.unwrap();
        fluree.insert(ledger, &graph(alias)).await.unwrap();
        fluree
            .reindex(alias, ReindexOptions::default())
            .await
            .unwrap();
    }

    // As indexed; then with facts told and taken back since.
    for novelty in [false, true] {
        if novelty {
            let told = "PREFIX ex: <http://example.org/> \
                DELETE DATA { ex:a ex:age 7 } ; \
                INSERT DATA { ex:a ex:name \"A2\" ; ex:new ex:c . ex:c a ex:Person ; ex:name \"C\" ; ex:age 1 }";
            fluree
                .graph("by/subject:main")
                .transact()
                .sparql_update(told)
                .commit()
                .await
                .unwrap();
        }
        let main = fluree.db("by/subject:main").await.unwrap();
        let public = fluree.db("by/public:main").await.unwrap();
        let alone = DataSetDb::new().with_default(main.clone());
        let both = DataSetDb::new()
            .with_default(main)
            .with_named("urn:public", public);
        let n = usize::from(novelty);
        let of = "VALUES ?s { ex:a ex:b ex:c ex:none } VALUES ?p { rdf:type ex:name ex:age ex:label ex:new ex:none }";
        for ds in [&alone, &both] {
            let all = 9 + 4 * n;
            check(
                &fluree,
                ds,
                &format!("SELECT ?s ?p ?o WHERE {{ {of} ?s ?p ?o }}"),
                all,
                true,
            )
            .await;
            check(
                &fluree,
                ds,
                &format!("SELECT ?s WHERE {{ {of} ?s ?p ?o }}"),
                all,
                true,
            )
            .await;
            check(
                &fluree,
                ds,
                &format!("SELECT ?s ?p WHERE {{ {of} ?s ?p ?o FILTER(ISLITERAL(?o)) }}"),
                6 + 2 * n,
                true,
            )
            .await;
        }
        // Each pair asked for, as often as it is.
        let twice = "SELECT ?p ?o WHERE { VALUES ?s { ex:a } VALUES ?p { ex:label ex:label rdf:type } ?s ?p ?o }";
        check(&fluree, &alone, twice, 8, true).await;
        // A name computed, as one read, is asked for alike.
        let read = "SELECT ?p ?o WHERE { VALUES (?s ?p) { (ex:a ex:name) (ex:b ex:edge) (ex:a ex:edge) (ex:a rdf:type) } ?s ?p ?o }";
        check(&fluree, &alone, read, 5 + n, true).await;
        // A named graph's subjects are read whole before the predicates are
        // looked at: one scan each already.
        let named = format!("SELECT ?s ?p ?o WHERE {{ {of} GRAPH <urn:public> {{ ?s ?p ?o }} }}");
        check(&fluree, &both, &named, 9, false).await;
        // Few enough to ask one by one; too many rows to read for so few.
        check(
            &fluree,
            &alone,
            "SELECT ?o WHERE { VALUES ?s { ex:b } VALUES ?p { ex:name ex:edge } ?s ?p ?o }",
            2,
            false,
        )
        .await;
        check(&fluree, &alone, "SELECT ?o WHERE { VALUES ?s { ex:wide } VALUES ?p { ex:name ex:edge ex:age } ?s ?p ?o }", 2, false).await;
        // An annotation's link is read by its own rule.
        let link = "SELECT ?p ?o WHERE { VALUES ?s { ex:ann } VALUES ?p { rdf:reifies ex:source ex:name ex:age } ?s ?p ?o }";
        check(&fluree, &alone, link, 3, true).await;
        // One left open takes every row.
        let open = "SELECT ?p ?o WHERE { VALUES (?s ?p) { (ex:b UNDEF) (ex:b ex:name) (ex:b ex:edge) (ex:b rdf:type) } ?s ?p ?o }";
        check(&fluree, &alone, open, 6, true).await;
        // So with what nodes are the object of, by a table or a filter.
        let of = "VALUES ?o { ex:a ex:b ex:Person ex:none }";
        let by = "rdf:type, ex:edge, ex:name, ex:new";
        let table = format!("VALUES ?p {{ {} }}", by.replace(',', ""));
        for ds in [&alone, &both] {
            for by in [&table, &format!("FILTER(?p IN ({by}))")] {
                let into = format!("SELECT ?s ?p ?o WHERE {{ {of} ?s ?p ?o {by} }}");
                check(&fluree, ds, &into, 4 + n, true).await;
            }
        }
        // Nothing of a node too many are linked to is read but what is asked.
        let hub = "SELECT ?s WHERE { VALUES ?o { ex:hub } ?s ?p ?o FILTER(?p IN (ex:boss, ex:edge, ex:name)) }";
        check(&fluree, &alone, hub, 1, false).await;
        // A literal equals others written unlike it: each pair is looked up.
        let literal = "SELECT ?s WHERE { VALUES ?o { 9 \"B\" } VALUES ?p { ex:name ex:age ex:edge } ?s ?p ?o }";
        check(&fluree, &alone, literal, 2, false).await;
    }
}
