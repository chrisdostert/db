//! Things looked up by a table of their names and towns, and checked to be of a
//! class or of any beneath it (`a/rdfs:subClassOf*`): the table leads, however
//! many its rows, and no operator hands on more than the things there are.

#![cfg(feature = "native")]

use fluree_db_api::admin::ReindexOptions;
use fluree_db_api::{
    CommitOpts, Fluree, FlureeBuilder, IndexConfig, QueryExecutionOptions, TxnOpts,
};
use serde_json::Value;

const TOWNS: usize = 100;
const STREETS: usize = 60;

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

/// A ledger of `towns` towns of `streets` things each: two in three a street,
/// a road among them, by the classes beneath it.
async fn towns(dir: &tempfile::TempDir, towns: usize, streets: usize) -> Fluree {
    let fluree = FlureeBuilder::file(dir.path().to_string_lossy().to_string())
        .build()
        .unwrap();
    let ledger = fluree.create_ledger("t:main").await.unwrap();
    let mut ttl = String::from(
        "@prefix ex: <http://example.org/ns/> .
         @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
         ex:Road rdfs:subClassOf ex:Street . ex:Street rdfs:subClassOf ex:Place .
",
    );
    for t in 0..towns {
        for s in 0..streets {
            let class = ["Road", "Street", "Square"][s % 3];
            ttl +=
                &format!("ex:s{t}x{s} a ex:{class} ; ex:name \"Common {s}\" ; ex:city ex:c{t} .\n");
        }
    }
    let config = IndexConfig {
        reindex_min_bytes: usize::MAX,
        reindex_max_bytes: usize::MAX,
    };
    fluree
        .insert_turtle_with_opts(
            ledger,
            &ttl,
            TxnOpts::default(),
            CommitOpts::default(),
            &config,
            None,
        )
        .await
        .unwrap();
    fluree
        .reindex("t:main", ReindexOptions::default())
        .await
        .unwrap();
    fluree
}

/// The most rows an operator of the whole plan handed on.
async fn most_handed_on(fluree: &Fluree, query: &str) -> u64 {
    let db = fluree.db("t:main").await.unwrap();
    let report = fluree
        .explain_analyze(&db, query, QueryExecutionOptions::default())
        .await
        .unwrap();
    let roots = report["analyze"]["roots"].as_array().unwrap();
    roots.iter().map(most_rows).max().unwrap()
}

#[tokio::test(flavor = "current_thread")]
async fn a_table_of_names_and_towns_leads_a_lookup_of_a_class_and_those_beneath_it() {
    let dir = tempfile::tempdir().unwrap();
    let fluree = towns(&dir, TOWNS, STREETS).await;
    let db = fluree.db("t:main").await.unwrap();
    for asked in [0, 3, 60, 300] {
        let pairs: String = (0..asked)
            .map(|i| format!("(ex:c{} \"Common {}\") ", i / STREETS, i % STREETS))
            .collect();
        let query = format!(
            "PREFIX ex: <http://example.org/ns/>
             PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
             SELECT ?city ?name ?of WHERE {{
               VALUES (?city ?name) {{ {pairs} }}
               ?of ex:name ?name ; ex:city ?city ; a/rdfs:subClassOf* ex:Street }}"
        );
        // Two of the three classes are streets.
        let rows = fluree.query(&db, query.as_str()).await.unwrap().row_count();
        assert_eq!(rows, asked / 3 * 2, "{asked} asked");
        let most = most_handed_on(&fluree, &query).await;
        let bound = if asked == 0 { 1 } else { TOWNS * STREETS };
        assert!(most <= bound as u64, "{asked} asked, {most} rows handed on");
    }
}

/// Each name asked as written, or in a language of the country: the spellings
/// are worked out first and looked up, not every street of the town read for
/// every name and its spellings compared last.
#[tokio::test(flavor = "current_thread")]
async fn names_spelled_by_a_union_are_looked_up_not_compared_last() {
    let dir = tempfile::tempdir().unwrap();
    let fluree = towns(&dir, 2, 3000).await;
    let asked = 60;
    let pairs: String = (0..asked)
        .map(|i| format!("(ex:c0 \"Common {i}\") "))
        .collect();
    let query = format!(
        "PREFIX ex: <http://example.org/ns/>
         PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
         SELECT ?city ?said ?of WHERE {{
           VALUES (?city ?said) {{ {pairs} }}
           {{ BIND(?said AS ?called) }} UNION {{ BIND(STRLANG(?said, \"de\") AS ?called) }}
           ?of ex:name ?called ; ex:city ?city ; a/rdfs:subClassOf* ex:Street }}"
    );
    let db = fluree.db("t:main").await.unwrap();
    let rows = fluree.query(&db, query.as_str()).await.unwrap().row_count();
    assert_eq!(rows, asked / 3 * 2);
    let most = most_handed_on(&fluree, &query).await;
    assert!(most <= 6000, "{most} rows handed on");
}

/// Whether a class is beneath another is asked once, however many things are
/// of it.
#[tokio::test(flavor = "current_thread")]
async fn what_a_class_is_beneath_is_read_once_for_all_things_of_it() {
    let dir = tempfile::tempdir().unwrap();
    let fluree = towns(&dir, 1, 3000).await;
    let fuel = async |path: &str, streets: usize| {
        let query = format!(
            "PREFIX ex: <http://example.org/ns/>
             PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
             SELECT ?of FROM <t:main> WHERE {{ ?of ex:city ex:c0 ; a ?kind . {path} }}"
        );
        let result = fluree
            .query_from()
            .sparql(&query)
            .execute_tracked()
            .await
            .unwrap();
        let rows = result.result["results"]["bindings"].as_array().unwrap();
        assert_eq!(rows.len(), streets, "{path}");
        result.fuel.unwrap()
    };
    let without = fuel("", 3000).await;
    for (path, streets) in [
        ("?kind rdfs:subClassOf* ex:Street", 2000),
        ("?kind rdfs:subClassOf+ ?above", 3000),
    ] {
        let with = fuel(path, streets).await;
        assert!(
            with < 1.5 * without,
            "{path}: {with} fuel, {without} without"
        );
    }
}
