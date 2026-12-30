//! Things looked up by a table of their names and towns, and checked to be of a
//! class or of any beneath it (`a/rdfs:subClassOf*`): the table leads, however
//! many its rows, and no operator hands on more than the things there are.

#![cfg(feature = "native")]

use fluree_db_api::admin::ReindexOptions;
use fluree_db_api::{CommitOpts, FlureeBuilder, IndexConfig, QueryExecutionOptions, TxnOpts};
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

#[tokio::test(flavor = "current_thread")]
async fn a_table_of_names_and_towns_leads_a_lookup_of_a_class_and_those_beneath_it() {
    let dir = tempfile::tempdir().unwrap();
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
    for t in 0..TOWNS {
        for s in 0..STREETS {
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
        let report = fluree
            .explain_analyze(&db, query.as_str(), QueryExecutionOptions::default())
            .await
            .unwrap();
        let most = report["analyze"]["roots"]
            .as_array()
            .unwrap()
            .iter()
            .map(most_rows)
            .max()
            .unwrap();
        let bound = if asked == 0 { 1 } else { TOWNS * STREETS };
        assert!(
            most <= bound as u64,
            "{asked} asked, {most} rows handed on: {report:#}"
        );
    }
}
