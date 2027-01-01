//! What is said of the things a sub-select finds: joined by those things, as
//! of things written out, and never each of them paired with all that is said.

#![cfg(feature = "native")]

use fluree_db_api::{
    CommitOpts, Fluree, FlureeBuilder, IndexConfig, QueryExecutionOptions, TxnOpts,
};
use serde_json::Value;

const THINGS: usize = 300;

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

/// A ledger of things, each with a name, a claim of that name, and a note.
async fn claimed() -> Fluree {
    let fluree = FlureeBuilder::memory().build_memory();
    let ledger = fluree.create_ledger("t:main").await.unwrap();
    let mut ttl = String::from(
        "@prefix ex: <http://example.org/ns/> .
         @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n",
    );
    for i in 0..THINGS {
        ttl += &format!(
            "ex:t{i} ex:name \"n{i}\" ; ex:of ex:who .
             ex:r{i} rdf:reifies <<( ex:t{i} ex:name \"n{i}\" )>> ; ex:by ex:source .
             ex:n{i} ex:about ex:t{i} ; ex:says \"s{i}\" .\n"
        );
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
    fluree
}

fn named(what: &str, n: usize) -> String {
    (0..n).map(|i| format!("ex:{what}{i} ")).collect()
}

/// `n` things, found three ways at once.
fn found(n: usize) -> String {
    format!(
        "{{ SELECT DISTINCT ?this WHERE {{
              {{ VALUES ?by {{ {} }} ?by rdf:reifies <<( ?this ?p ?o )>> }} UNION
              {{ VALUES ?who {{ {} }} ?this ?link ?who }} UNION
              {{ VALUES ?this {{ {} }} }} }} }}",
        named("r", n),
        if n == THINGS { "ex:who" } else { "ex:nobody" },
        named("t", n)
    )
}

/// The rows of `query`, and the most an operator of it handed on.
async fn asked(fluree: &Fluree, query: &str) -> (usize, u64) {
    let query = format!(
        "PREFIX ex: <http://example.org/ns/>
         PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
         {query}"
    );
    let db = fluree.db("t:main").await.unwrap();
    let rows = fluree.query(&db, query.as_str()).await.unwrap().row_count();
    let report = fluree
        .explain_analyze(&db, query.as_str(), QueryExecutionOptions::default())
        .await
        .unwrap();
    let roots = report["analyze"]["roots"].as_array().unwrap();
    (rows, roots.iter().map(most_rows).max().unwrap())
}

#[tokio::test(flavor = "current_thread")]
async fn what_is_said_of_found_things_is_joined_by_them() {
    let fluree = claimed().await;
    for n in [5, THINGS] {
        let found = found(n);
        for (what, query) in [
            (
                "claims",
                format!("SELECT * WHERE {{ {found} ?r rdf:reifies <<( ?this ?p ?o )>> }}"),
            ),
            (
                "claims, grouped",
                format!(
                    "SELECT ?this ?p ?o (COUNT(DISTINCT ?source) AS ?say) WHERE {{
                       {found} ?r rdf:reifies <<( ?this ?p ?o )>>
                       OPTIONAL {{ ?r ex:ended ?end }} OPTIONAL {{ ?r ex:by ?source }} }}
                     GROUP BY ?this ?p ?o"
                ),
            ),
            (
                "claims in hand",
                format!(
                    "SELECT * WHERE {{ VALUES ?r {{ {} }} {found}
                       ?r rdf:reifies <<( ?this ?p ?o )>> }}",
                    named("r", n)
                ),
            ),
            (
                "notes",
                format!("SELECT * WHERE {{ {found} ?note ex:says ?text ; ex:about ?this }}"),
            ),
        ] {
            let (rows, most) = asked(&fluree, &query).await;
            assert_eq!(rows, n, "{what} of {n}");
            // Each is found three times over before they are made distinct.
            assert!(most <= 3 * n as u64, "{what} of {n}: {most} rows handed on");
        }
    }
}
