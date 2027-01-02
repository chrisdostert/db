//! A question about Things that are known reads those Things, however much the
//! index does not hold yet, and whether it is asked of one graph or of a
//! dataset whose default graph is that one: not a scan opened for each row, nor
//! a property read whole to find the few rows of it that are wanted.

#![cfg(feature = "native")]

#[path = "support/span_capture.rs"]
mod span_capture;
mod support;

use fluree_db_api::{
    set_fast_paths_disabled, DataSetDb, FlureeBuilder, FormatterConfig, GraphDb, QueryInput,
};
use fluree_db_query::analyze::QueryProfile;
use serde_json::Value as JsonValue;
use std::fmt::Write;
use support::{build_and_publish_index, genesis_ledger, MemoryFluree};

const LEDGER: &str = "backlog:main";
/// The towns asked of: more than an estimate takes for few.
const ASKED: usize = 300;
/// The towns the index holds.
const INDEXED: usize = 6_000;
/// A key looked up costs about what this many rows read one after another do:
/// a property is read whole only where that is fewer rows for each key.
const ROWS_PER_KEY: usize = 16;
/// The most scans one question opens: some for each step, never for each row.
const SCANS: usize = 40;

const PREFIXES: &str = "PREFIX ex: <http://example.org/> \
     PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> ";

/// Towns, each fact of them stated by a claim with a source and a time.
fn towns(from: usize, to: usize) -> String {
    let mut data = String::from(
        "@prefix ex: <http://example.org/> . \
         @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n",
    );
    for i in from..to {
        let facts = [
            ("ex:name", format!("\"Town {i}\"")),
            ("ex:country", format!("ex:place{}", i % 50)),
            ("ex:near", format!("ex:place{}", i % 75)),
        ];
        for (k, (p, o)) in facts.iter().enumerate() {
            writeln!(
                data,
                "ex:t{i} a ex:Town ; {p} {o} . ex:c{i}-{k} rdf:reifies <<( ex:t{i} {p} {o} )>> ; \
                 ex:source ex:m{i} ; ex:saidAt {} .",
                i % 9
            )
            .unwrap();
        }
        writeln!(data, "ex:m{i} ex:sentFrom \"a{i}@example.org\" .").unwrap();
    }
    data
}

/// What is asked, its rows, and the most keys a step of it has in hand.
fn questions() -> Vec<(&'static str, String, usize, usize)> {
    let these: String = (0..ASKED).map(|i| format!("ex:t{i} ")).collect();
    let these = format!("VALUES ?town {{ {these} }}");
    vec![
        (
            "who says what of them",
            format!("{these} ?claim rdf:reifies <<( ?town ?p ?o )>> ; ex:source ?from ; ex:saidAt ?at"),
            3 * ASKED,
            3 * ASKED,
        ),
        (
            "a sub-select of the same towns, and claims of a property nothing has",
            format!(
                "{these} {{ SELECT DISTINCT ?claim ?town ?from WHERE {{ {these} \
                 ?claim rdf:reifies <<( ?town ?p ?o )>> ; ex:source ?from }} }} \
                 ?from ex:sentFrom ?mailbox . ?its rdf:reifies <<( ?town ex:email ?mailbox )>>"
            ),
            0,
            3 * ASKED,
        ),
        (
            "those nothing took back",
            format!(
                "{these} ?claim rdf:reifies <<( ?town ?p ?o )>> \
                 FILTER NOT EXISTS {{ ?claim ex:saidAt 0 }} FILTER EXISTS {{ ?claim ex:source ?from }}"
            ),
            3 * (0..ASKED).filter(|i| i % 9 != 0).count(),
            3 * ASKED,
        ),
        (
            "two facts that agree",
            format!("{these} ?town ex:country ?o . ?town ex:near ?o"),
            (0..ASKED).filter(|i| i % 50 == i % 75).count(),
            ASKED,
        ),
    ]
}

/// The rows, sorted, and what each step of the plan gave.
async fn ask(
    fluree: &MemoryFluree,
    view: &GraphDb,
    dataset: bool,
    body: &str,
) -> (Vec<String>, JsonValue) {
    let query = format!("{PREFIXES} SELECT * WHERE {{ {body} }}");
    let input = QueryInput::Sparql(&query);
    let profile = QueryProfile::new();
    let result = if dataset {
        let named = "http://example.org/all";
        let dataset = DataSetDb::new()
            .with_default(view.clone())
            .with_named(named, view.clone());
        profile.scope(fluree.query_dataset(&dataset, input)).await
    } else {
        profile.scope(fluree.query(view, input)).await
    };
    let result = result.unwrap_or_else(|e| panic!("{body}: {e}"));
    let format = FormatterConfig::sparql_json();
    let json = result.format_async_for_view(view, &format).await.unwrap();
    let rows = json["results"]["bindings"].as_array().unwrap();
    let mut rows: Vec<String> = rows.iter().map(JsonValue::to_string).collect();
    rows.sort();
    (rows, profile.report())
}

/// The step of a plan that gave the most rows.
fn widest(node: &JsonValue) -> (u64, String) {
    let own = node["actual"]["rows"].as_u64().unwrap_or(0);
    let own = (own, format!("{} {}", node["op"], node["details"]));
    let steps = node["children"].as_array().into_iter().flatten();
    steps
        .map(widest)
        .fold(own, |a, b| if b.0 > a.0 { b } else { a })
}

/// Restores the process-wide switch, a panic included.
struct FastPaths;
impl Drop for FastPaths {
    fn drop(&mut self) {
        set_fast_paths_disabled(false);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn known_things_are_looked_up_whatever_is_not_indexed() {
    let _restore = FastPaths;
    let fluree = FlureeBuilder::memory().build_memory();
    let ledger = genesis_ledger(&fluree, LEDGER).await;
    fluree
        .insert_turtle(ledger, &towns(0, INDEXED))
        .await
        .unwrap();
    build_and_publish_index(&fluree, LEDGER).await;

    let mut faults = Vec::new();
    let mut at = INDEXED;
    for more in [0, 10, 4_000] {
        if more > 0 {
            let ledger = fluree.ledger(LEDGER).await.unwrap();
            fluree
                .insert_turtle(ledger, &towns(at, at + more))
                .await
                .unwrap();
            at += more;
        }
        let view = fluree.db(LEDGER).await.unwrap();
        for (what, body, count, keys) in questions() {
            set_fast_paths_disabled(true);
            let (plain, _) = ask(&fluree, &view, false, &body).await;
            set_fast_paths_disabled(false);
            assert_eq!(plain.len(), count, "{what}, {more} unindexed");
            for dataset in [false, true] {
                let (spans, tracing) = span_capture::init_test_tracing();
                let (rows, plan) = ask(&fluree, &view, dataset, &body).await;
                drop(tracing);
                let asked = format!("{what}, {more} unindexed, dataset: {dataset}");
                assert_eq!(rows, plain, "{asked}");
                let roots = plan["roots"].as_array().unwrap();
                let (most, step) = roots.iter().map(widest).max().unwrap();
                if most > (ROWS_PER_KEY * keys) as u64 {
                    faults.push(format!("{asked}: {most} rows from {step}"));
                }
                let scans = spans.find_spans("overlay_translate").len();
                if scans > SCANS {
                    faults.push(format!("{asked}: {scans} scans"));
                }
            }
        }
    }
    assert!(faults.is_empty(), "{}", faults.join("\n"));
}
