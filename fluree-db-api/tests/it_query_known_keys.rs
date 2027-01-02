//! A filter that names IRIs drives lookups as a `VALUES` table does
//! (`fluree_db_query::known_keys`), and answers as the filter it was.

#![cfg(feature = "native")]

use crate::support::{build_and_publish_index, genesis_ledger, normalize_rows, MemoryFluree};
use fluree_db_api::{FlureeBuilder, GraphDb, QueryInput};
use fluree_db_query::analyze::QueryProfile;
use serde_json::{json, Value as JsonValue};

const LEDGER: &str = "known-keys:main";
/// People, each with a name, a city, and a link of one of forty kinds.
const PEOPLE: usize = 2_000;
/// The most rows one step of a plan led by a few keys gives here.
const FEW: u64 = 200;

async fn seed(fluree: &MemoryFluree) {
    let mut graph = vec![
        json!({"@id": "ex:text", "ex:says": "http://example.org/c1", "ex:city": "ex:c1"}),
        json!({"@id": "ex:homeless", "ex:name": "P0"}),
    ];
    for i in 0..PEOPLE {
        let mut person = json!({
            "@id": format!("ex:p{i}"),
            "@type": "ex:Person",
            "ex:name": format!("P{i}"),
            "ex:city": {"@id": format!("ex:c{}", i % 100)},
        });
        person[format!("ex:link{}", i % 40)] = json!({"@id": format!("ex:p{}", (i + 1) % PEOPLE)});
        graph.push(person);
    }
    let ledger = genesis_ledger(fluree, LEDGER).await;
    let graph = json!({"@context": {"ex": "http://example.org/"}, "@graph": graph});
    fluree.insert(ledger, &graph).await.expect("seed");
}

async fn rows(fluree: &MemoryFluree, view: &GraphDb, body: &str) -> (Vec<JsonValue>, JsonValue) {
    let query = format!("PREFIX ex: <http://example.org/> SELECT ?s ?p ?o ?n WHERE {{ {body} }}");
    let profile = QueryProfile::new();
    let result = profile
        .scope(fluree.query(view, QueryInput::Sparql(&query)))
        .await
        .unwrap_or_else(|e| panic!("{body}: {e}"));
    let rows = normalize_rows(&result.to_jsonld(&view.snapshot).expect("rows"));
    (rows, profile.report())
}

/// The most rows any step of the plan gave.
fn widest(report: &JsonValue) -> u64 {
    fn of(node: &JsonValue) -> u64 {
        let own = node["actual"]["rows"].as_u64().unwrap_or(0);
        let children = node["children"].as_array().into_iter().flatten();
        children.map(of).fold(own, u64::max)
    }
    report["roots"]
        .as_array()
        .expect("roots")
        .iter()
        .map(of)
        .max()
        .unwrap_or(0)
}

#[tokio::test(flavor = "multi_thread")]
async fn a_filter_naming_iris_reads_only_their_rows_and_answers_the_same() {
    let fluree = FlureeBuilder::memory().build_memory();
    seed(&fluree).await;
    build_and_publish_index(&fluree, LEDGER).await;
    let view = fluree.db(LEDGER).await.expect("view");

    let mut wide = Vec::new();
    // `(before, test, after, rows, led)`: the group around a filter's test,
    // how many rows it answers, and whether the keys lead its plan.
    for (before, test, after, count, led) in [
        // The object, the subject and the predicate of a lone pattern.
        ("?s ex:city ?o", "?o IN (ex:c1, ex:c2)", "", 40, true),
        ("?s ex:city ?o", "?s IN (ex:p1, ex:p2)", "", 2, true),
        ("?s ?p ?o", "?p IN (ex:link1, ex:link2)", "", 100, true),
        // A set of things and a set of links: neither is read whole.
        (
            "VALUES ?o { ex:p1 ex:p2 ex:p3 } ?s ?p ?o",
            "?p IN (ex:link0, ex:link1, ex:link9)",
            "",
            2,
            true,
        ),
        // The ways to say it, a key named twice, and one nothing has.
        ("?s ex:city ?o", "?o = ex:c1", "", 20, true),
        ("?s ex:city ?o", "ex:c1 = ?o", "", 20, true),
        ("?s ex:city ?o", "sameTerm(?o, ex:c1)", "", 20, true),
        (
            "?s ex:city ?o",
            "?o = ex:c1 || ?o IN (ex:c2, ex:c1)",
            "",
            40,
            true,
        ),
        (
            "?s ex:city ?o",
            "?o IN (ex:c1, ex:c1, <urn:none:x>)",
            "",
            20,
            true,
        ),
        // The rest of a filter stays one.
        (
            "?s ex:city ?o ; ex:name ?n",
            "?o = ex:c1 && ?n != 'P1'",
            "",
            19,
            true,
        ),
        (
            "?s ex:city ?o",
            "?o IN (ex:c1, ex:c2) && ?o IN (ex:c2, ex:c3)",
            "",
            20,
            true,
        ),
        // What follows sees the same variables.
        (
            "?s ex:city ?o",
            "?o = ex:c1",
            "OPTIONAL { ?s ex:link1 ?n }",
            20,
            true,
        ),
        (
            "?s ex:city ?o",
            "?o = ex:c1",
            "MINUS { ?s ex:link1 ?n }",
            10,
            true,
        ),
        (
            "?s ex:city ?o MINUS { ?x ex:city ?o }",
            "?o = ex:c1",
            "",
            0,
            false,
        ),
        // Bound in every branch of a union, and by a sub-select.
        (
            "{ ?s ex:city ?o } UNION { ?s ex:link1 ?o }",
            "?o IN (ex:c1, ex:p2)",
            "",
            21,
            true,
        ),
        (
            "{ SELECT ?s ?o { ?s ex:city ?o } }",
            "?o = ex:c1",
            "",
            20,
            false,
        ),
        // Not bound in every row: a table would fill these in.
        (
            "?s ex:name ?n OPTIONAL { ?s ex:link1 ?o }",
            "?o = ex:p2",
            "",
            1,
            false,
        ),
        (
            "?s ex:name ?n OPTIONAL { ?s ex:city ?o }",
            "?o = ex:c1",
            "",
            20,
            false,
        ),
        (
            "{ ?s ex:name ?n } UNION { ?s ex:city ?o }",
            "?o = ex:c1",
            "",
            20,
            false,
        ),
        ("?s ex:name ?n", "?o = ex:c1", "", 0, false),
        // A text that spells a key is not one, nor is a list with a text.
        ("?s ex:says ?o", "?o = ex:c1", "", 0, true),
        ("?s ex:name ?o", "?o IN (ex:c1, 'P1')", "", 1, false),
        (
            "?s ex:city ?o",
            "?o NOT IN (ex:c1) && ?o = ex:c1",
            "",
            0,
            true,
        ),
    ] {
        let (answer, plan) =
            rows(&fluree, &view, &format!("{before} FILTER({test}) {after}")).await;
        // `!(!(…))` passes the same rows and is not read for its keys.
        let (kept, _) = rows(
            &fluree,
            &view,
            &format!("{before} FILTER(!(!({test}))) {after}"),
        )
        .await;
        assert_eq!(answer, kept, "{before} | {test} | {after}");
        assert_eq!(answer.len(), count, "{before} | {test} | {after}");
        let widest = widest(&plan);
        if led && widest > FEW {
            wide.push(format!("{before} | {test} | {after}: {widest} rows"));
        }
    }
    assert!(
        wide.is_empty(),
        "read more than the keys' rows:\n{}",
        wide.join("\n")
    );
}

/// Things that are known lead to their classes and to what is on the map of
/// them, however many they are: never everything of any of those classes first.
#[tokio::test(flavor = "multi_thread")]
async fn known_things_lead_a_walk_to_their_classes() {
    let fluree = FlureeBuilder::memory().build_memory();
    let context = json!({
        "ex": "http://example.org/",
        "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    });
    let wkt = |text: String| json!({"@value": text, "@type": "http://www.opengis.net/ont/geosparql#wktLiteral"});
    let mut graph: Vec<JsonValue> = (0..5)
        .map(|k| json!({"@id": format!("ex:Kind{k}"), "rdfs:subClassOf": {"@id": "ex:City"}}))
        .collect();
    for i in 0..PEOPLE {
        let (x, y) = ((i % 50) as f64, (i / 50) as f64);
        let (e, n) = (x + 0.5, y + 0.5);
        graph.push(json!({
            "@id": format!("ex:p{i}"),
            "@type": format!("ex:Kind{}", i % 5),
            "ex:boundary": wkt(format!("POLYGON(({x} {y}, {e} {y}, {e} {n}, {x} {n}, {x} {y}))")),
        }));
        graph.push(json!({
            "@id": format!("ex:a{i}"),
            "@type": if i % 2 == 0 { "ex:Airport" } else { "ex:Harbor" },
            "ex:location": wkt(format!("POINT({} {})", x + 0.25, y + 0.25)),
        }));
    }
    graph.extend((0..50).map(|i| {
        json!({
            "@id": format!("ex:county{i}"),
            "@type": "ex:County",
            "ex:boundary": wkt("POLYGON((-1 -1, 51 -1, 51 51, -1 51, -1 -1))".into()),
        })
    }));
    let ledger = genesis_ledger(&fluree, LEDGER).await;
    let graph = json!({"@context": context, "@graph": graph});
    fluree.insert(ledger, &graph).await.expect("seed");
    build_and_publish_index(&fluree, LEDGER).await;
    let view = fluree.db(LEDGER).await.expect("view");

    let walk = "?kind <http://www.w3.org/2000/01/rdf-schema#subClassOf>* ex:City .";
    let written = "FILTER(?kind IN (ex:Kind0, ex:Kind1, ex:Kind2, ex:Kind3, ex:Kind4))";
    for classes in [walk, written] {
        // Fewer and more Things than the hundred a walk is guessed to find.
        for known in [50, 150] {
            around(&fluree, &view, ("p", known), classes, known).await;
        }
        // No county is of them: none is looked up on the map.
        around(&fluree, &view, ("county", 50), classes, 0).await;
    }
}

/// Ask what is within the first `known` Things so named that are of `classes`:
/// `found` Things, and no step of the plan gives many more rows than that.
async fn around(
    fluree: &MemoryFluree,
    view: &GraphDb,
    (name, known): (&str, usize),
    classes: &str,
    found: usize,
) {
    let things: Vec<String> = (0..known).map(|i| format!("ex:{name}{i}")).collect();
    let body = format!(
        "VALUES ?o {{ {} }} ?s a ?its . VALUES ?its {{ ex:Airport ex:Harbor }} ?s ex:location ?here . \
         {classes} ?o a ?kind . ?o ex:boundary ?line . \
         FILTER(<http://www.opengis.net/def/function/geosparql/sfContains>(?line, ?here))",
        things.join(" ")
    );
    let (answer, plan) = rows(fluree, view, &body).await;
    assert_eq!(answer.len(), found, "{body}");
    let widest = widest(&plan);
    assert!(widest <= 2 * FEW, "{known} {name}: {widest} rows\n{plan:#}");
}
