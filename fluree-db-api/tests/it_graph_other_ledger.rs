//! `GRAPH <g> { … }` over another ledger's graph answers what that ledger
//! answers alone, and reads its index as that ledger's own queries do.
//!
//! The query is lowered in the default graph's names, and both ledgers give
//! their own prefix the same namespace code: a name that crosses unrespelled,
//! in either direction, reads as a well-formed name of the wrong thing.

use crate::support::{build_and_publish_index, genesis_ledger, MemoryFluree};
use fluree_db_api::{DataSetDb, DatasetSpec, FlureeBuilder, GraphSource};
use serde_json::{json, Value as JsonValue};

const OWN: &str = "http://own.example/";
const WORLD: &str = "http://world.example/";
const PREFIXES: &str = "PREFIX o: <http://own.example/> PREFIX w: <http://world.example/>
    PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
    PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>";

/// Each reads the other ledger alone, whatever seeds it.
const SHAPES: &[&str] = &[
    "?s ?p ?o",
    "?s a w:City ; w:name ?n",
    "?s w:in w:land1 ; w:name ?n",
    "?s w:in ?l . ?l w:name ?n",
    "?s w:in ?l FILTER(?l = w:land1)",
    "?s w:in ?l FILTER(?l != w:land1)",
    "?s w:in ?l FILTER(?l IN (w:land1, w:land9, o:mine))",
    "?s w:in ?l FILTER(sameTerm(?l, w:land2))",
    "?s ?p w:land1",
    "?s w:size ?z FILTER(?z = \"3\"^^w:km)",
    "?s w:size \"3\"^^w:km",
    "?s w:size ?z BIND(DATATYPE(?z) AS ?d)",
    "?s w:name ?n OPTIONAL { ?s w:in ?l . ?l w:name ?ln }",
    "?s w:name ?n OPTIONAL { ?s w:in ?l FILTER(?l = w:land1) }",
    "{ ?s w:in w:land1 } UNION { ?s w:in w:land2 }",
    "?s a w:City MINUS { ?s w:in w:land1 }",
    "?s a w:City FILTER EXISTS { ?s w:in w:land1 }",
    "?s a w:City FILTER(?s = w:city1 || NOT EXISTS { ?s w:in w:land1 })",
    "?s w:in+ ?l",
    "?s w:in/w:in ?l",
    "?s (w:in|w:near)* w:earth",
    "w:city1 w:in+ ?l",
    "VALUES ?s { w:city1 w:city4 o:mine } ?s w:name ?n",
    "VALUES (?s ?k) { (w:city1 w:land1) (UNDEF w:land2) } ?s w:in ?k",
    "?s w:name ?n BIND(IRI(CONCAT(STR(?s), \"x\")) AS ?x) FILTER(STRSTARTS(STR(?s), \"http://world.example/\"))",
    "BIND(w:city2 AS ?s) ?s w:in ?l",
    "BIND(w:city2 AS ?s) OPTIONAL { ?s w:in ?l . ?l w:name ?ln }",
    "BIND(w:land1 AS ?k) ?s w:in ?l FILTER(?l = ?k)",
    "?s w:in ?l BIND(w:land1 AS ?k) FILTER(sameTerm(?l, ?k))",
    "?s w:in ?l BIND(w:land1 AS ?l2) MINUS { ?l2 w:in w:earth . ?s w:in ?l2 }",
    "w:city1 w:in+ ?l OPTIONAL { ?l w:name ?n }",
    "w:city1 w:in+ ?l . ?s w:in ?l",
    "?s w:in ?l . w:city1 w:in+ ?l2 FILTER(?l = ?l2)",
    "?s w:in+ ?l MINUS { ?s w:in ?l }",
    "{ SELECT ?l (COUNT(?s) AS ?c) WHERE { ?s w:in ?l } GROUP BY ?l HAVING(?l != w:land1) }",
    "{ SELECT ?s ?z WHERE { ?s w:rank ?z } ORDER BY DESC(?z) LIMIT 3 }",
    "{ SELECT DISTINCT ?l WHERE { ?s w:in ?l } }",
    "?r rdf:reifies <<( ?s w:in ?l )>> ; w:source ?w",
    "?r rdf:reifies <<( w:city1 w:in ?l )>>",
    "?r rdf:reifies ?t",
    "?r rdf:reifies <<( ?s w:in ?l )>> . ?l w:name ?n",
    "?r rdf:reifies <<( ?s w:in ?l )>> OPTIONAL { ?s w:near ?m . ?m w:in ?l }",
    "?r rdf:reifies ?t . ?r2 rdf:reifies ?t FILTER(?r = ?r2)",
    "?r rdf:reifies ?t BIND(SUBJECT(?t) AS ?s) OPTIONAL { ?s w:near ?m . ?m w:name ?n }",
    "{ SELECT ?l (SAMPLE(?s) AS ?one) WHERE { ?s w:in ?l FILTER(?s = w:city1) } GROUP BY ?l } OPTIONAL { ?one w:name ?n }",
    "?s w:size ?z OPTIONAL { ?s w:size ?z ; w:rank ?k }",
];

async fn insert(fluree: &MemoryFluree, ledger: &str, data: &str) {
    let sparql = format!("{PREFIXES} INSERT DATA {{ {data} }}");
    let ast = fluree_db_sparql::parse_sparql(&sparql).ast.expect("SPARQL");
    let ledger = fluree.ledger(ledger).await.expect("ledger");
    let mut names = fluree_db_transact::NamespaceRegistry::from_db(&ledger.snapshot);
    let txn = fluree_db_transact::lower_sparql_update_ast(&ast, &mut names, Default::default())
        .expect("lower");
    let staged = fluree.stage_owned(ledger).txn(txn);
    staged.execute().await.expect("insert");
}

fn city(i: usize) -> String {
    let land = i % 3;
    format!(
        "w:city{i} a w:City ; w:name \"City {i}\" ; w:in w:land{land} ; w:rank {i} ;
           w:size \"{i}\"^^w:km ; w:near w:city{} .
         w:r{i} rdf:reifies <<( w:city{i} w:in w:land{land} )>> ; w:source \"list {i}\" .",
        (i + 1) % 40
    )
}

async fn seeded(indexed: bool) -> (MemoryFluree, String, String) {
    let fluree = FlureeBuilder::memory().build_memory();
    let (own, world) = ("other/own:main", "other/world:main");
    genesis_ledger(&fluree, own).await;
    genesis_ledger(&fluree, world).await;
    insert(
        &fluree,
        own,
        "o:mine o:name \"Mine\" ; o:lives <http://world.example/city1> .
        o:yours o:name \"Yours\" ; o:lives <http://world.example/city5> . o:lost o:name \"Lost\" .",
    )
    .await;
    let lands: String = (0..3)
        .map(|i| format!("w:land{i} a w:Land ; w:name \"Land {i}\"@en ; w:in w:earth .\n"))
        .collect();
    let cities: String = (0..30).map(city).collect();
    insert(&fluree, world, &format!("{lands}{cities}")).await;
    if indexed {
        build_and_publish_index(&fluree, own).await;
        build_and_publish_index(&fluree, world).await;
    }
    // Said since the index.
    insert(&fluree, world, &(30..40).map(city).collect::<String>()).await;
    (fluree, own.to_string(), world.to_string())
}

async fn dataset(fluree: &MemoryFluree, default: &str, named: Option<&str>) -> DataSetDb {
    let mut spec = DatasetSpec::new().with_default(GraphSource::parse(default).unwrap());
    if let Some(named) = named {
        spec = spec.with_named(GraphSource::parse(named).unwrap());
    }
    fluree.build_dataset_view(&spec).await.expect("dataset")
}

async fn rows(fluree: &MemoryFluree, dataset: &DataSetDb, body: &str) -> Vec<String> {
    let q = format!("{PREFIXES} SELECT * WHERE {{ {body} }}");
    let result = fluree
        .query_dataset(dataset, &q)
        .await
        .unwrap_or_else(|e| panic!("{e}\n{q}"));
    let json = result
        .to_sparql_json(dataset.primary().unwrap().snapshot.as_ref())
        .unwrap_or_else(|e| panic!("{e}\n{q}"));
    let mut rows: Vec<String> = json["results"]["bindings"]
        .as_array()
        .expect("bindings")
        .iter()
        .map(JsonValue::to_string)
        .collect();
    rows.sort();
    rows
}

#[tokio::test]
async fn another_ledgers_graph_answers_as_that_ledger_does() {
    for indexed in [true, false] {
        let (fluree, own, world) = seeded(indexed).await;
        let alone = dataset(&fluree, &world, None).await;
        let both = dataset(&fluree, &own, Some(&world)).await;
        for shape in SHAPES {
            let expected = rows(&fluree, &alone, shape).await;
            assert!(!expected.is_empty(), "{shape} tells nothing");
            let got = rows(&fluree, &both, &format!("GRAPH <{world}> {{ {shape} }}")).await;
            assert_eq!(got, expected, "indexed {indexed}: {shape}");
            let got = rows(
                &fluree,
                &both,
                &format!("GRAPH ?g {{ {shape} }} FILTER(isIRI(?g))"),
            )
            .await;
            assert_eq!(got.len(), expected.len(), "indexed {indexed}, ?g: {shape}");
        }
    }
}

/// A named graph of another ledger beside it changes nothing a default graph
/// answers: a name is one term however it was bound.
#[tokio::test]
async fn a_default_graph_answers_the_same_beside_another_ledger() {
    for indexed in [true, false] {
        let (fluree, own, world) = seeded(indexed).await;
        let alone = dataset(&fluree, &world, None).await;
        let beside = dataset(&fluree, &world, Some(&own)).await;
        for shape in SHAPES {
            let expected = rows(&fluree, &alone, shape).await;
            let got = rows(&fluree, &beside, shape).await;
            assert_eq!(got, expected, "indexed {indexed}: {shape}");
        }
    }
}

/// Names enter the block from the default graph and leave it for a join
/// outside, a row at a time or many.
#[tokio::test]
async fn names_cross_into_the_other_ledger_and_back() {
    for indexed in [true, false] {
        let (fluree, own, world) = seeded(indexed).await;
        let both = dataset(&fluree, &own, Some(&world)).await;
        let named = |rows: Vec<String>| -> Vec<(String, String)> {
            rows.iter()
                .map(|row| {
                    let row: JsonValue = serde_json::from_str(row).unwrap();
                    let value = |v: &str| row[v]["value"].as_str().unwrap_or("").to_string();
                    (value("who"), value("n"))
                })
                .collect()
        };
        let lives = [
            (format!("{OWN}mine"), "City 1".to_string()),
            (format!("{OWN}yours"), "City 5".to_string()),
        ];
        for body in [
            format!("?who o:lives ?c GRAPH <{world}> {{ ?c w:name ?n }}"),
            format!("GRAPH <{world}> {{ ?c w:name ?n }} ?who o:lives ?c"),
            format!("?who o:lives ?c {{ {{ ?c o:name ?n }} UNION {{ GRAPH <{world}> {{ ?c w:name ?n }} }} }}"),
            format!("?who o:lives ?c GRAPH <{world}> {{ ?d w:name ?n FILTER(?c = ?d) }}"),
            format!("?own o:name ?name BIND(?own AS ?who) ?who o:lives ?c OPTIONAL {{ ?who o:lives ?c GRAPH <{world}> {{ ?c w:name ?n }} }}"),
            // `?none` is bound by nothing: no reason to compute `?c` after what reads it.
            format!("?who o:lives ?in BIND(IF(ISIRI(?in), ?in, ?none) AS ?key) BIND(IRI(STR(?key)) AS ?c) OPTIONAL {{ GRAPH <{world}> {{ ?c w:name ?n }} }}"),
            format!("{{ BIND(o:mine AS ?who) }} UNION {{ BIND(IRI(\"{OWN}yours\") AS ?who) }} OPTIONAL {{ ?who o:lives ?c . GRAPH <{world}> {{ ?c w:name ?n }} }}"),
            format!("?who (o:lives|o:none)+ ?c OPTIONAL {{ ?who o:lives ?c GRAPH <{world}> {{ ?c w:name ?n }} }}"),
        ] {
            assert_eq!(named(rows(&fluree, &both, &body).await), lives, "{body}");
        }
        let mut all = named(
            rows(
                &fluree,
                &both,
                &format!("?who o:name ?own OPTIONAL {{ ?who o:lives ?c GRAPH <{world}> {{ ?c w:name ?n }} }}"),
            )
            .await,
        );
        all.sort();
        assert_eq!(all.len(), 3);
        assert_eq!(all[0], (format!("{OWN}lost"), String::new()));

        // Two branches over many rows keep each row's own answers.
        let values: String = (0..40).map(|i| format!("<{WORLD}city{i}> ")).collect();
        let got = rows(
            &fluree,
            &both,
            &format!(
                "VALUES ?s {{ {values} }} {{ {{ ?s o:name ?n }} UNION
                 {{ GRAPH <{world}> {{ ?s w:name ?n ; w:rank ?r }} }} }}"
            ),
        )
        .await;
        assert_eq!(got.len(), 40);
        for row in got {
            let row: JsonValue = serde_json::from_str(&row).unwrap();
            let rank = row["r"]["value"].as_str().unwrap();
            assert_eq!(row["s"]["value"], json!(format!("{WORLD}city{rank}")));
            assert_eq!(row["n"]["value"], json!(format!("City {rank}")));
        }
    }
}

/// The most rows an operator of a plan handed on, and how many of its joins
/// read a batch of rows at a time, not one by one.
async fn cost(fluree: &MemoryFluree, dataset: &DataSetDb, q: &str) -> (u64, usize) {
    fn walk(node: &JsonValue, cost: &mut (u64, usize)) {
        cost.0 = cost.0.max(node["actual"]["rows"].as_u64().unwrap_or(0));
        let paths = node["fast-paths"].as_array().into_iter().flatten();
        cost.1 += paths.filter(|p| p["site"] == "nested-loop-batched").count();
        for child in node["children"].as_array().into_iter().flatten() {
            walk(child, cost);
        }
    }
    let profile = fluree_db_query::analyze::QueryProfile::new();
    profile
        .scope(fluree.query_dataset(dataset, q))
        .await
        .expect("query");
    let mut cost = (0, 0);
    for root in profile.report()["roots"].as_array().unwrap() {
        walk(root, &mut cost);
    }
    cost
}

/// A block over a graph is planned and read as its ledger does alone: from
/// that ledger's statistics, in its names, those the query's own ledger has no
/// prefix for among them, and a batch of rows at a time over what was said
/// since its index. So is a block over the query's own ledger.
#[tokio::test]
async fn another_ledgers_graph_is_read_the_way_that_ledger_reads_it() {
    let fluree = FlureeBuilder::memory().build_memory();
    let (own, world) = ("plans/own:main", "plans/world:main");
    genesis_ledger(&fluree, own).await;
    genesis_ledger(&fluree, world).await;
    insert(&fluree, own, "o:mine o:name \"Mine\" .").await;
    let fields: String = (0..400)
        .map(|i| {
            let role = if i % 40 == 0 {
                "w:role w:label ;"
            } else {
                ""
            };
            format!("w:kind{} a w:Kind ; w:field w:f{i} . w:f{i} {role} w:path w:p{i} ; w:order {i} .\n", i % 20)
        })
        .collect();
    insert(&fluree, world, &fields).await;
    build_and_publish_index(&fluree, own).await;
    build_and_publish_index(&fluree, world).await;
    let since = "w:f0 w:order 400 . w:kind0 w:field w:f400 . w:f400 w:path w:p400 .";
    insert(&fluree, world, since).await;
    let alone = dataset(&fluree, world, None).await;
    let others = dataset(&fluree, own, Some(world)).await;
    let itself = dataset(&fluree, world, Some(world)).await;
    for body in [
        "?k w:field ?f . ?f w:path ?p ; w:role ?r",
        "?f w:path ?p . ?k w:field ?f . ?f w:role ?r OPTIONAL { ?f w:order ?o }",
        "VALUES ?c { w:Kind w:None } ?k a ?c ; w:field ?f . ?f w:path ?p ; w:role ?r",
    ] {
        let select = format!("{PREFIXES} SELECT ?k ?f ?p ?r WHERE");
        let expected = cost(&fluree, &alone, &format!("{select} {{ {body} }}")).await;
        let q = format!("{select} {{ GRAPH <{world}> {{ {body} }} }}");
        assert!(expected.1 > 0, "{body}");
        for beside in [&others, &itself] {
            assert_eq!(cost(&fluree, beside, &q).await, expected, "{body}");
            assert_eq!(
                rows(&fluree, beside, &format!("GRAPH <{world}> {{ {body} }}")).await,
                rows(&fluree, &alone, body).await,
                "{body}"
            );
        }
    }
}

/// Of another ledger's graph, what a list of names leads to is looked up by
/// them, an OPTIONAL in the block or none: it reads as much of four hundred
/// cities as of forty.
#[tokio::test]
async fn a_list_is_looked_up_in_another_ledgers_graph_beside_an_optional() {
    const LISTED: &str = "VALUES ?s { w:city1 w:city4 w:city7 o:mine }";
    const BLOCKS: &[&str] = &[
        "?s a ?c OPTIONAL { ?s ?p ?o FILTER(?p != rdf:type) }",
        "?s a ?c FILTER(isIRI(?s)) OPTIONAL { ?s w:in ?l OPTIONAL { ?l w:name ?n } }",
    ];
    let mut read = vec![vec![]; BLOCKS.len()];
    for cities in [40, 400] {
        let fluree = FlureeBuilder::memory().build_memory();
        let (own, world) = ("other/own:main", "other/world:main");
        genesis_ledger(&fluree, own).await;
        genesis_ledger(&fluree, world).await;
        insert(&fluree, own, "o:mine o:name \"Mine\" .").await;
        insert(&fluree, world, "w:land1 w:name \"Land 1\" .").await;
        insert(&fluree, world, &(0..cities).map(city).collect::<String>()).await;
        build_and_publish_index(&fluree, own).await;
        build_and_publish_index(&fluree, world).await;
        let both = dataset(&fluree, own, Some(world)).await;
        for (i, block) in BLOCKS.iter().enumerate() {
            let graph = format!("GRAPH <{world}> {{ {block} }}");
            let within = format!("GRAPH <{world}> {{ {LISTED} {block} }}");
            let expected = rows(&fluree, &both, &within).await;
            assert!(!expected.is_empty(), "{block} tells nothing");
            for listed in [format!("{LISTED} {graph}"), format!("{graph} {LISTED}")] {
                assert_eq!(rows(&fluree, &both, &listed).await, expected, "{listed}");
                let q = format!("{PREFIXES} SELECT * WHERE {{ {listed} }}");
                let tracked = both.query(&fluree).sparql(&q).execute_tracked().await;
                read[i].push(tracked.expect("tracked").fuel.expect("fuel"));
            }
        }
    }
    for (block, fuel) in BLOCKS.iter().zip(read) {
        // Written before the block and after it, of forty and of four hundred.
        assert!(
            fuel[2] < fuel[0] * 1.5 && fuel[3] < fuel[1] * 1.5,
            "{block}: {fuel:?}"
        );
    }
}
