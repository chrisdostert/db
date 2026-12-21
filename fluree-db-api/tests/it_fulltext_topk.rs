//! The top-k fulltext fast path against the generic pipeline: the same
//! answers, from an index with novelty over it (strings it added, strings it
//! retracted, a value it replaced), for words, prefixes and languages; and
//! the fast path is what served them.
//!
//! Own test binary: it toggles the process-global fast-path kill switch and
//! captures the fast path's event.

mod support;

use fluree_db_api::{FlureeBuilder, ReindexOptions};
use serde_json::json;

/// The event the fast path logs each time it answers.
const SERVED: &str = "fulltext top-k served";

/// `(subject, score)` rows of a ranked fulltext query.
async fn rows(
    fluree: &support::MemoryFluree,
    ledger: &support::MemoryLedger,
    sparql: &str,
) -> Vec<(String, f64)> {
    let result = support::query_sparql(fluree, ledger, sparql)
        .await
        .unwrap_or_else(|e| panic!("{sparql}: {e}"));
    let rows = result.to_jsonld(&ledger.snapshot).expect("jsonld");
    rows.as_array()
        .expect("rows")
        .iter()
        .map(|r| {
            let r = r.as_array().expect("row");
            (
                r[0].as_str().expect("subject").to_string(),
                r[1].as_f64().expect("score"),
            )
        })
        .collect()
}

/// Two rankings agree: as many rows, the same scores, and the same rows
/// above the lowest score (rows tied at it may be cut either way).
fn agree(fast: &[(String, f64)], slow: &[(String, f64)], what: &str) {
    assert_eq!(fast.len(), slow.len(), "{what}: {fast:?} against {slow:?}");
    let scores = |r: &[(String, f64)]| {
        let mut s: Vec<u64> = r.iter().map(|(_, s)| s.to_bits()).collect();
        s.sort_unstable();
        s
    };
    assert_eq!(
        scores(fast),
        scores(slow),
        "{what}: the same scores, to the bit"
    );
    let Some(lowest) = fast.iter().map(|(_, s)| *s).reduce(f64::min) else {
        return;
    };
    let above = |r: &[(String, f64)]| {
        let mut a: Vec<String> = r
            .iter()
            .filter(|(_, s)| *s > lowest)
            .map(|(x, _)| x.clone())
            .collect();
        a.sort();
        a
    };
    assert_eq!(
        above(fast),
        above(slow),
        "{what}: the same rows above the cut"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn the_fast_path_answers_what_the_pipeline_answers() {
    let fluree = FlureeBuilder::memory().build_memory();
    let ledger_id = "it/fulltext-topk:main";
    let ledger = support::genesis_ledger_for_fluree(&fluree, ledger_id).await;
    let config = format!(
        r"
        @prefix f: <https://ns.flur.ee/db#> .
        @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
        @prefix ex: <http://example.org/> .
        GRAPH <urn:fluree:{ledger_id}#config> {{
            <urn:config:main> rdf:type f:LedgerConfig ; f:fullTextDefaults <urn:config:ft> .
            <urn:config:ft> rdf:type f:FullTextDefaults ; f:property <urn:config:ft:name>, <urn:config:ft:alias>, <urn:config:ft:note>, <urn:config:ft:title> .
            <urn:config:ft:name> rdf:type f:FullTextProperty ; f:target ex:name .
            <urn:config:ft:alias> rdf:type f:FullTextProperty ; f:target ex:alias .
            <urn:config:ft:note> rdf:type f:FullTextProperty ; f:target ex:note .
            <urn:config:ft:title> rdf:type f:FullTextProperty ; f:target ex:title .
        }}
    "
    );
    fluree
        .stage_owned(ledger)
        .upsert_turtle(&config)
        .execute()
        .await
        .expect("config");
    fluree
        .reindex(ledger_id, ReindexOptions::default())
        .await
        .expect("index the config");

    // Names of many lengths from a small vocabulary, one in four shared by
    // several subjects, in English and in German.
    let en = [
        "australia",
        "austria",
        "austin",
        "tour",
        "city",
        "time",
        "zone",
        "berlin",
        "tokyo",
        "sydney",
        "melbourne",
        "vienna",
    ];
    let de = [
        "australien",
        "österreich",
        "stadt",
        "zeit",
        "zone",
        "berlin",
        "tokio",
        "wien",
        "reise",
    ];
    let mut seed = 0x2545_F491_4F6C_DD1D_u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut name = |words: &[&str]| {
        let len = 1 + (next() % 4) as usize;
        (0..len)
            .map(|_| words[(next() % words.len() as u64) as usize])
            .collect::<Vec<_>>()
            .join(" ")
    };
    let shared_en: Vec<String> = (0..20).map(|_| name(&en)).collect();
    let graph: Vec<serde_json::Value> = (0..400)
        .map(|i| {
            let english = if i % 4 == 0 { shared_en[i % 20].clone() } else { name(&en) };
            json!({
                "@id": format!("ex:p{i}"),
                "ex:name": [ { "@value": english, "@language": "en" }, { "@value": name(&de), "@language": "de" } ],
                "ex:alias": { "@value": name(&en), "@language": "en" },
                "ex:note": name(&en)
            })
        })
        .collect();
    let ledger = fluree.ledger(ledger_id).await.expect("ledger");
    let ledger = fluree
        .insert(
            ledger,
            &json!({ "@context": { "ex": "http://example.org/" }, "@graph": graph }),
        )
        .await
        .expect("names")
        .ledger;
    let _ = ledger;
    fluree
        .reindex(ledger_id, ReindexOptions::default())
        .await
        .expect("index the names");

    // Novelty over the index: names it adds (one a string the index holds,
    // others new), names it retracts, and a name it replaces.
    let ledger = fluree.ledger(ledger_id).await.expect("indexed");
    let added: Vec<serde_json::Value> = (400..440)
        .map(|i| {
            let english = if i % 5 == 0 { shared_en[0].clone() } else { format!("{} australasia", name(&en)) };
            json!({ "@id": format!("ex:p{i}"), "ex:name": { "@value": english, "@language": "en" } })
        })
        .collect();
    let mut ledger = fluree
        .insert(
            ledger,
            &json!({ "@context": { "ex": "http://example.org/" }, "@graph": added }),
        )
        .await
        .expect("added")
        .ledger;
    for gone in ["ex:p0", "ex:p3", "ex:p7", "ex:p8", "ex:p12"] {
        let delete = json!({
            "@context": { "ex": "http://example.org/" },
            "where": { "@id": gone, "ex:name": "?n" },
            "delete": { "@id": gone, "ex:name": "?n" }
        });
        ledger = fluree
            .update(ledger, &delete)
            .await
            .expect("retracted")
            .ledger;
    }
    let replace = json!({
        "@context": { "ex": "http://example.org/" },
        "where": { "@id": "ex:p11", "ex:name": "?n" },
        "delete": { "@id": "ex:p11", "ex:name": "?n" },
        "insert": { "@id": "ex:p11", "ex:name": { "@value": "austria australia tour", "@language": "en" } }
    });
    let ledger = fluree
        .update(ledger, &replace)
        .await
        .expect("replaced")
        .ledger;

    let cases = [
        ("en", "australia", 10),
        ("en", "australia austria", 50),
        ("en", "aus*", 10),
        ("en", "aus* tour", 5),
        ("en", "australas*", 100),
        ("en", "tour", 1000),
        ("de", "berlin", 10),
        ("de", "öst*", 20),
        ("en", "nowhere", 10),
    ];
    let shapes = [
        "?s ex:name ?n . FILTER(LANG(?n) = \"TAG\")",
        "?s ?p ?n . VALUES ?p { ex:name ex:alias } FILTER(LANG(?n) IN (\"TAG\", \"de\"))",
        // A VALUES row twice is two solutions of each row it binds.
        "?s ?p ?n . VALUES ?p { ex:alias ex:alias } FILTER(LANG(?n) = \"TAG\")",
        // A string without a tag, scored in the English arena.
        "?s ex:note ?n . FILTER(LANG(?n) = \"\")",
        // No language named: every one each predicate holds.
        "?s ?p ?n . VALUES ?p { ex:name ex:alias ex:note }",
    ];
    for ((lang, query, k), shape) in cases
        .into_iter()
        .flat_map(|c| shapes.iter().map(move |s| (c, s)))
    {
        let pattern = shape.replace("TAG", lang);
        let sparql = format!(
            "PREFIX ex: <http://example.org/> SELECT ?s ?score WHERE {{ {pattern} \
             BIND(fulltext(?n, \"{query}\") AS ?score) FILTER(?score > 0) }} ORDER BY DESC(?score) LIMIT {k}"
        );
        let (events, guard) = support::span_capture::init_test_tracing();
        let fast = rows(&fluree, &ledger, &sparql).await;
        drop(guard);
        assert!(
            events.has_event(SERVED),
            "{lang} {query}: the fast path served it"
        );
        fluree_db_api::set_fast_paths_disabled(true);
        let slow = rows(&fluree, &ledger, &sparql).await;
        fluree_db_api::set_fast_paths_disabled(false);
        agree(&fast, &slow, &format!("{pattern} {query} k={k}"));
        if query != "nowhere" && *shape == shapes[0] {
            assert!(!fast.is_empty(), "{lang} {query}: something matches");
        }
    }

    // The object answered as the pipeline answers it: its text, its tag or
    // its type.
    for pattern in [
        "?s ex:name ?n . FILTER(LANG(?n) IN (\"en\", \"de\"))",
        "?s ex:note ?n . FILTER(LANG(?n) = \"\")",
        "?s ?p ?n . VALUES ?p { ex:name ex:note }",
    ] {
        let sparql = format!(
            "PREFIX ex: <http://example.org/> SELECT ?s ?n ?score WHERE {{ {pattern} \
             BIND(fulltext(?n, \"aus* berlin\") AS ?score) FILTER(?score > 0) }} ORDER BY DESC(?score) LIMIT 1000"
        );
        let answered = |r: &serde_json::Value| {
            let mut rows: Vec<String> = r
                .as_array()
                .expect("rows")
                .iter()
                .map(std::string::ToString::to_string)
                .collect();
            rows.sort();
            rows
        };
        let fast = support::query_sparql(&fluree, &ledger, &sparql)
            .await
            .expect("fast");
        let fast = answered(&fast.to_jsonld(&ledger.snapshot).expect("jsonld"));
        fluree_db_api::set_fast_paths_disabled(true);
        let slow = support::query_sparql(&fluree, &ledger, &sparql)
            .await
            .expect("slow");
        fluree_db_api::set_fast_paths_disabled(false);
        let slow = answered(&slow.to_jsonld(&ledger.snapshot).expect("jsonld"));
        assert!(!fast.is_empty(), "{pattern}: something matches");
        assert_eq!(fast, slow, "{pattern}: the same rows, objects and all");
    }

    // A word being typed finds what it begins, and what a retraction
    // removed is gone.
    let typed = rows(
        &fluree,
        &ledger,
        "PREFIX ex: <http://example.org/> SELECT ?s ?score WHERE { ?s ex:name ?n . FILTER(LANG(?n) = \"en\") \
         BIND(fulltext(?n, \"australas*\") AS ?score) FILTER(?score > 0) } ORDER BY DESC(?score) LIMIT 100",
    )
    .await;
    assert!(typed.len() >= 30, "the names novelty added: {typed:?}");
    let all = rows(
        &fluree,
        &ledger,
        "PREFIX ex: <http://example.org/> SELECT ?s ?score WHERE { ?s ex:name ?n . FILTER(LANG(?n) = \"en\") \
         BIND(fulltext(?n, \"aus* tour city time zone berlin tokyo sydney melbourne vienna\") AS ?score) FILTER(?score > 0) } \
         ORDER BY DESC(?score) LIMIT 10000",
    )
    .await;
    for gone in ["ex:p0", "ex:p3", "ex:p7", "ex:p8", "ex:p12"] {
        assert!(all.iter().all(|(s, _)| s != gone), "{gone} was retracted");
    }
    assert!(
        all.iter().any(|(s, _)| s == "ex:p11"),
        "the replaced name is found"
    );

    // A configured property no index has held a value of: its values,
    // tagged or not, score from novelty alone, served as any other.
    let titles: Vec<_> = (0..30)
        .map(|i| {
            let title = if i % 3 == 0 {
                json!(format!("harbour office {i}"))
            } else {
                json!({ "@value": format!("harbour view {i} tour"), "@language": "en" })
            };
            json!({ "@id": format!("ex:t{i}"), "ex:title": title })
        })
        .collect();
    let ledger = fluree
        .insert(
            ledger,
            &json!({ "@context": { "ex": "http://example.org/" }, "@graph": titles }),
        )
        .await
        .expect("titles")
        .ledger;
    for pattern in [
        "?s ex:title ?n . FILTER(LANG(?n) = \"en\")",
        "?s ex:title ?n . FILTER(LANG(?n) = \"\")",
        "?s ?p ?n . VALUES ?p { ex:title ex:name }",
    ] {
        for query in ["harbour", "harb* view", "office"] {
            let sparql = format!(
                "PREFIX ex: <http://example.org/> SELECT ?s ?score WHERE {{ {pattern} \
                 BIND(fulltext(?n, \"{query}\") AS ?score) FILTER(?score > 0) }} ORDER BY DESC(?score) LIMIT 15"
            );
            let (events, guard) = support::span_capture::init_test_tracing();
            let fast = rows(&fluree, &ledger, &sparql).await;
            drop(guard);
            assert!(events.has_event(SERVED), "{pattern} {query}: served");
            fluree_db_api::set_fast_paths_disabled(true);
            let slow = rows(&fluree, &ledger, &sparql).await;
            fluree_db_api::set_fast_paths_disabled(false);
            agree(&fast, &slow, &format!("{pattern} {query}"));
            // "office" is in the titles without a tag alone.
            let none = pattern.contains("= \"en\"") && query == "office";
            assert!(
                fast.is_empty() == none,
                "{pattern} {query}: novelty's values found: {fast:?}"
            );
        }
    }

    // A language no index holds, only novelty: the pipeline answers, from
    // novelty alone as well.
    let ledger = fluree
        .insert(
            ledger,
            &json!({
                "@context": { "ex": "http://example.org/" },
                "@id": "ex:p900",
                "ex:name": { "@value": "australie tour", "@language": "fr" }
            }),
        )
        .await
        .expect("inserted")
        .ledger;
    let sparql = "PREFIX ex: <http://example.org/> SELECT ?s ?score WHERE { ?s ?p ?n . VALUES ?p { ex:name ex:note } \
         BIND(fulltext(?n, \"australie\") AS ?score) FILTER(?score > 0) } ORDER BY DESC(?score) LIMIT 5000";
    let (events, guard) = support::span_capture::init_test_tracing();
    let fast = rows(&fluree, &ledger, sparql).await;
    drop(guard);
    assert!(
        !events.has_event(SERVED),
        "a language only novelty holds is the pipeline's"
    );
    fluree_db_api::set_fast_paths_disabled(true);
    let slow = rows(&fluree, &ledger, sparql).await;
    fluree_db_api::set_fast_paths_disabled(false);
    agree(&fast, &slow, "a language only novelty holds");
    assert!(
        fast.iter().any(|(s, _)| s == "ex:p900"),
        "a language only novelty holds is scored: {fast:?}"
    );
}
