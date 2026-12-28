//! The top-k fulltext fast path against the generic pipeline: the same
//! answers, from an index with novelty over it (strings it added, strings it
//! retracted, a value it replaced, predicates and languages the index holds
//! nothing of), for words, prefixes and languages; and the fast path is what
//! served them.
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

/// Every `(subject, object, score)` row matching `pattern`, the object with
/// its tag or type: the fast path's, which must have served it, checked
/// against the pipeline's.
async fn served(
    fluree: &support::MemoryFluree,
    ledger: &support::MemoryLedger,
    pattern: &str,
    query: &str,
) -> Vec<String> {
    let sparql = format!(
        "PREFIX ex: <http://example.org/> SELECT ?s ?n ?score WHERE {{ {pattern} \
         BIND(fulltext(?n, \"{query}\") AS ?score) FILTER(?score > 0) }} ORDER BY DESC(?score) LIMIT 10000"
    );
    let answered = || async {
        let result = support::query_sparql(fluree, ledger, &sparql)
            .await
            .unwrap_or_else(|e| panic!("{sparql}: {e}"));
        let rows = result.to_jsonld(&ledger.snapshot).expect("jsonld");
        let mut rows: Vec<String> = rows
            .as_array()
            .expect("rows")
            .iter()
            .map(std::string::ToString::to_string)
            .collect();
        rows.sort();
        rows
    };
    let (events, guard) = support::span_capture::init_test_tracing();
    let fast = answered().await;
    drop(guard);
    assert!(events.has_event(SERVED), "{pattern} {query}: served");
    fluree_db_api::set_fast_paths_disabled(true);
    let slow = answered().await;
    fluree_db_api::set_fast_paths_disabled(false);
    assert_eq!(
        fast, slow,
        "{pattern} {query}: the same rows, scores and all"
    );
    fast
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
    // One text twice on one subject, with a tag and without.
    let twin = json!({ "@id": "ex:twin", "ex:note": [ "twin tour", { "@value": "twin tour", "@language": "en" } ] });
    let graph: Vec<_> = graph.into_iter().chain([twin]).collect();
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
        let rows = served(&fluree, &ledger, pattern, "aus* berlin").await;
        assert!(!rows.is_empty(), "{pattern}: something matches");
    }
    // A tag names its language in any case, once.
    let en = "?s ex:name ?n . FILTER(LANG(?n) = \"en\")";
    let upper = "?s ex:name ?n . FILTER(LANG(?n) IN (\"EN\", \"en\"))";
    assert_eq!(
        served(&fluree, &ledger, upper, "aus*").await,
        served(&fluree, &ledger, en, "aus*").await
    );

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

    // One of a subject's two equal texts retracted leaves the other.
    let ledger = fluree
        .update(
            ledger,
            &json!({
                "@context": { "ex": "http://example.org/" },
                "delete": { "@id": "ex:twin", "ex:note": { "@value": "twin tour", "@language": "en" } }
            }),
        )
        .await
        .expect("retracted")
        .ledger;
    let twin = served(&fluree, &ledger, "?s ex:note ?n .", "twin").await;
    assert_eq!(twin.len(), 1, "the text without a tag stays: {twin:?}");

    // Languages no index holds, on a property it holds, on one it holds
    // nothing of and on one it has no id for; then some of it retracted, one
    // value replaced and one put back.
    let text = |v: &str, l: &str| json!({ "@value": v, "@language": l });
    let ledger = fluree
        .insert(
            ledger,
            &json!({
                "@context": { "ex": "http://example.org/", "f": "https://ns.flur.ee/db#" },
                "@graph": [
                    { "@id": "ex:n0", "ex:name": [text("australie tour", "fr"), text("australie tour", "en"), text("australie tour", "fr-ca")] },
                    { "@id": "ex:n1", "ex:name": text("australie", "fr"), "ex:title": text("harbour australie", "fr") },
                    { "@id": "ex:n2", "ex:name": text("tour australie zone", "fr"), "ex:note": text("tour zone", "ja") },
                    { "@id": "ex:n3", "ex:title": [text("tour", "ja"), "tour harbour"] },
                    { "@id": "ex:n4", "ex:motto": ["tour zone", text("tour zone", "fr"), { "@value": "tour de zone", "@type": "f:fullText" }] },
                    { "@id": "ex:n5", "ex:motto": { "@value": "tour tour zone", "@type": "f:fullText" } }
                ]
            }),
        )
        .await
        .expect("new languages")
        .ledger;
    let patterns = [
        "?s ex:name ?n .",
        "?s ex:name ?n . FILTER(LANG(?n) = \"fr\")",
        "?s ex:name ?n . FILTER(LANG(?n) = \"FR\")",
        "?s ex:name ?n . FILTER(LANG(?n) IN (\"en\", \"fr\", \"fr-ca\", \"xx\"))",
        "?s ex:title ?n .",
        "?s ex:title ?n . FILTER(LANG(?n) IN (\"\", \"ja\"))",
        "?s ex:motto ?n .",
        "?s ex:motto ?n . FILTER(LANG(?n) IN (\"\", \"fr\"))",
        "?s ex:nowhere ?n .",
        "?s ?p ?n . VALUES ?p { ex:nowhere ex:name ex:note ex:title ex:motto ex:alias }",
        "?s ?p ?n . VALUES ?p { ex:motto ex:note ex:title ex:name } FILTER(LANG(?n) IN (\"\", \"fr\", \"ja\"))",
    ];
    let queries = ["australie", "tour", "austr* zone", "tour harb*"];
    for (pattern, query) in patterns.iter().flat_map(|p| queries.map(|q| (*p, q))) {
        served(&fluree, &ledger, pattern, query).await;
    }
    // What novelty holds of a predicate is read once a commit, not again for
    // each language it is in nor by each search.
    let ledger = fluree
        .insert(
            ledger,
            &json!({
                "@context": { "ex": "http://example.org/" },
                "@graph": [{ "@id": "ex:n6", "ex:alias": [text("reis", "nl"), text("resa", "sv"), text("rejse", "da")] }]
            }),
        )
        .await
        .expect("more languages")
        .ledger;
    let reads = |query: &'static str| {
        let (fluree, ledger) = (&fluree, &ledger);
        async move {
            let sparql = format!(
                "PREFIX ex: <http://example.org/> SELECT ?s ?score WHERE {{ ?s ?p ?n . VALUES ?p {{ ex:name ex:alias }} \
                 BIND(fulltext(?n, \"{query}\") AS ?score) FILTER(?score > 0) }} ORDER BY DESC(?score) LIMIT 10"
            );
            let (events, guard) = support::span_capture::init_test_tracing();
            assert!(!rows(fluree, ledger, &sparql).await.is_empty(), "{query}");
            drop(guard);
            assert!(events.has_event(SERVED), "{query}: served");
            events
                .find_events("novelty: languages no index holds read")
                .len()
        }
    };
    assert_eq!(reads("resa").await, 1, "once, of the predicate written");
    assert_eq!(reads("rejse").await, 0, "and not by the next search");

    let french = |rows: &[String]| rows.iter().filter(|r| r.contains("\"fr\"")).count();
    let found = served(&fluree, &ledger, patterns[0], "australie").await;
    assert_eq!(french(&found), 3, "the French names: {found:?}");
    let found = served(&fluree, &ledger, patterns[1], "australie").await;
    assert_eq!(found.len(), 3, "the French names alone: {found:?}");
    let found = served(&fluree, &ledger, patterns[6], "tour").await;
    assert_eq!(found.len(), 2, "the values typed as full text: {found:?}");

    let change = |ledger, delete: serde_json::Value, insert: serde_json::Value| {
        let context = json!({ "ex": "http://example.org/", "f": "https://ns.flur.ee/db#" });
        let update = json!({ "@context": context, "delete": delete, "insert": insert });
        let fluree = &fluree;
        async move {
            fluree
                .update(ledger, &update)
                .await
                .expect("changed")
                .ledger
        }
    };
    let ledger = change(
        ledger,
        json!([
            { "@id": "ex:n0", "ex:name": text("australie tour", "fr") },
            { "@id": "ex:n1", "ex:name": text("australie", "fr") },
            { "@id": "ex:n3", "ex:title": text("tour", "ja") },
            { "@id": "ex:n5", "ex:motto": { "@value": "tour tour zone", "@type": "f:fullText" } }
        ]),
        json!([{ "@id": "ex:n1", "ex:name": text("australie zone", "fr") }]),
    )
    .await;
    let ledger = change(
        ledger,
        json!([]),
        json!([{ "@id": "ex:n0", "ex:name": text("australie tour", "fr") }]),
    )
    .await;
    let ledger = change(
        ledger,
        json!([{ "@id": "ex:n2", "ex:name": text("tour australie zone", "fr") }]),
        json!([]),
    )
    .await;
    let mut unindexed = std::collections::HashMap::new();
    for (pattern, query) in patterns.iter().flat_map(|p| queries.map(|q| (*p, q))) {
        let found = served(&fluree, &ledger, pattern, query).await;
        unindexed.insert((pattern, query), found);
    }
    let found = served(&fluree, &ledger, patterns[1], "australie").await;
    assert_eq!(
        found.len(),
        2,
        "one put back, one replaced, one gone: {found:?}"
    );
    assert!(found.iter().all(|r| !r.contains("ex:n2")), "{found:?}");

    // Indexed, the same values are found by the arenas that now hold them,
    // with the scores novelty's words gave them.
    // (Not `ex:motto`'s: no config names it, so its arena holds its values
    // typed as full text alone, and row by row scores its others by it too.)
    fluree
        .reindex(ledger_id, ReindexOptions::default())
        .await
        .expect("index them all");
    let ledger = fluree.ledger(ledger_id).await.expect("indexed");
    let configured = patterns.iter().filter(|p| !p.contains("ex:motto"));
    for (pattern, query) in configured.flat_map(|p| queries.map(|q| (*p, q))) {
        let found = served(&fluree, &ledger, pattern, query).await;
        // (A tag in another case than novelty wrote names it only indexed.)
        if !pattern.contains("FR") {
            assert_eq!(found, unindexed[&(pattern, query)], "{pattern} {query}");
        }
    }
    let found = served(&fluree, &ledger, patterns[1], "australie").await;
    assert_eq!(found.len(), 2, "the French names, indexed: {found:?}");
}
