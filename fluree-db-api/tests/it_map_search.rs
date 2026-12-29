//! A geometry filter gives the same rows read from the map order of the index
//! as evaluated on every fact as written: for every relation and distance,
//! from the index, under novelty, at an earlier `t`, in the default graph, a
//! pooled one, one with trees of its own and one the index does not hold.
//!
//! `|| false` keeps a filter as written: the rewrite takes `&&` apart alone.

#![cfg(feature = "native")]

use crate::support::{normalize_rows, rebuild_and_publish_index};
use fluree_db_api::{Fluree, FlureeBuilder, GraphDb};
use fluree_db_core::geo::haversine_distance;
use fluree_db_core::GeoPointBits;
use fluree_db_query::BinaryRangeProvider;
use serde_json::Value as JsonValue;

const PREFIXES: &str = "PREFIX ex: <http://example.org/> \
     PREFIX geo: <http://www.opengis.net/ont/geosparql#> \
     PREFIX geof: <http://www.opengis.net/def/function/geosparql/> ";

struct Numbers(u64);
impl Numbers {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) % n
    }

    fn one_of<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.below(of.len() as u64) as usize]
    }

    /// Whole degrees in a small square, so that edges and corners meet.
    fn coordinate(&mut self) -> (i64, i64) {
        (self.below(13) as i64 - 6, self.below(13) as i64 - 6)
    }

    fn point(&mut self) -> String {
        let (x, y) = match self.below(8) {
            0 => (self.one_of(&[-180, -179, 179, 180]), self.coordinate().1),
            1 => (self.coordinate().0 * 30, self.one_of(&[-90, -89, 89, 90])),
            _ => self.coordinate(),
        };
        format!("POINT({x} {y})")
    }

    fn ring(&mut self, inset: f64) -> String {
        let (x, y) = self.coordinate();
        let (w, h) = (self.below(9) as i64 + 1, self.below(9) as i64 + 1);
        let [x0, y0] = [x, y].map(|v| v as f64 + inset);
        let (x1, y1) = ((x + w) as f64 - inset, (y + h) as f64 - inset);
        format!("({x0} {y0}, {x1} {y0}, {x1} {y1}, {x0} {y1}, {x0} {y0})")
    }

    fn shape(&mut self) -> String {
        match self.below(12) {
            0 => {
                let ((a, b), (c, d)) = (self.coordinate(), self.coordinate());
                format!("LINESTRING({a} {b}, {c} {d}, {} {})", c + 1, d + 2)
            }
            1 => "POLYGON((-5 -5, 5 -5, 5 5, -5 5, -5 -5), (-2 -2, 2 -2, 2 2, -2 2, -2 -2))".into(),
            2 => format!(
                "MULTIPOLYGON(({}), ((20 20, 21 20, 21 21, 20 20)))",
                self.ring(0.0)
            ),
            // A point the store keeps as text.
            3 => format!(
                "<http://www.opengis.net/def/crs/OGC/1.3/CRS84> {}",
                self.point()
            ),
            4 => {
                let ((a, b), (c, d)) = (self.coordinate(), self.coordinate());
                format!("MULTIPOINT(({a} {b}), ({c} {d}))")
            }
            5 => self
                .one_of(&[
                    "not a shape",
                    "POINT EMPTY",
                    "POLYGON((0 0, 200 0, 0 9, 0 0))",
                ])
                .into(),
            6 | 7 => format!("POLYGON({})", self.ring(0.25)),
            8 => self.point(),
            _ => format!("POLYGON({})", self.ring(0.0)),
        }
    }

    /// `subject at a point and has an area`, a few times over.
    fn facts(&mut self, count: usize) -> String {
        (0..count)
            .map(|_| {
                let (s, t) = (self.below(30), self.below(30));
                let (at, area) = (self.point(), self.shape());
                let plain = match self.below(9) {
                    0 => format!("ex:s{s} ex:area \"{at}\" . "),
                    _ => String::new(),
                };
                format!(
                    "ex:k1 ex:under ex:k0 . ex:k2 ex:under ex:k1 . \
                     ex:s{s} ex:at \"{at}\"^^geo:wktLiteral ; ex:kind ex:k{} . {plain}\
                     ex:s{t} ex:area \"{area}\"^^geo:wktLiteral . ",
                    s % 4
                )
            })
            .collect()
    }

    fn change(&mut self, facts: usize) -> String {
        let mut data = || {
            let [mine, small, large] = [facts, facts / 2, facts / 2].map(|n| self.facts(n));
            format!("{mine} GRAPH ex:small {{ {small} }} GRAPH ex:large {{ {large} }}")
        };
        format!(
            "DELETE DATA {{ {} }} ; INSERT DATA {{ {} }}",
            data(),
            data()
        )
    }

    /// The patterns of a question, with `{}` for what keeps its filter as
    /// written.
    fn question(&mut self) -> String {
        let property = self.one_of(&["at", "area", "area"]);
        let place = match self.below(3) {
            0 => self.point(),
            _ => self.shape(),
        };
        let place = format!("\"{place}\"^^geo:wktLiteral");
        let relation = self.one_of(&["sfContains", "sfWithin", "sfIntersects"]);
        // A distance is asked for from a point, often one a stored point is at.
        let (from, to) = (self.coordinate(), self.coordinate());
        let center = format!("\"POINT({} {})\"^^geo:wktLiteral", from.0, from.1);
        let [a, b] = [from, to].map(|(x, y)| GeoPointBits::new(y as f64, x as f64).unwrap());
        let exact = format!(
            "{:e}",
            haversine_distance(a.lat(), a.lng(), b.lat(), b.lng())
        );
        let radius = self.one_of(&["0", &exact, &exact, "500000.5", "3e6", "2.1e7"]);
        let less = self.one_of(&["<", "<="]);
        let fact = format!("?s ex:{property} ?x .");
        let kind = self.below(4);
        match self.below(18) {
            0 | 1 => format!("{fact} FILTER(geof:{relation}(?x, {place}){{}})"),
            2 | 3 => format!("{fact} FILTER(geof:{relation}({place}, ?x){{}})"),
            4 => format!("{fact} FILTER(geof:distance(?x, {center}) {less} {radius}{{}})"),
            5 => format!(
                "{fact} BIND(geof:distance({center}, ?x) AS ?d) FILTER(?d {less} {radius}{{}})"
            ),
            // Two properties, either one searched.
            6 => format!(
                "?s ex:at ?x . ?q ex:area ?y . ?s ex:kind ex:k{kind} \
                 FILTER(geof:{relation}(?y, ?x){{}})"
            ),
            7 => format!(
                "?s ex:{property} ?x . ?q ex:area ?y . ?q ex:kind ex:k{kind} \
                 FILTER((geof:{relation}(?x, ?y){{}}) && ?s != ?q)"
            ),
            // A subject bound before.
            8 => format!(
                "VALUES ?s {{ ex:s1 ex:s2 ex:s3 ex:none }} {fact} \
                 FILTER(geof:{relation}(?x, {place}){{}})"
            ),
            9 => format!(
                "?s ex:kind ex:k{kind} OPTIONAL {{ {fact} FILTER(geof:{relation}(?x, {place}){{}}) }}"
            ),
            // An OPTIONAL that looks around what is bound before it, or is not.
            10 | 11 => format!(
                "?s ex:kind ex:k{kind} . ?s ex:{property} ?x \
                 OPTIONAL {{ ?q ex:area ?y FILTER(geof:{relation}(?y, ?x){{}}) }}"
            ),
            12 => format!(
                "?s ex:kind ex:k{kind} OPTIONAL {{ ?s ex:at ?x }} \
                 OPTIONAL {{ ?q ex:area ?y . ?q ex:kind ?k FILTER(geof:{relation}(?y, ?x){{}}) }}"
            ),
            // What is found is of one of several kinds, however that is said.
            13 => format!(
                "?s ex:{property} ?x . VALUES ?k {{ ex:k{kind} ex:k1 }} ?q ex:kind ?k ; ex:area ?y \
                 FILTER(geof:{relation}(?y, ?x){{}})"
            ),
            14 => format!(
                "?s ex:{property} ?x . ?q ex:kind/ex:under* ex:k{kind} ; ex:area ?y \
                 FILTER(geof:{relation}(?y, ?x){{}})"
            ),
            15 => format!(
                "?s ex:{property} ?x . {{ SELECT DISTINCT ?q WHERE {{ ?q ex:kind/ex:under* ex:k{kind} }} }} \
                 ?q ex:area ?y FILTER(geof:{relation}(?y, ?x){{}})"
            ),
            16 => format!(
                "{{ SELECT ?q WHERE {{ ?q ex:kind ex:k{kind} }} ORDER BY ?q LIMIT 3 }} \
                 ?s ex:{property} ?x . ?q ex:area ?y FILTER(geof:{relation}(?y, ?x){{}})"
            ),
            _ => format!(
                "?s ex:kind ex:k{kind} FILTER NOT EXISTS {{ {fact} \
                 FILTER(geof:{relation}(?x, {place}){{}}) }}"
            ),
        }
    }
}

async fn update(fluree: &Fluree, ledger: &str, sparql: &str) {
    let handle = fluree.ledger_cached(ledger).await.unwrap();
    fluree
        .stage(&handle)
        .sparql_update(&format!("{PREFIXES}{sparql}"))
        .execute()
        .await
        .unwrap();
}

async fn rows(fluree: &Fluree, db: &GraphDb, select: &str, patterns: &str) -> Vec<JsonValue> {
    let query = format!("{PREFIXES}SELECT {select} WHERE {{ {patterns} }}");
    let result = fluree.query(db, query.as_str()).await;
    let result = result.unwrap_or_else(|e| panic!("{e}\n{query}"));
    let mut result = result.to_jsonld_async(db.as_graph_db_ref()).await.unwrap();
    // `SELECT *` has its columns in the order they were bound.
    let rows = result.as_array_mut().into_iter().flatten();
    rows.filter_map(JsonValue::as_object_mut)
        .for_each(serde_json::Map::sort_keys);
    normalize_rows(&result)
}

/// Ask `questions` both ways in every graph of `db`; the rows found.
async fn check(fluree: &Fluree, db: &GraphDb, numbers: &mut Numbers, when: &str) -> usize {
    let mut found = 0;
    for _ in 0..110 {
        let question = numbers.question();
        // The geometry read out, and left in the index.
        let select = numbers.one_of(&["*", "?s", "(COUNT(*) AS ?n)"]);
        for graph in ["", "ex:small", "ex:large", "ex:new"] {
            let ask = |keep: &str| {
                let patterns = question.replace("{}", keep);
                match graph {
                    "" => patterns,
                    graph => format!("GRAPH {graph} {{ {patterns} }}"),
                }
            };
            let searched = rows(fluree, db, select, &ask("")).await;
            let written = rows(fluree, db, select, &ask(" || false")).await;
            assert!(
                searched == written,
                "{when}: {select} {}\nsearched {searched:#?}\nwritten {written:#?}",
                ask("")
            );
            found += searched.len();
        }
    }
    found
}

#[tokio::test]
async fn a_search_of_the_map_gives_what_the_filter_does() {
    const LEDGER: &str = "it/map-search:main";
    let dir = tempfile::tempdir().unwrap();
    let fluree = FlureeBuilder::file(dir.path().to_string_lossy().to_string())
        .without_indexing()
        .without_ledger_caching()
        .build()
        .unwrap();
    fluree.create_ledger(LEDGER).await.unwrap();
    let mut numbers = Numbers(7);
    // More than a pooled graph keeps.
    let filler: String = (0..4_200).map(|n| format!("ex:f{n} ex:n {n} . ")).collect();
    update(
        &fluree,
        LEDGER,
        &format!("INSERT DATA {{ GRAPH ex:large {{ {filler} }} }}"),
    )
    .await;
    for _ in 0..3 {
        let change = numbers.change(16);
        update(&fluree, LEDGER, &change).await;
    }
    rebuild_and_publish_index(&fluree, LEDGER).await;

    let state = fluree.ledger(LEDGER).await.unwrap();
    let provider = state.snapshot.range_provider.as_ref().unwrap();
    let provider = provider.as_any().downcast_ref::<BinaryRangeProvider>();
    assert!(provider.unwrap().store().has_map());
    let db = GraphDb::from_ledger_state(&state);
    let indexed_at = state.t();
    assert!(check(&fluree, &db, &mut numbers, "indexed").await > 200);
    let earlier = db.as_of(indexed_at - 1);
    assert!(check(&fluree, &earlier, &mut numbers, "earlier").await > 200);

    // Written since: over what the index holds, in a graph and under a
    // property it does not.
    for round in 0..3 {
        let change = numbers.change(5);
        update(&fluree, LEDGER, &change).await;
        let fresh = numbers.facts(8);
        update(
            &fluree,
            LEDGER,
            &format!("INSERT DATA {{ GRAPH ex:new {{ {fresh} }} }}"),
        )
        .await;
        let db = GraphDb::from_ledger_state(&fluree.ledger(LEDGER).await.unwrap());
        assert!(check(&fluree, &db, &mut numbers, &format!("written {round}")).await > 200);
        let earlier = db.as_of(indexed_at);
        check(
            &fluree,
            &earlier,
            &mut numbers,
            &format!("as indexed {round}"),
        )
        .await;
    }
}

/// The first boundary a ledger is given is found before the index has seen
/// one: an index with no geometry has no map to search, one with a point has.
#[tokio::test]
async fn the_first_boundary_is_found_as_soon_as_it_is_written() {
    for (first, mapped) in [
        ("ex:a ex:n 1", false),
        ("ex:a ex:at \"POINT(9 9)\"^^geo:wktLiteral", true),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let fluree = FlureeBuilder::file(dir.path().to_string_lossy().to_string())
            .without_indexing()
            .without_ledger_caching()
            .build()
            .unwrap();
        const LEDGER: &str = "it/map-first:main";
        fluree.create_ledger(LEDGER).await.unwrap();
        update(&fluree, LEDGER, &format!("INSERT DATA {{ {first} }}")).await;
        rebuild_and_publish_index(&fluree, LEDGER).await;
        update(
            &fluree,
            LEDGER,
            "INSERT DATA { ex:town ex:area \"POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))\"^^geo:wktLiteral . ex:shop ex:at \"POINT(1 1)\"^^geo:wktLiteral }",
        )
        .await;
        let state = fluree.ledger(LEDGER).await.unwrap();
        let provider = state.snapshot.range_provider.as_ref().unwrap();
        let provider = provider.as_any().downcast_ref::<BinaryRangeProvider>();
        assert_eq!(provider.unwrap().store().has_map(), mapped);
        let db = GraphDb::from_ledger_state(&state);
        let patterns = "?s ex:at ?at . ?t ex:area ?area FILTER(geof:sfContains(?area, ?at))";
        assert_eq!(
            rows(&fluree, &db, "?s ?t", patterns).await.len(),
            1,
            "{first}"
        );
    }
}

/// What a place spreads over is where a real share of it lies: a neighbour
/// it only borders, or whose edge another map draws a hair apart, is none.
#[tokio::test]
async fn a_place_is_in_what_holds_a_share_of_it() {
    const LEDGER: &str = "it/map-share:main";
    let dir = tempfile::tempdir().unwrap();
    let fluree = FlureeBuilder::file(dir.path().to_string_lossy().to_string())
        .without_indexing()
        .without_ledger_caching()
        .build()
        .unwrap();
    fluree.create_ledger(LEDGER).await.unwrap();
    let area = |name: &str, kind: &str, [x0, y0, x1, y1]: [f64; 4]| {
        format!(
            "ex:{name} a ex:{kind} ; ex:area \"POLYGON(({x0} {y0}, {x1} {y0}, {x1} {y1}, {x0} {y1}, {x0} {y0}))\"^^geo:wktLiteral . "
        )
    };
    let data = [
        area("west", "County", [0.0, 0.0, 1.0, 1.0]),
        area("east", "County", [1.0, 0.0, 2.0, 1.0]),
        area("far", "County", [5.0, 5.0, 6.0, 6.0]),
        area("inside", "City", [0.2, 0.2, 0.4, 0.4]),
        area("borders", "City", [0.8, 0.2, 1.0, 0.4]),
        area("sliver", "City", [0.8, 0.6, 1.0001, 0.8]),
        area("spreads", "City", [0.9, 0.4, 1.2, 0.5]),
    ];
    let streets = r#"ex:crosses ex:line "LINESTRING(0.5 0.5, 1.5 0.5)"^^geo:wktLiteral .
        ex:ends ex:line "MULTILINESTRING((0.5 0.6, 1 0.6), (0.5 0.7, 0.6 0.7))"^^geo:wktLiteral ."#;
    update(
        &fluree,
        LEDGER,
        &format!("INSERT DATA {{ {} {streets} }}", data.concat()),
    )
    .await;
    let meet = "?city a ex:City ; ex:area ?c . ?county a ex:County ; ex:area ?k . FILTER(geof:sfIntersects(?k, ?c)) ";
    let nested = format!(
        "{meet} FILTER(geof:metricArea(geof:intersection(?c, ?k)) > 0.01 * geof:metricArea(?c))"
    );
    let bound = format!(
        "{meet} BIND(geof:intersection(?c, ?k) AS ?both) FILTER(geof:metricArea(?both) > 0.01 * geof:metricArea(?c))"
    );
    let expected = serde_json::json!([
        ["ex:borders", "ex:west"],
        ["ex:inside", "ex:west"],
        ["ex:sliver", "ex:west"],
        ["ex:spreads", "ex:east"],
        ["ex:spreads", "ex:west"]
    ]);
    for when in ["written", "indexed"] {
        let db = GraphDb::from_ledger_state(&fluree.ledger(LEDGER).await.unwrap());
        let touching = rows(&fluree, &db, "?city ?county", meet).await;
        assert_eq!(
            touching.len(),
            7,
            "{when}: touching counts too: {touching:?}"
        );
        for patterns in [&nested, &bound] {
            let found = rows(&fluree, &db, "?city ?county", patterns).await;
            assert_eq!(serde_json::json!(found), expected, "{when}: {patterns}");
        }
        // The same of a street, by how much of its length is there: the one
        // that ends at the line between them is of one county only.
        let runs = "?street ex:line ?line . ?county a ex:County ; ex:area ?k . FILTER(geof:sfIntersects(?k, ?line)) FILTER(geof:metricLength(geof:intersection(?line, ?k)) > 0.05 * geof:metricLength(?line))";
        assert_eq!(
            serde_json::json!(rows(&fluree, &db, "?street ?county", runs).await),
            serde_json::json!([
                ["ex:crosses", "ex:east"],
                ["ex:crosses", "ex:west"],
                ["ex:ends", "ex:west"]
            ]),
            "{when}"
        );
        rebuild_and_publish_index(&fluree, LEDGER).await;
    }
}
