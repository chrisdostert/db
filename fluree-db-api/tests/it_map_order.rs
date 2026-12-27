//! The map order (`RunSortOrder::Cell`) holds exactly the cells of the
//! geometries the index holds, whichever way the index was written: rebuilt
//! from the commits, updated from a base, or bulk imported. Checked now and at
//! every earlier `t`, in the default graph, a pooled named graph and one with
//! trees of its own.

#![cfg(feature = "native")]

use crate::support::{build_incrementally_and_publish_index, rebuild_and_publish_index};
use fluree_db_api::{Fluree, FlureeBuilder};
use fluree_db_binary_index::format::run_record::RunSortOrder;
use fluree_db_binary_index::format::run_record_v2::RunRecordV2;
use fluree_db_binary_index::format::shape_cells::{cells_of, ShapeCells};
use fluree_db_binary_index::{
    BinaryCursor, BinaryFilter, BinaryIndexStore, ColumnProjection, IndexRoot,
};
use fluree_db_core::list_index::NONE;
use fluree_db_core::subject_id::SubjectId;
use fluree_db_core::{ContentStore, GraphId};
use std::sync::Arc;

/// `(s, p, o_type, o_key, o_i, t)`.
type Row = (u64, u32, u16, u64, u64, u32);

fn row(rec: &RunRecordV2) -> Row {
    (rec.s_id.0, rec.p_id, rec.o_type, rec.o_key, rec.o_i, rec.t)
}

fn rows_at(
    store: &Arc<BinaryIndexStore>,
    g_id: GraphId,
    order: RunSortOrder,
    t: i64,
) -> Vec<RunRecordV2> {
    let Some(tree) = store.graph_tree(g_id, order) else {
        return Vec::new();
    };
    let bound = |low: bool| RunRecordV2 {
        s_id: SubjectId(if low { 0 } else { u64::MAX }),
        o_key: if low { 0 } else { u64::MAX },
        p_id: if low { 0 } else { u32::MAX },
        t: 0,
        o_i: if low { 0 } else { u64::MAX },
        o_type: if low { 0 } else { u16::MAX },
        g_id: if low { 0 } else { u32::MAX },
    };
    let mut cursor = BinaryCursor::new(
        Arc::clone(store),
        tree.order,
        Arc::clone(&tree.branch),
        &bound(true),
        &bound(false),
        BinaryFilter {
            g_id: tree.g_filter,
            ..Default::default()
        },
        ColumnProjection::all(),
    );
    cursor.set_to_t(t);
    let mut out = Vec::new();
    while let Some(batch) = cursor.next_batch().unwrap() {
        for i in 0..batch.row_count {
            out.push(RunRecordV2 {
                s_id: SubjectId(batch.s_id.get(i)),
                o_key: batch.o_key.get(i),
                p_id: batch.p_id.get_or(i, 0),
                t: batch.t.get_or(i, 0),
                o_i: batch.o_i.get_or(i, NONE),
                o_type: batch.o_type.get_or(i, 0),
                g_id,
            });
        }
    }
    out
}

struct Index {
    root: IndexRoot,
    store: Arc<BinaryIndexStore>,
}

impl Index {
    async fn published(fluree: &Fluree, ledger: &str) -> Self {
        let record = fluree.nameservice().lookup(ledger).await.unwrap().unwrap();
        let cs: Arc<dyn ContentStore> = fluree.branched_content_store(ledger).await.unwrap();
        let bytes = cs.get(&record.index_head_id.unwrap()).await.unwrap();
        let root = IndexRoot::decode(&bytes).unwrap();
        let store = BinaryIndexStore::load_from_root_v6(cs, &root, None)
            .await
            .unwrap();
        Self {
            root,
            store: Arc::new(store),
        }
    }

    fn graph(&self, name: &str) -> GraphId {
        let iri = format!("http://example.org/{name}");
        self.root.graph_iris.iter().position(|g| *g == iri).unwrap() as GraphId + 1
    }

    /// Every graph's map rows are its geometries' cells at every `t`. Returns
    /// how many there are now.
    fn check(&self, when: &str) -> usize {
        assert!(self.root.map_cells, "{when}");
        let mut shapes = ShapeCells::new(&self.root.o_type_registry());
        let mut now = 0;
        for g_id in 0..=self.root.graph_iris.len() as GraphId {
            for t in self.root.base_t..=self.root.index_t {
                let mut expected = Vec::new();
                for fact in rows_at(&self.store, g_id, RunSortOrder::Spot, t) {
                    if let Some(id) = shapes.shape_of(fact.o_type, fact.o_key) {
                        if !shapes.contains(id) {
                            shapes.insert(
                                id,
                                cells_of(&self.store.resolve_string_value(id).unwrap()),
                            );
                        }
                    }
                    shapes
                        .rows(&fact, |cell| {
                            expected.push(row(&cell));
                            Ok(())
                        })
                        .unwrap();
                }
                let mut found: Vec<Row> = rows_at(&self.store, g_id, RunSortOrder::Cell, t)
                    .iter()
                    .map(row)
                    .collect();
                expected.sort_unstable();
                found.sort_unstable();
                assert!(
                    expected == found,
                    "{when}: graph {g_id} at t {t}: {} rows, {} expected",
                    found.len(),
                    expected.len()
                );
                if t == self.root.index_t {
                    now += found.len();
                }
            }
        }
        now
    }
}

struct Numbers(u64);
impl Numbers {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) % n
    }
}

/// One of a few places and shapes, so facts recur: asserted again, retracted,
/// retracted when absent.
fn geometry(n: u64) -> String {
    let (x, y) = ((n * 37 % 300) as f64 - 150.0, (n * 23 % 120) as f64 - 60.0);
    let size = [0.001, 0.3, 9.0][(n % 3) as usize];
    let text = match n % 4 {
        0 => format!("POINT({x} {y})"),
        1 => format!(
            "POLYGON(({x} {y}, {} {y}, {} {}, {x} {y}))",
            x + size,
            x + size,
            y + size
        ),
        2 => format!("LINESTRING({x} {y}, {} {})", x + size, y - size),
        _ => format!("not a shape {n}"),
    };
    format!("\"{text}\"^^geo:wktLiteral")
}

fn changes(numbers: &mut Numbers, facts: usize) -> String {
    let mut data = |facts: usize| {
        let mut out = String::new();
        for (graph, share) in [("", 2), ("small", 1), ("large", 1)] {
            let triples: String = (0..facts * share)
                .map(|_| {
                    let (s, p) = (numbers.below(6), ["at", "area"][numbers.below(2) as usize]);
                    let value = match numbers.below(8) {
                        0 => format!("\"{}\"", numbers.below(4)),
                        _ => geometry(numbers.below(14)),
                    };
                    format!("ex:s{s} ex:{p} {value} . ")
                })
                .collect();
            out += &match graph {
                "" => triples,
                graph => format!("GRAPH ex:{graph} {{ {triples} }} "),
            };
        }
        out
    };
    format!(
        "DELETE DATA {{ {} }} ; INSERT DATA {{ {} }}",
        data(facts),
        data(facts)
    )
}

async fn update(fluree: &Fluree, ledger: &str, sparql: &str) {
    let handle = fluree.ledger_cached(ledger).await.unwrap();
    fluree
        .stage(&handle)
        .sparql_update(&format!(
            "PREFIX ex: <http://example.org/> \
             PREFIX geo: <http://www.opengis.net/ont/geosparql#> {sparql}"
        ))
        .execute()
        .await
        .unwrap();
}

fn fluree(dir: &tempfile::TempDir) -> Fluree {
    FlureeBuilder::file(dir.path().to_string_lossy().to_string())
        .without_indexing()
        .without_ledger_caching()
        .build()
        .unwrap()
}

/// More facts than a pooled graph keeps, none a geometry.
fn filler(graph: &str) -> String {
    let triples: String = (0..4_200).map(|n| format!("ex:f{n} ex:n {n} . ")).collect();
    format!("INSERT DATA {{ GRAPH ex:{graph} {{ {triples} }} }}")
}

#[tokio::test]
async fn updates_and_rebuilds_write_the_cells_of_what_the_index_holds() {
    const LEDGER: &str = "it/map-order:main";
    let dir = tempfile::tempdir().unwrap();
    let fluree = fluree(&dir);
    fluree.create_ledger(LEDGER).await.unwrap();
    // An index without a geometry has no map to write.
    update(&fluree, LEDGER, &filler("large")).await;
    update(
        &fluree,
        LEDGER,
        "INSERT DATA { ex:a ex:n 1 . GRAPH ex:small { ex:a ex:n 1 } }",
    )
    .await;
    rebuild_and_publish_index(&fluree, LEDGER).await;
    let index = Index::published(&fluree, LEDGER).await;
    assert_eq!(index.check("no geometry"), 0);
    assert!(index.store.is_pooled(index.graph("small")));
    assert!(!index.store.is_pooled(index.graph("large")));

    let mut numbers = Numbers(11);
    for round in 0..12 {
        for _ in 0..=numbers.below(3) {
            let change = changes(&mut numbers, 4);
            update(&fluree, LEDGER, &change).await;
        }
        build_incrementally_and_publish_index(&fluree, LEDGER).await;
        let index = Index::published(&fluree, LEDGER).await;
        assert!(index.check(&format!("update {round}")) > 0);
    }

    // The pooled graph outgrows the pool: its geometries move with it.
    update(&fluree, LEDGER, &filler("small")).await;
    build_incrementally_and_publish_index(&fluree, LEDGER).await;
    let index = Index::published(&fluree, LEDGER).await;
    assert!(!index.store.is_pooled(index.graph("small")));
    let promoted = index.check("promoted");

    rebuild_and_publish_index(&fluree, LEDGER).await;
    let index = Index::published(&fluree, LEDGER).await;
    assert_eq!(index.check("rebuilt"), promoted);

    // Every geometry gone, then one back.
    update(
        &fluree,
        LEDGER,
        "DELETE WHERE { ?s ex:at ?o } ; DELETE WHERE { ?s ex:area ?o }",
    )
    .await;
    build_incrementally_and_publish_index(&fluree, LEDGER).await;
    Index::published(&fluree, LEDGER).await.check("emptied");
    update(
        &fluree,
        LEDGER,
        &format!("INSERT DATA {{ ex:a ex:at {} }}", geometry(1)),
    )
    .await;
    build_incrementally_and_publish_index(&fluree, LEDGER).await;
    Index::published(&fluree, LEDGER).await.check("one back");
}

/// The pool's order takes a window as a delta run, folds its runs once they
/// are many, and drops a graph's rows with the graph.
#[tokio::test]
async fn the_pool_keeps_its_map_through_delta_runs_and_drops() {
    const LEDGER: &str = "it/map-order-pool:main";
    let dir = tempfile::tempdir().unwrap();
    let fluree = fluree(&dir);
    fluree.create_ledger(LEDGER).await.unwrap();
    update(
        &fluree,
        LEDGER,
        "INSERT DATA { GRAPH ex:kept { ex:a ex:n 1 } GRAPH ex:gone { ex:a ex:n 1 } }",
    )
    .await;
    rebuild_and_publish_index(&fluree, LEDGER).await;
    let mut numbers = Numbers(5);
    let (mut runs, mut most_runs) = (0, 0);
    let mut folded = false;
    for round in 0..38 {
        let mut triples = String::new();
        for graph in ["kept", "gone"] {
            let (a, b) = (geometry(numbers.below(14)), geometry(numbers.below(14)));
            triples += &format!(
                "DELETE DATA {{ GRAPH ex:{graph} {{ ex:s ex:at {a} }} }} ; \
                 INSERT DATA {{ GRAPH ex:{graph} {{ ex:s ex:at {b} . ex:r{round} ex:at {} }} }} ; ",
                geometry(4 * round)
            );
        }
        update(&fluree, LEDGER, triples.trim_end_matches("; ")).await;
        // A fact that comes and goes within the window keeps each step.
        for change in ["INSERT", "DELETE", "INSERT", "DELETE"] {
            let fact = format!("GRAPH ex:kept {{ ex:brief ex:at {} }}", geometry(round));
            update(&fluree, LEDGER, &format!("{change} DATA {{ {fact} }}")).await;
        }
        build_incrementally_and_publish_index(&fluree, LEDGER).await;
        let index = Index::published(&fluree, LEDGER).await;
        let pool = index.root.pool.as_ref().unwrap();
        let held = pool.delta(RunSortOrder::CellG).len();
        folded |= held < runs;
        runs = held;
        most_runs = most_runs.max(runs);
        if round % 6 == 0 || folded {
            index.check(&format!("window {round}"));
        }
    }
    assert!(
        folded && most_runs > 20,
        "{most_runs} runs at most, folded: {folded}"
    );

    update(&fluree, LEDGER, "DROP GRAPH ex:gone").await;
    update(
        &fluree,
        LEDGER,
        &format!(
            "INSERT DATA {{ GRAPH ex:kept {{ ex:z ex:at {} }} }}",
            geometry(5)
        ),
    )
    .await;
    build_incrementally_and_publish_index(&fluree, LEDGER).await;
    let index = Index::published(&fluree, LEDGER).await;
    assert!(index.check("dropped") > 0);
    let gone = index.graph("gone");
    assert!(rows_at(&index.store, gone, RunSortOrder::Cell, index.root.index_t).is_empty());
}

#[tokio::test]
async fn an_import_writes_the_cells_of_what_it_holds() {
    const LEDGER: &str = "it/map-order-import:main";
    let dir = tempfile::tempdir().unwrap();
    let files = tempfile::tempdir().unwrap();
    let import = files.path().join("import");
    std::fs::create_dir_all(&import).unwrap();
    let prefixes = "@prefix ex: <http://example.org/> .\n\
                    @prefix geo: <http://www.opengis.net/ont/geosparql#> .\n";
    // The same shapes and facts in several files: one string, one row each.
    for file in 0..3 {
        let facts: String = (0..60)
            .map(|n| format!("ex:s{} ex:at {} .\n", n % 9, geometry(n + file)))
            .collect();
        let filler: String = (0..4_200)
            .map(|n| format!("ex:f{n} ex:n {n} .\n"))
            .collect();
        std::fs::write(
            import.join(format!("part-{file}.trig")),
            format!("{prefixes}{facts} ex:small {{ {facts} }} ex:large {{ {facts} {filler} }}"),
        )
        .unwrap();
    }
    let fluree = fluree(&dir);
    fluree
        .create(LEDGER)
        .import(&import)
        .threads(2)
        .memory_budget_mb(128)
        .execute()
        .await
        .unwrap();
    let index = Index::published(&fluree, LEDGER).await;
    assert!(index.store.is_pooled(index.graph("small")));
    assert!(!index.store.is_pooled(index.graph("large")));
    let imported = index.check("imported");
    assert!(imported > 0);

    let mut numbers = Numbers(3);
    let change = changes(&mut numbers, 6);
    update(&fluree, LEDGER, &change).await;
    build_incrementally_and_publish_index(&fluree, LEDGER).await;
    Index::published(&fluree, LEDGER)
        .await
        .check("updated after import");
}
