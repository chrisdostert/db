//! [`Pattern::MapSearch`](crate::ir::Pattern::MapSearch): the facts of a
//! property whose geometry passes a test against a place, read from the map
//! order of the index.
//!
//! The order has a row per map cell each geometry lies in
//! ([`fluree_db_binary_index::format::shape_cells`]). Two geometries with a
//! point in common have cells where one lies in the other, so the rows of a
//! place's cells, of the cells inside those, and of the larger cells around
//! them hold every geometry that touches it. A row of a cell all inside its
//! shape often settles the test; any other shape is read and tested exactly.
//!
//! What the index does not hold yet is laid over it as the same rows, derived
//! from the facts' own overlay ops.

use crate::binding::{Batch, Binding};
use crate::context::{ExecutionContext, WellKnownDatatypes};
use crate::dict_overlay::DictOverlay;
use crate::error::{QueryError, Result};
use crate::eval::geo::{distance, geometry_of, relates};
use crate::eval::iter::EmptyRow;
use crate::fast_path_common::{cached_ops_entry, translate_predicate_overlay, SharedOverlayOps};
use crate::ir::{Function, MapSearchPattern, MapTest};
use crate::operator::{
    compute_trimmed_vars, effective_schema, BoxedOperator, Operator, OperatorState,
};
use crate::search_readability::{all_facts_readable, fact_readable};
use crate::var_registry::VarId;
use async_trait::async_trait;
use fluree_db_binary_index::format::branch::{BranchManifest, LeafEntry};
use fluree_db_binary_index::format::column_block::ColumnId;
use fluree_db_binary_index::format::run_record::LIST_INDEX_NONE;
use fluree_db_binary_index::format::run_record_v2::{cmp_v2_for_order, RunRecordV2};
use fluree_db_binary_index::format::shape_cells::{cells_of, PackedCells, ShapeCells, ShapeRef};
use fluree_db_binary_index::read::types::overlay_window_for_range;
use fluree_db_binary_index::{
    sort_overlay_ops, BinaryCursor, BinaryFilter, BinaryIndexStore, ColumnProjection, ColumnSet,
    GraphTree, OverlayOp, RunSortOrder,
};
use fluree_db_core::dict_novelty::DictNovelty;
use fluree_db_core::o_type::OType;
use fluree_db_core::subject_id::SubjectId;
use fluree_db_core::{FlakeValue, GeoPointBits, GraphId, Sid};
use fluree_db_spatial::cells::{cells_near, cover, Cell};
use fluree_db_spatial::shape::Shape;
use geo::CoordsIter;
use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};
use sha2::{Digest, Sha256};
use std::collections::VecDeque;
use std::io;
use std::sync::{Arc, OnceLock};

/// Rows to find before a batch is given out.
const BATCH_ROWS: usize = 1024;

/// The shapes' text a batch holds at most, but for its last: a boundary may
/// take megabytes, and each row has its own copy.
const BATCH_BYTES: usize = 32 << 20;

pub struct MapSearchOperator {
    child: BoxedOperator,
    pattern: MapSearchPattern,
    /// How the geometry searched for must lie to the place.
    side: Side,
    /// The child's variables, then those the search binds.
    schema: Arc<[VarId]>,
    /// What later operators read of them, when that is less.
    out_schema: Option<Arc<[VarId]>>,
    datatypes: WellKnownDatatypes,
    source: Option<Source>,
    /// The search of the child's current batch.
    work: Option<Work>,
    state: OperatorState,
}

/// Which geometries can pass, by where they lie.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
    /// Points near the place.
    Near,
    /// Those containing the place.
    Around,
    /// Those the place contains.
    Inside,
    /// Those with a point in common with it.
    Touching,
}

impl Side {
    fn of(test: &MapTest) -> Self {
        match test {
            MapTest::Near { .. } => Side::Near,
            MapTest::Relates {
                relation,
                shape_first,
            } => match (relation, shape_first) {
                (Function::GeofSfContains, true) | (Function::GeofSfWithin, false) => Side::Around,
                (Function::GeofSfWithin, true) | (Function::GeofSfContains, false) => Side::Inside,
                _ => Side::Touching,
            },
        }
    }
}

/// The map order of one property in one graph, with the novelty over it.
struct Source {
    store: Arc<BinaryIndexStore>,
    tree: GraphTree,
    g_id: GraphId,
    /// None when neither the index nor novelty has the property.
    p_id: Option<u32>,
    ops: SharedOverlayOps,
    terms: DictOverlay,
}

/// The search of one batch of the child's rows, read a piece at a time.
struct Work {
    input: Batch,
    places: Vec<Place>,
    wanted: Wanted,
    reads: VecDeque<Read>,
    cursor: Option<(BinaryCursor, Read)>,
    /// What was read and is still to be tested and bound, by shape.
    hits: VecDeque<Hit>,
    /// The shapes met, each with its place: one has a row per cell.
    seen: FxHashSet<(u32, u64, u64)>,
}

/// The geometry one row of the child is searched for.
#[derive(Clone)]
struct Place {
    row: usize,
    /// The one geometry of all rows. Those of a batch's own rows would be
    /// hundreds of megabytes, and are read as they are tested.
    shape: Option<Arc<Shape>>,
    point: Option<GeoPointBits>,
}

/// Rows of one type to read together.
#[derive(Clone)]
struct Read {
    o_type: OType,
    /// The first and last cell of each run of cells wanted, in order.
    cells: Arc<[(u64, u64)]>,
}

impl Read {
    fn wants(&self, cell: u64) -> bool {
        let i = self.cells.partition_point(|&(_, last)| last < cell);
        self.cells.get(i).is_some_and(|&(first, _)| first <= cell)
    }
}

/// What the places want of the map.
#[derive(Default)]
struct Wanted {
    /// Cells wanted with all the cells in them.
    whole: FxHashMap<u64, Vec<Asked>>,
    /// The heights of those, as bits.
    heights: u32,
    /// Cells wanted for their own rows alone, those around a place.
    alone: FxHashMap<u64, Vec<Asked>>,
}

/// A place's wish for a cell.
#[derive(Clone, Copy)]
struct Asked {
    place: u32,
    /// In `whole`, the place contains all of the cell. In `alone`, the place
    /// has a point well inside the cell, or is one there.
    sure: bool,
}

/// A geometry that may pass, for a place.
struct Hit {
    place: u32,
    s_id: u64,
    value: Value,
    /// It passes; if not, that is still to be tested.
    sure: bool,
    distance: f64,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Value {
    Point(u64),
    Shape(u32),
}

impl MapSearchOperator {
    /// `downstream` is what later operators read, when known.
    pub fn new(
        child: BoxedOperator,
        pattern: MapSearchPattern,
        downstream: Option<&[VarId]>,
    ) -> Self {
        let mut schema = child.schema().to_vec();
        for var in pattern.produced_vars() {
            debug_assert!(!schema.contains(&var), "a map search binds {var:?} itself");
            schema.push(var);
        }
        Self {
            child,
            side: Side::of(&pattern.test),
            out_schema: compute_trimmed_vars(&schema, downstream),
            schema: schema.into(),
            pattern,
            datatypes: WellKnownDatatypes::new(),
            source: None,
            work: None,
            state: OperatorState::Created,
        }
    }

    /// Whether the geometry `shape` passes against a place of `work`, and its
    /// distance.
    fn passes(
        &self,
        shape: &Shape,
        work: &Work,
        place: u32,
        ctx: &ExecutionContext<'_>,
    ) -> Result<Option<f64>> {
        let place = &work.places[place as usize];
        match &self.pattern.test {
            MapTest::Near { meters, closed, .. } => {
                let (Some(a), Some(b)) = (shape.as_point(), place.point) else {
                    return Ok(None);
                };
                let away = distance(a, b);
                Ok((away < *meters || *closed && away == *meters).then_some(away))
            }
            MapTest::Relates {
                relation,
                shape_first,
            } => {
                let place = match &place.shape {
                    Some(shape) => Arc::clone(shape),
                    None => {
                        let view = work.input.row_view(place.row).expect("a row of the batch");
                        geometry_of(&self.pattern.place, &view, Some(ctx))?
                            .expect("the geometry the search was planned with")
                    }
                };
                let (a, b) = match shape_first {
                    true => (shape, &*place),
                    false => (&*place, shape),
                };
                Ok(relates(relation, a, b)?.then_some(0.0))
            }
        }
    }

    /// What to read for a batch of the child's rows.
    fn plan(&self, source: &Source, input: Batch, ctx: &ExecutionContext<'_>) -> Result<Work> {
        let mut places: Vec<Place> = Vec::new();
        let mut wanted = Wanted::default();
        // One geometry for all rows is worked out once.
        let constant = self.pattern.place.referenced_vars().is_empty();
        let mut cells = Vec::new();
        for row in 0..input.len() {
            let place = match places.first() {
                Some(first) if constant => Place {
                    row,
                    ..first.clone()
                },
                _ => {
                    let view = input.row_view(row).expect("a row of the batch");
                    let Some(shape) = geometry_of(&self.pattern.place, &view, Some(ctx))? else {
                        if constant {
                            break;
                        }
                        continue;
                    };
                    cells = place_cells(&self.pattern.test, &shape, constant);
                    Place {
                        row,
                        point: shape.as_point(),
                        shape: constant.then_some(shape),
                    }
                }
            };
            wanted.add(
                places.len() as u32,
                self.side,
                &cells,
                place.point.is_some(),
            );
            places.push(place);
        }
        let reads = self.reads(source, &wanted);
        Ok(Work {
            input,
            places,
            wanted,
            reads,
            cursor: None,
            hits: VecDeque::new(),
            seen: FxHashSet::default(),
        })
    }

    fn reads(&self, source: &Source, wanted: &Wanted) -> VecDeque<Read> {
        let whole = |&id: &u64| Cell::from_id(id).map(|cell| (cell.first(), cell.last()));
        let mut shapes: Vec<(u64, u64)> = wanted.whole.keys().filter_map(whole).collect();
        // A point is around nothing but itself.
        let mut points = shapes.clone();
        for &cell in wanted.alone.keys() {
            shapes.push((cell, cell));
            if Cell::from_id(cell).is_some_and(|cell| cell.height() == 0) {
                points.push((cell, cell));
            }
        }
        let mut reads = source.runs(OType::GEO_POINT, joined(points));
        reads.extend(source.runs(OType::MAP_CELL, joined(shapes)));
        reads.into()
    }

    /// The geometry in one row of the map order, for each place it may pass.
    fn meet(
        &self,
        work: &mut Work,
        o_type: OType,
        (s_id, o_key, o_i): (u64, u64, u64),
        hits: &mut Vec<Hit>,
        ctx: &ExecutionContext<'_>,
    ) -> Result<()> {
        let Some(cell) = Cell::from_id(o_key) else {
            return Err(QueryError::Internal(format!("{o_key} is no map cell")));
        };
        if let (true, Some(at)) = (o_type == OType::GEO_POINT, cell.as_point()) {
            let shape = Shape::from(at);
            for asked in work.wanted.at(cell) {
                let sure = asked.sure && self.side != Side::Near;
                let passed = match sure {
                    true => Some(0.0),
                    false => self.passes(&shape, work, asked.place, ctx)?,
                };
                hits.extend(passed.map(|distance| Hit {
                    place: asked.place,
                    s_id,
                    value: Value::Point(at.as_u64()),
                    sure: true,
                    distance,
                }));
            }
            return Ok(());
        }
        let shape = ShapeRef::unpack(o_i);
        let mut met = Vec::new();
        for (whole, asked) in work.wanted.whole_at(cell) {
            let sure = match self.side {
                // Only a point has a distance, and its cell is the smallest.
                Side::Near if cell.height() > 0 => continue,
                Side::Touching => asked.sure && (shape.inside || cell.clear_within(whole)),
                _ => false,
            };
            met.push((asked.place, sure));
        }
        for asked in work.wanted.alone.get(&o_key).into_iter().flatten() {
            // What the shape contains all of has the place's point in it.
            let sure = shape.inside
                && asked.sure
                && match self.side {
                    Side::Touching => true,
                    Side::Around => work.places[asked.place as usize].point.is_some(),
                    _ => false,
                };
            met.push((asked.place, sure));
        }
        for (place, sure) in met {
            // Its place in a list tells one fact from another; the cell and
            // whether that is inside do not.
            if work.seen.insert((place, s_id, o_i & !1)) {
                hits.push(Hit {
                    place,
                    s_id,
                    value: Value::Shape(shape.string_id),
                    sure,
                    distance: 0.0,
                });
            }
        }
        Ok(())
    }

    /// Read on until there is a batch of rows, or nothing more to read.
    fn read(
        &self,
        source: &Source,
        work: &mut Work,
        ctx: &ExecutionContext<'_>,
    ) -> Result<VecDeque<Hit>> {
        let mut hits = Vec::new();
        while hits.len() < BATCH_ROWS {
            let Some((cursor, read)) = &mut work.cursor else {
                let Some(read) = work.reads.pop_front() else {
                    break;
                };
                work.cursor = source.cursor(&read, ctx).map(|cursor| (cursor, read));
                continue;
            };
            ctx.check_cancelled()?;
            let read = read.clone();
            let Some(batch) = cursor
                .next_batch()
                .map_err(|e| QueryError::from_io("map search cursor", e))?
            else {
                work.cursor = None;
                continue;
            };
            for i in 0..batch.row_count {
                let o_key = batch.o_key.get(i);
                // A leaflet also has rows between the cells wanted.
                if read.wants(o_key) {
                    let row = (
                        batch.s_id.get(i),
                        o_key,
                        batch.o_i.get_or(i, LIST_INDEX_NONE),
                    );
                    self.meet(work, read.o_type, row, &mut hits, ctx)?;
                }
            }
        }
        Ok(hits.into())
    }

    /// Test what the map did not settle, then bind what passed: all of `hits`,
    /// or as many as fill a batch.
    async fn bind(
        &self,
        source: &Source,
        work: &Work,
        hits: &mut VecDeque<Hit>,
        ctx: &ExecutionContext<'_>,
    ) -> Result<Batch> {
        let out = effective_schema(&self.out_schema, &self.schema);
        // A column nothing reads is not made: a boundary's text is long.
        let made: Vec<usize> = (0..self.schema.len())
            .filter(|&i| out.contains(&self.schema[i]))
            .collect();
        let checked = !all_facts_readable(ctx);
        let valued = checked || out.contains(&self.pattern.shape_var);
        let mut columns: Vec<Vec<Binding>> = vec![Vec::new(); made.len()];
        let mut rows = 0;
        let mut text: Option<(u32, String)> = None;
        let mut shape: Option<(u32, Option<Arc<Shape>>)> = None;
        let mut bytes = 0;
        while bytes < BATCH_BYTES {
            let Some(hit) = hits.pop_front() else { break };
            if let Value::Shape(id) = hit.value {
                if (valued || !hit.sure) && text.as_ref().is_none_or(|(held, _)| *held != id) {
                    ctx.check_cancelled()?;
                    text = Some((id, source.text(id)?));
                }
            }
            let mut away = hit.distance;
            if let (false, Value::Shape(id), Some((_, text))) = (hit.sure, hit.value, &text) {
                if shape.as_ref().is_none_or(|(held, _)| *held != id) {
                    shape = Some((id, ctx.shape_cache.shape(text)));
                }
                let Some((_, Some(shape))) = &shape else {
                    continue;
                };
                match self.passes(shape, work, hit.place, ctx)? {
                    Some(distance) => away = distance,
                    None => continue,
                }
            }
            let subject = source
                .terms
                .resolve_subject_sid(hit.s_id)
                .map_err(|e| QueryError::from_io("map search subject", e))?;
            let mut value = match (hit.value, &text) {
                (Value::Point(at), _) => Some(FlakeValue::GeoPoint(GeoPointBits(at))),
                (Value::Shape(_), Some((_, text))) if valued => {
                    bytes += text.len();
                    Some(FlakeValue::String(text.clone()))
                }
                _ => None,
            };
            // The map is read past the filter a scan puts each fact through.
            if let (true, Some(value)) = (checked, &value) {
                if !fact_readable(ctx, &subject, &self.pattern.predicate, value).await? {
                    continue;
                }
            }
            let row = work.places[hit.place as usize].row;
            let kept = self.child.schema().len();
            for (column, &i) in columns.iter_mut().zip(&made) {
                // As `produced_vars` lists them, after the child's.
                column.push(match i.checked_sub(kept) {
                    None => work.input.column_by_idx(i).expect("a child's column")[row].clone(),
                    Some(0) => Binding::sid(subject.clone()),
                    Some(1) => value.take().map_or(Binding::Unbound, |value| {
                        Binding::lit(value, self.datatypes.geo_wkt_literal.clone())
                    }),
                    Some(_) => {
                        Binding::lit(FlakeValue::Double(away), self.datatypes.xsd_double.clone())
                    }
                });
            }
            rows += 1;
        }
        if columns.is_empty() {
            return Ok(Batch::empty_schema_with_len(rows));
        }
        Ok(Batch::new(out.into(), columns)?)
    }
}

impl Wanted {
    fn add(&mut self, place: u32, side: Side, cells: &[(Cell, bool)], is_point: bool) {
        if side == Side::Around {
            for &(cell, _) in cells {
                for around in std::iter::once(cell).chain(cell.ancestors()) {
                    let asked = Asked { place, sure: true };
                    self.alone.entry(around.id()).or_default().push(asked);
                }
            }
            return;
        }
        let mut around: FxHashMap<Cell, bool> = FxHashMap::default();
        for &(cell, inside) in cells {
            self.heights |= 1 << cell.height();
            let asked = Asked {
                place,
                sure: inside,
            };
            self.whole.entry(cell.id()).or_default().push(asked);
            if side != Side::Near {
                for outer in cell.ancestors() {
                    *around.entry(outer).or_default() |=
                        inside || is_point || cell.clear_within(outer);
                }
            }
        }
        for (cell, sure) in around {
            let asked = Asked { place, sure };
            self.alone.entry(cell.id()).or_default().push(asked);
        }
    }

    /// The wishes for the cells `cell` lies in, itself among them.
    fn whole_at(&self, cell: Cell) -> impl Iterator<Item = (Cell, Asked)> + '_ {
        let mut heights = self.heights >> cell.height() << cell.height();
        std::iter::from_fn(move || {
            let height = (heights != 0).then(|| heights.trailing_zeros())?;
            heights &= heights - 1;
            Some(cell.at_height(height))
        })
        .flat_map(|outer| {
            let asked = self.whole.get(&outer.id()).into_iter().flatten();
            asked.map(move |&asked| (outer, asked))
        })
    }

    /// The wishes a stored point answers.
    fn at(&self, cell: Cell) -> impl Iterator<Item = Asked> + '_ {
        let alone = self.alone.get(&cell.id()).into_iter().flatten();
        self.whole_at(cell).map(|(_, asked)| asked).chain(
            // A place is asked for alone only around itself.
            alone.map(|&asked| Asked {
                sure: false,
                ..asked
            }),
        )
    }
}

impl Source {
    fn open(ctx: &ExecutionContext<'_>, predicate: &Sid) -> Result<Self> {
        // The planner makes a map search only for a scope that reads exactly
        // one graph through its binary index (`planning.reads_one_graph_index`,
        // the same definition as this check). It has no fallback to the
        // patterns it replaced, so any other scope is refused rather than
        // answered from another graph's index.
        let store = match ctx.binary_store() {
            Some(store) if ctx.has_binary_store() && store.has_map() => Arc::clone(store),
            _ => {
                debug_assert!(false, "a map search where no one graph's map is read");
                return Err(QueryError::Internal(
                    "a map search reads one graph's index; the scope does not".to_string(),
                ));
            }
        };
        if ctx.to_t < store.base_t() {
            return Err(QueryError::TimeRangeNotCovered {
                requested_t: ctx.to_t,
                base_t: store.base_t(),
            });
        }
        let g_id = ctx.binary_g_id;
        let novelty = ctx
            .dict_novelty()
            .cloned()
            .unwrap_or_else(|| Arc::new(DictNovelty::new_uninitialized()));
        let terms = DictOverlay::new(ctx.terms().graph_view_in(&store, g_id), novelty);
        let ops = match ctx.overlay {
            Some(_) => map_ops(ctx, &store, &terms, predicate)?,
            None => Vec::new().into(),
        };
        Ok(Self {
            // A property only novelty has goes by the id its ops were given.
            p_id: store
                .sid_to_p_id(predicate)
                .or_else(|| ops.first().map(|op| op.p_id)),
            // A graph first written after the index was built has no tree; all
            // it holds is in the ops.
            tree: store
                .graph_tree(g_id, RunSortOrder::Cell)
                .unwrap_or_else(|| GraphTree {
                    branch: Arc::new(BranchManifest { leaves: Vec::new() }),
                    order: RunSortOrder::Cell,
                    g_filter: None,
                }),
            store,
            g_id,
            ops,
            terms,
        })
    }

    fn text(&self, string_id: u32) -> Result<String> {
        self.terms
            .resolve_string_value(string_id)
            .map_err(|e| QueryError::from_io("map search shape", e))
    }

    /// The reads that find the rows of `cells`, in order: those in one leaf, or
    /// in leaves side by side, are read together, so that no leaf is read for
    /// each cell anew.
    fn runs(&self, o_type: OType, cells: Vec<(u64, u64)>) -> Vec<Read> {
        let Some(p_id) = self.p_id else {
            return Vec::new();
        };
        let cmp = cmp_v2_for_order(self.tree.order);
        let mut runs: Vec<(usize, Vec<(u64, u64)>)> = Vec::new();
        for (first, last) in cells {
            let [min, max] = bounds(self.g_id, p_id, o_type, first, last);
            let leaves = self.tree.branch.find_leaves_in_range(&min, &max, cmp);
            match runs.last_mut() {
                Some((end, run)) if leaves.start <= *end => {
                    *end = leaves.end.max(*end);
                    run.push((first, last));
                }
                _ => runs.push((leaves.end, vec![(first, last)])),
            }
        }
        runs.into_iter()
            .map(|(_, run)| Read {
                o_type,
                cells: run.into(),
            })
            .collect()
    }

    /// A cursor over the rows of `read`; none if there can be none.
    fn cursor(&self, read: &Read, ctx: &ExecutionContext<'_>) -> Option<BinaryCursor> {
        let p_id = self.p_id?;
        let (&(first, _), &(_, last)) = (read.cells.first()?, read.cells.last()?);
        let [min, max] = bounds(self.g_id, p_id, read.o_type, first, last);
        let mut output = ColumnSet::EMPTY;
        [ColumnId::SId, ColumnId::OKey, ColumnId::OI]
            .into_iter()
            .for_each(|column| output.insert(column));
        let mut cursor = BinaryCursor::new(
            Arc::clone(&self.store),
            self.tree.order,
            Arc::clone(&self.tree.branch),
            &min,
            &max,
            BinaryFilter {
                p_id: Some(p_id),
                o_type: Some(read.o_type.as_u16()),
                g_id: self.tree.g_filter,
                ..BinaryFilter::default()
            },
            ColumnProjection {
                output,
                internal: ColumnSet::EMPTY,
            },
        )
        .with_tracker(ctx.tracker.clone());
        cursor.set_to_t(ctx.to_t);
        let (start, end) = overlay_window_for_range(&self.ops, &min, &max, self.tree.order);
        if start == end && cursor.leaf_count() == 0 {
            return None;
        }
        cursor.set_overlay_ops_window(Arc::clone(&self.ops), start, end);
        cursor.set_wanted_ranges(Arc::clone(&read.cells));
        Some(cursor)
    }
}

/// The cells of a place: each with whether the place contains all of it.
///
/// More cells save exact tests, and take time to work out: worth it for the
/// `only` place of a search, not for each of thousands.
fn place_cells(test: &MapTest, place: &Shape, only: bool) -> Vec<(Cell, bool)> {
    match (Side::of(test), test) {
        (_, MapTest::Near { meters, .. }) => place
            .as_point()
            .into_iter()
            .flat_map(|at| cells_near(at, *meters))
            .map(|cell| (cell, false))
            .collect(),
        // What contains the place contains each of its points: one tells
        // where to look.
        (Side::Around, _) => place
            .geometry()
            .coords_iter()
            .next()
            .and_then(|c| GeoPointBits::new(c.y, c.x))
            .map(|at| (Cell::of_point(at), false))
            .into_iter()
            .collect(),
        _ => {
            let place = place.geometry();
            let most = if only { 512 } else { 32 };
            cover(place, (place.coords_count() / 4).clamp(32, most))
                .into_iter()
                .map(|covered| (covered.cell, covered.inside))
                .collect()
        }
    }
}

/// `ranges` of cells in order, with those that meet made one.
fn joined(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.sort_unstable();
    let mut joined: Vec<(u64, u64)> = Vec::new();
    for (first, next) in ranges {
        match joined.last_mut() {
            // Neighbours make one: the smallest cells' ids are odd.
            Some((_, last)) if first <= *last + 2 => *last = next.max(*last),
            _ => joined.push((first, next)),
        }
    }
    joined
}

/// The least and greatest keys of a property's rows of one type whose cells are
/// from `first` to `last`.
fn bounds(g_id: GraphId, p_id: u32, o_type: OType, first: u64, last: u64) -> [RunRecordV2; 2] {
    let key = |s_id, o_key, o_i, t| RunRecordV2 {
        s_id: SubjectId::from_u64(s_id),
        p_id,
        o_type: o_type.as_u16(),
        o_key,
        o_i,
        t,
        g_id,
    };
    [key(0, first, 0, 0), key(u64::MAX, last, u64::MAX, u32::MAX)]
}

/// A graph, and the index it is read from.
pub type MapIndex = (Arc<BinaryIndexStore>, GraphId);

/// About how many rows `indexes` hold where `pattern` looks, by the sizes of
/// their leaves; at least one. The larger cells around the place hold few, and
/// a place known only as the query runs is not counted.
pub fn estimated_rows(pattern: &MapSearchPattern, indexes: &[MapIndex]) -> f64 {
    let place = match Side::of(&pattern.test) {
        Side::Around => None,
        _ => geometry_of(&pattern.place, &EmptyRow, None).ok().flatten(),
    };
    let Some(place) = place else {
        return 1.0;
    };
    let cells = place_cells(&pattern.test, &place, true);
    let ranges = joined(
        cells
            .iter()
            .map(|(cell, _)| (cell.first(), cell.last()))
            .collect(),
    );
    let mut rows = 0.0;
    for (store, g_id) in indexes {
        let tree = store.graph_tree(*g_id, RunSortOrder::Cell);
        let (Some(tree), Some(p_id)) = (tree, store.sid_to_p_id(&pattern.predicate)) else {
            continue;
        };
        for o_type in [OType::GEO_POINT, OType::MAP_CELL] {
            for &(first, last) in &ranges {
                let [min, max] = bounds(*g_id, p_id, o_type, first, last);
                let leaves =
                    tree.branch
                        .find_leaves_in_range(&min, &max, cmp_v2_for_order(tree.order));
                rows += tree.branch.leaves[leaves]
                    .iter()
                    .map(|leaf| leaf.row_count as f64 * share(leaf, &min, &max))
                    .sum::<f64>();
            }
        }
    }
    rows.max(1.0)
}

/// The share of a leaf's cells that are between two keys of one property and
/// type, as if its rows were spread evenly.
fn share(leaf: &LeafEntry, min: &RunRecordV2, max: &RunRecordV2) -> f64 {
    let like = |key: &RunRecordV2| (key.p_id, key.o_type) == (min.p_id, min.o_type);
    let first = like(&leaf.first_key).then_some(leaf.first_key.o_key);
    let last = like(&leaf.last_key).then_some(leaf.last_key.o_key);
    let (first, last) = (first.unwrap_or(0), last.unwrap_or(u64::MAX));
    let within = max.o_key.min(last).saturating_sub(min.o_key.max(first));
    (within as f64 + 1.0) / ((last - first) as f64 + 1.0)
}

/// The property's novelty as rows of the map order, derived from its facts' ops
/// and kept as long as those are.
fn map_ops(
    ctx: &ExecutionContext<'_>,
    store: &Arc<BinaryIndexStore>,
    terms: &DictOverlay,
    predicate: &Sid,
) -> Result<SharedOverlayOps> {
    let g_id = ctx.binary_g_id;
    let wkt_literal = &WellKnownDatatypes::new().geo_wkt_literal;
    let ops = cached_ops_entry(ctx, store, g_id, RunSortOrder::Cell, predicate, || {
        let facts = translate_predicate_overlay(ctx, store, g_id, RunSortOrder::Post, predicate)?;
        let Some(facts) = facts else {
            return Ok(None);
        };
        // What has no id yet may be left out only if it is no geometry.
        if facts.untranslated.iter().any(|f| f.dt == *wkt_literal) {
            return Ok(None);
        }
        let to_io = |e| QueryError::from_io("map search novelty", e);
        let mut shapes =
            ShapeCells::of_type(store.find_dt_id(wkt_literal).map(OType::customer_datatype));
        let mut rows = Vec::with_capacity(facts.ops.len());
        for op in facts.ops.iter() {
            if let Some(id) = shapes.shape_of(op.o_type, op.o_key) {
                if !shapes.contains(id) {
                    let text = terms.resolve_string_value(id).map_err(to_io)?;
                    shapes.insert(id, shape_cells(&text));
                }
            }
            let fact = RunRecordV2 {
                s_id: SubjectId::from_u64(op.s_id),
                p_id: op.p_id,
                o_type: op.o_type,
                o_key: op.o_key,
                o_i: op.o_i,
                t: 0,
                g_id: op.g_id,
            };
            shapes
                .rows(&fact, |row| {
                    rows.push(OverlayOp {
                        o_type: row.o_type,
                        o_key: row.o_key,
                        o_i: row.o_i,
                        ..*op
                    });
                    io::Result::Ok(())
                })
                .map_err(to_io)?;
        }
        sort_overlay_ops(&mut rows, RunSortOrder::Cell);
        Ok(Some(rows.into()))
    })?;
    ops.ok_or_else(|| {
        QueryError::Internal("a map search could not read what was just written".to_string())
    })
}

/// The cells of a shape in novelty, by its text. Every commit makes the ops
/// anew, and covering a boundary takes milliseconds.
fn shape_cells(text: &str) -> PackedCells {
    /// Shapes kept, of at most 128 cells each: under 20 MB.
    const KEPT: std::num::NonZeroUsize = std::num::NonZeroUsize::new(16 * 1024).unwrap();
    type Kept = lru::LruCache<[u8; 32], PackedCells>;
    static CELLS: OnceLock<Mutex<Kept>> = OnceLock::new();
    let kept = CELLS.get_or_init(|| Mutex::new(lru::LruCache::new(KEPT)));
    let key: [u8; 32] = Sha256::digest(text).into();
    if let Some(cells) = kept.lock().get(&key) {
        return cells.clone();
    }
    let cells = cells_of(text);
    kept.lock().put(key, cells.clone());
    cells
}

#[async_trait]
impl Operator for MapSearchOperator {
    fn plan_children(&self) -> Vec<crate::plan_node::PlanChild<'_>> {
        vec![crate::plan_node::PlanChild::child(self.child.as_ref())]
    }
    fn children_mut(&mut self) -> Vec<&mut BoxedOperator> {
        vec![&mut self.child]
    }
    fn schema(&self) -> &[VarId] {
        effective_schema(&self.out_schema, &self.schema)
    }

    async fn open(&mut self, ctx: &ExecutionContext<'_>) -> Result<()> {
        self.child.open(ctx).await?;
        self.source = Some(Source::open(ctx, &self.pattern.predicate)?);
        self.work = None;
        self.state = OperatorState::Open;
        Ok(())
    }

    async fn next_batch(&mut self, ctx: &ExecutionContext<'_>) -> Result<Option<Batch>> {
        while self.state == OperatorState::Open {
            let source = self.source.as_ref().expect("an open search has its source");
            let Some(mut work) = self.work.take() else {
                match self.child.next_batch(ctx).await? {
                    Some(input) => self.work = Some(self.plan(source, input, ctx)?),
                    None => self.state = OperatorState::Exhausted,
                }
                continue;
            };
            let mut hits = std::mem::take(&mut work.hits);
            if hits.is_empty() {
                hits = self.read(source, &mut work, ctx)?;
                // Each shape is read once, for all the places it is tested against.
                hits.make_contiguous()
                    .sort_by_key(|hit| (hit.value, hit.place));
            }
            let batch = self.bind(source, &work, &mut hits, ctx).await?;
            work.hits = hits;
            if work.cursor.is_some() || !work.reads.is_empty() || !work.hits.is_empty() {
                self.work = Some(work);
            }
            if !batch.is_empty() {
                return Ok(Some(batch));
            }
        }
        Ok(None)
    }

    fn close(&mut self) {
        self.child.close();
        self.source = None;
        self.work = None;
        self.state = OperatorState::Closed;
    }

    fn estimated_rows(&self) -> Option<usize> {
        Some(self.pattern.rows as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fluree_db_core::ContentId;
    use fluree_db_core::ContentKind;

    #[test]
    fn runs_of_cells_that_meet_are_read_as_one() {
        let cells = vec![(21, 29), (1, 9), (11, 11), (5, 7), (15, 17)];
        let read = Read {
            o_type: OType::MAP_CELL,
            cells: joined(cells).into(),
        };
        assert_eq!(*read.cells, [(1, 11), (15, 17), (21, 29)]);
        let wanted: Vec<u64> = (0..32).filter(|&cell| read.wants(cell)).collect();
        let runs = (1..=11).chain(15..=17).chain(21..=29);
        assert_eq!(wanted, runs.collect::<Vec<_>>());
    }

    #[test]
    fn a_leaf_counts_by_the_share_of_its_cells_searched() {
        let key = |p_id, o_type, cell| bounds(0, p_id, o_type, cell, cell)[0];
        let leaf = |first_key, last_key| LeafEntry {
            first_key,
            last_key,
            row_count: 1,
            leaf_cid: ContentId::new(ContentKind::IndexLeaf, b"leaf"),
            sidecar_cid: None,
        };
        let of = |leaf: &LeafEntry, first, last| {
            let [min, max] = bounds(0, 1, OType::MAP_CELL, first, last);
            share(leaf, &min, &max)
        };
        let own = |cell| key(1, OType::MAP_CELL, cell);
        let near = |a: f64, b: f64| assert!((a - b).abs() < 0.01, "{a} is not {b}");
        near(of(&leaf(own(1000), own(1999)), 0, 5000), 1.0);
        near(of(&leaf(own(1000), own(1999)), 1500, 5000), 0.5);
        near(of(&leaf(own(1000), own(1999)), 1500, 1500), 0.0);
        near(of(&leaf(own(7), own(7)), 7, 7), 1.0);
        // Begun by another type's rows, ended by another property's.
        let mixed = leaf(key(1, OType::GEO_POINT, 9), key(2, OType::GEO_POINT, 9));
        near(of(&mixed, 0, u64::MAX / 2), 0.5);
    }
}
