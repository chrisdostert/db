//! Geospatial function implementations
//!
//! Implements OGC GeoSPARQL functions: geof:distance, geof:sfContains,
//! geof:sfWithin, geof:sfIntersects, geof:intersection, geof:metricArea,
//! geof:metricLength

use crate::binding::{Binding, RowAccess};
use crate::context::ExecutionContext;
use crate::error::{QueryError, Result};
use crate::ir::{Expression, Function};
use crate::parse::UnresolvedDatatypeConstraint;
use fluree_db_core::geo::haversine_distance;
use fluree_db_core::{FlakeValue, GeoPointBits, Sid};
use fluree_db_spatial::cells::write_wkt;
use fluree_db_spatial::shape::Shape;
use std::sync::{Arc, Mutex, PoisonError};

use super::helpers::check_arity;
use super::value::ComparableValue;

/// The shapes a query read last, by their text: the next row, and the next
/// function of the same row, mostly ask about one of them again, and reading
/// a boundary takes milliseconds.
#[derive(Clone, Default)]
pub struct ShapeCache(Arc<Mutex<KeptShapes>>);

struct KeptShapes {
    by_text: lru::LruCache<Box<str>, Option<Arc<Shape>>>,
    /// Of all the texts.
    bytes: usize,
}

impl Default for KeptShapes {
    fn default() -> Self {
        Self {
            by_text: lru::LruCache::unbounded(),
            bytes: 0,
        }
    }
}

impl ShapeCache {
    /// Text kept; a shape takes about four times its text's memory.
    const KEPT_BYTES: usize = 32 << 20;

    /// The shape `text` gives, if it is one.
    pub fn shape(&self, text: &str) -> Option<Arc<Shape>> {
        let kept = || self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(shape) = kept().by_text.get(text) {
            return shape.clone();
        }
        let shape = Shape::parse(text).map(Arc::new);
        let mut kept = kept();
        if kept.by_text.put(text.into(), shape.clone()).is_none() {
            kept.bytes += text.len();
        }
        while kept.bytes > Self::KEPT_BYTES {
            let Some((oldest, _)) = kept.by_text.pop_lru() else {
                break;
            };
            kept.bytes -= oldest.len();
        }
        shape
    }
}

/// `geof:distance`: the great-circle distance between two points, in meters.
///
/// An argument that is unbound or no point has no answer, as in
/// [`eval_geof_relation`].
pub fn eval_geof_distance<R: RowAccess>(
    args: &[Expression],
    row: &R,
    ctx: Option<&ExecutionContext<'_>>,
) -> Result<Option<ComparableValue>> {
    check_arity(args, 2, "geof:distance")?;
    let Some(a) = geometry_of(&args[0], row, ctx)?.and_then(|shape| shape.as_point()) else {
        return Ok(None);
    };
    let Some(b) = geometry_of(&args[1], row, ctx)?.and_then(|shape| shape.as_point()) else {
        return Ok(None);
    };
    Ok(Some(ComparableValue::Double(distance(a, b))))
}

/// The distance between two points, in meters.
pub(crate) fn distance(a: GeoPointBits, b: GeoPointBits) -> f64 {
    haversine_distance(a.lat(), a.lng(), b.lat(), b.lng())
}

/// `geof:sfContains`, `geof:sfWithin` and `geof:sfIntersects`: the OGC Simple
/// Features relation between two geometries, on their CRS84 coordinates.
///
/// An argument that is unbound or no geometry has no answer (a SPARQL type
/// error), so one malformed value never fails the query reading it.
pub fn eval_geof_relation<R: RowAccess>(
    func: &Function,
    args: &[Expression],
    row: &R,
    ctx: Option<&ExecutionContext<'_>>,
) -> Result<Option<ComparableValue>> {
    check_arity(
        args,
        2,
        "geof:sfContains, geof:sfWithin and geof:sfIntersects",
    )?;
    let Some(a) = geometry_of(&args[0], row, ctx)? else {
        return Ok(None);
    };
    let Some(b) = geometry_of(&args[1], row, ctx)? else {
        return Ok(None);
    };
    Ok(Some(ComparableValue::Bool(relates(func, &a, &b)?)))
}

/// Whether `a` stands to `b` as the relation `func` says.
pub(crate) fn relates(func: &Function, a: &Shape, b: &Shape) -> Result<bool> {
    match func {
        Function::GeofSfContains => Ok(a.contains(b)),
        Function::GeofSfWithin => Ok(b.contains(a)),
        Function::GeofSfIntersects => Ok(a.intersects(b)),
        other => Err(QueryError::Internal(format!(
            "{other:?} is not a geometry relation"
        ))),
    }
}

/// `geof:intersection`, a `geo:wktLiteral`, `geof:metricArea`, in square
/// meters on the WGS 84 ellipsoid, and `geof:metricLength`, in meters along it.
///
/// No answer where an argument has none, as in [`eval_geof_relation`], and
/// for the intersection of two lines and the length of what has an area,
/// which are not supported.
pub fn eval_geof_shape<R: RowAccess>(
    func: &Function,
    args: &[Expression],
    row: &R,
    ctx: Option<&ExecutionContext<'_>>,
) -> Result<Option<ComparableValue>> {
    Ok(match func {
        Function::GeofIntersection => {
            shared_by(args, row, ctx)?.map(|shape| match shape.as_point() {
                Some(point) => ComparableValue::GeoPoint(point),
                None => ComparableValue::TypedLiteral {
                    val: FlakeValue::String(write_wkt(shape.geometry())),
                    dtc: Some(UnresolvedDatatypeConstraint::Explicit(
                        fluree_vocab::geo::WKT_LITERAL.into(),
                    )),
                },
            })
        }
        Function::GeofMetricArea => {
            check_arity(args, 1, "geof:metricArea")?;
            geometry_of(&args[0], row, ctx)?.map(|shape| ComparableValue::Double(shape.area()))
        }
        Function::GeofMetricLength => {
            check_arity(args, 1, "geof:metricLength")?;
            geometry_of(&args[0], row, ctx)?
                .and_then(|shape| shape.length())
                .map(ComparableValue::Double)
        }
        other => {
            return Err(QueryError::Internal(format!(
                "{other:?} makes no geometry and measures none"
            )))
        }
    })
}

/// What the two geometries `args` give share.
fn shared_by<R: RowAccess>(
    args: &[Expression],
    row: &R,
    ctx: Option<&ExecutionContext<'_>>,
) -> Result<Option<Arc<Shape>>> {
    check_arity(args, 2, "geof:intersection")?;
    let Some(a) = geometry_of(&args[0], row, ctx)? else {
        return Ok(None);
    };
    let Some(b) = geometry_of(&args[1], row, ctx)? else {
        return Ok(None);
    };
    Ok(a.intersection(&b))
}

/// The geometry `expr` gives: a `geo:wktLiteral`, or WKT written in the query
/// as a plain string. Plain text in the data is text, which no index of
/// geometries holds.
pub(crate) fn geometry_of<R: RowAccess>(
    expr: &Expression,
    row: &R,
    ctx: Option<&ExecutionContext<'_>>,
) -> Result<Option<Arc<Shape>>> {
    // One geometry made for another function is given as it is, not as text.
    if let Expression::Call {
        func: Function::GeofIntersection,
        args,
    } = expr
    {
        return shared_by(args, row, ctx);
    }
    let shape = |text: &str| match ctx {
        Some(ctx) => ctx.shape_cache.shape(text),
        None => Shape::parse(text).map(Arc::new),
    };
    // A variable's datatype is read from its binding: a literal still in the
    // index's encoding evaluates to its text alone.
    let is_wkt = match expr {
        Expression::Const(_) => true,
        Expression::Var(var) => match row.get(*var) {
            Some(Binding::Lit {
                val: FlakeValue::String(wkt),
                dtc,
                ..
            }) => {
                let is_wkt = is_wkt_literal(dtc.datatype());
                return Ok(is_wkt.then(|| shape(wkt)).flatten());
            }
            Some(Binding::Lit { dtc, .. }) => is_wkt_literal(dtc.datatype()),
            Some(Binding::EncodedLit { dt_id, .. }) => ctx
                .and_then(|ctx| ctx.binary_store())
                .and_then(|store| store.dt_sids().get(usize::from(*dt_id)))
                .is_some_and(is_wkt_literal),
            _ => false,
        },
        _ => false,
    };
    Ok(match expr.eval_to_comparable(row, ctx)? {
        Some(
            ComparableValue::GeoPoint(bits)
            | ComparableValue::TypedLiteral {
                val: FlakeValue::GeoPoint(bits),
                ..
            },
        ) => Some(Arc::new(bits.into())),
        Some(ComparableValue::String(wkt)) if is_wkt => shape(&wkt),
        Some(ComparableValue::TypedLiteral {
            val: FlakeValue::String(wkt),
            dtc,
        }) => {
            let typed = matches!(dtc, Some(UnresolvedDatatypeConstraint::Explicit(datatype))
                if &*datatype == fluree_vocab::geo::WKT_LITERAL);
            (is_wkt || typed).then(|| shape(&wkt)).flatten()
        }
        _ => None,
    })
}

fn is_wkt_literal(datatype: &Sid) -> bool {
    datatype.namespace_code == fluree_vocab::namespaces::OGC_GEO
        && &*datatype.name == fluree_vocab::geo_names::WKT_LITERAL
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `func` over two WKT texts.
    fn relation(func: Function, a: &str, b: &str) -> Option<bool> {
        let args = [a, b].map(|wkt| Expression::Const(FlakeValue::String(wkt.to_string())));
        let batch = Batch::new(
            Arc::from(vec![VarId(0)].into_boxed_slice()),
            vec![vec![Binding::Unbound]],
        )
        .unwrap();
        let row = batch.row_view(0).unwrap();
        match eval_geof_relation(&func, &args, &row, None).unwrap() {
            Some(ComparableValue::Bool(holds)) => Some(holds),
            None => None,
            other => panic!("a relation is true, false or no answer, not {other:?}"),
        }
    }

    #[test]
    fn relations_follow_simple_features() {
        use Function::{GeofSfContains, GeofSfIntersects, GeofSfWithin};
        let donut = "POLYGON((0 0, 10 0, 10 10, 0 10, 0 0), (4 4, 6 4, 6 6, 4 6, 4 4))";
        let parts = "MULTIPOLYGON(((0 0, 1 0, 1 1, 0 1, 0 0)), ((5 5, 6 5, 6 6, 5 6, 5 5)))";
        let crs84 = "<http://www.opengis.net/def/crs/OGC/1.3/CRS84> POINT(2 2)";
        let other = "<http://www.opengis.net/def/crs/EPSG/0/4326> POINT(2 2)";
        for (func, a, b, expected) in [
            (GeofSfContains, donut, "POINT(2 2)", Some(true)),
            (GeofSfWithin, "POINT(2 2)", donut, Some(true)),
            (GeofSfContains, "POINT(2 2)", donut, Some(false)),
            // In the hole, and along the edge: touching is not containing.
            (GeofSfContains, donut, "POINT(5 5)", Some(false)),
            (GeofSfContains, donut, "LINESTRING(0 1, 0 9)", Some(false)),
            (GeofSfIntersects, donut, "LINESTRING(0 1, 0 9)", Some(true)),
            (GeofSfContains, "POINT(2 5)", "POINT(2 5)", Some(true)),
            (GeofSfContains, parts, "POINT(5.5 5.5)", Some(true)),
            (GeofSfContains, parts, "POINT(3 3)", Some(false)),
            // A shape contains itself, and one sharing part of its edge.
            (GeofSfContains, donut, donut, Some(true)),
            (
                GeofSfWithin,
                "POLYGON((0 0, 1 0, 1 1, 0 1, 0 0))",
                donut,
                Some(true),
            ),
            (GeofSfContains, donut, crs84, Some(true)),
            (GeofSfContains, donut, other, None),
            (GeofSfContains, donut, "not a shape", None),
        ] {
            assert_eq!(relation(func.clone(), a, b), expected, "{func:?} {a} {b}");
        }
    }

    /// `func` over WKT texts.
    fn shape(func: Function, texts: &[&str]) -> Option<ComparableValue> {
        let args: Vec<_> = texts
            .iter()
            .map(|wkt| Expression::Const(FlakeValue::String((*wkt).to_string())))
            .collect();
        let batch = Batch::new(
            Arc::from(vec![VarId(0)].into_boxed_slice()),
            vec![vec![Binding::Unbound]],
        )
        .unwrap();
        eval_geof_shape(&func, &args, &batch.row_view(0).unwrap(), None).unwrap()
    }

    fn area_of(wkt: &str) -> Option<f64> {
        match shape(Function::GeofMetricArea, &[wkt]) {
            Some(ComparableValue::Double(meters)) => Some(meters),
            None => None,
            other => panic!("an area is a double or no answer, not {other:?}"),
        }
    }

    fn shared_text(a: &str, b: &str) -> Option<String> {
        match shape(Function::GeofIntersection, &[a, b]) {
            Some(ComparableValue::TypedLiteral {
                val: FlakeValue::String(wkt),
                ..
            }) => Some(wkt),
            Some(ComparableValue::GeoPoint(point)) => Some(point.to_string()),
            None => None,
            other => panic!("a shape is WKT or no answer, not {other:?}"),
        }
    }

    #[test]
    fn a_length_is_along_the_earth() {
        let length = |wkt: &str| match shape(Function::GeofMetricLength, &[wkt]) {
            Some(ComparableValue::Double(meters)) => Some(meters.round()),
            _ => None,
        };
        // A degree of the equator, and the first one north of it.
        assert_eq!(length("LINESTRING(0 0, 1 0)"), Some(111_319.0));
        assert_eq!(length("LINESTRING(0 0, 0 1)"), Some(110_574.0));
        let both = "MULTILINESTRING((0 0, 1 0), (0 0, 0 1))";
        assert_eq!(length(both), Some(221_894.0));
        assert_eq!(length("POINT(1 1)"), Some(0.0));
        assert_eq!(length("POLYGON((0 0, 1 0, 1 1, 0 0))"), None);
    }

    #[test]
    fn an_area_is_of_the_earth_whichever_way_it_is_drawn() {
        // A degree square on the equator, on the WGS 84 ellipsoid.
        let degree = 12_308_463_893.975;
        let near = |wkt: &str, expected: f64| {
            let found = area_of(wkt).unwrap();
            assert!(
                (found - expected).abs() <= expected * 1e-8,
                "{wkt}: {found}"
            );
        };
        near("POLYGON((0 0, 1 0, 1 1, 0 1, 0 0))", degree);
        near("POLYGON((0 0, 0 1, 1 1, 1 0, 0 0))", degree);
        // A hole is no part of it, whichever way it runs too.
        let whole = area_of("POLYGON((0 0, 1 0, 1 1, 0 1, 0 0))").unwrap();
        let hole = area_of("POLYGON((0.2 0.2, 0.4 0.2, 0.4 0.4, 0.2 0.4, 0.2 0.2))").unwrap();
        for ring in [
            "(0.2 0.2, 0.4 0.2, 0.4 0.4, 0.2 0.4, 0.2 0.2)",
            "(0.2 0.2, 0.2 0.4, 0.4 0.4, 0.4 0.2, 0.2 0.2)",
        ] {
            near(
                &format!("POLYGON((0 0, 1 0, 1 1, 0 1, 0 0), {ring})"),
                whole - hole,
            );
        }
        // Half of it, along an edge no parallel nor meridian; and the Earth.
        near("POLYGON((0 0, 1 0, 1 1, 0 0))", 6_154_383_992.734);
        near(
            "POLYGON((-180 -90, 180 -90, 180 90, -180 90, -180 -90))",
            510_065_621_724_088.4,
        );
        assert_eq!(area_of("POINT(1 1)"), Some(0.0));
        assert_eq!(area_of("not a shape"), None);
    }

    #[test]
    fn what_two_shapes_share_is_an_area_only_where_they_overlap() {
        let square = "POLYGON((0 0, 1 0, 1 1, 0 1, 0 0))";
        for (other, share) in [
            // Inside it, half over its edge, along its edge, and away from it.
            ("POLYGON((0.2 0, 0.4 0, 0.4 1, 0.2 1, 0.2 0))", 0.2),
            ("POLYGON((0.5 0, 1.5 0, 1.5 1, 0.5 1, 0.5 0))", 0.5),
            ("POLYGON((1 0, 2 0, 2 1, 1 1, 1 0))", 0.0),
            ("POLYGON((5 5, 6 5, 6 6, 5 6, 5 5))", 0.0),
            (square, 1.0),
        ] {
            for (a, b) in [(square, other), (other, square)] {
                let both = shared_text(a, b).unwrap();
                let found = area_of(&both).unwrap() / area_of(square).unwrap();
                assert!((found - share).abs() < 1e-9, "{other}: {found}, {both}");
            }
        }
        assert_eq!(
            shared_text(square, "POINT(0.5 0.5)").as_deref(),
            Some("POINT(0.5 0.5)")
        );
        assert_eq!(
            area_of(&shared_text(square, "POINT(3 3)").unwrap()),
            Some(0.0)
        );
        for (a, b) in [
            (square, "LINESTRING(0.5 0.5, 2 0.5)"),
            ("LINESTRING(0.5 0.5, 2 0.5)", square),
        ] {
            let inside = shared_text(a, b).unwrap();
            assert_eq!(inside, "MULTILINESTRING((0.5 0.5,1 0.5))");
        }
        let line = "LINESTRING(0 0, 1 1)";
        assert_eq!(shared_text(line, line), None);
    }

    use crate::binding::Batch;
    use crate::var_registry::VarId;
    use fluree_vocab::namespaces::OGC_GEO;
    use std::sync::Arc;

    #[test]
    fn test_geof_distance_with_geopoints() {
        // Paris: 48.8566°N, 2.3522°E
        // London: 51.5074°N, 0.1278°W
        let paris = GeoPointBits::new(48.8566, 2.3522).unwrap();
        let london = GeoPointBits::new(51.5074, -0.1278).unwrap();

        let schema: Arc<[VarId]> = Arc::from(vec![VarId(0), VarId(1)].into_boxed_slice());
        let col0 = vec![Binding::lit(
            FlakeValue::GeoPoint(paris),
            Sid::new(OGC_GEO, "wktLiteral"),
        )];
        let col1 = vec![Binding::lit(
            FlakeValue::GeoPoint(london),
            Sid::new(OGC_GEO, "wktLiteral"),
        )];
        let batch = Batch::new(schema, vec![col0, col1]).unwrap();
        let row = batch.row_view(0).unwrap();

        let result = eval_geof_distance::<_>(
            &[Expression::Var(VarId(0)), Expression::Var(VarId(1))],
            &row,
            None,
        )
        .unwrap();

        // Distance should be approximately 343 km
        if let Some(ComparableValue::Double(d)) = result {
            assert!(
                (d - 343_500.0).abs() < 5_000.0,
                "Expected ~343 km, got {d} m"
            );
        } else {
            panic!("Expected Double result, got {result:?}");
        }
    }

    /// Stored text is a geometry by its datatype, and only a point has a
    /// distance. Neither fails the query: the pair just has no answer.
    #[test]
    fn distance_is_between_points_and_nothing_else() {
        let paris = "POINT(2.3522 48.8566)";
        for (wkt, datatype, known) in [
            (
                "POINT(-0.1278 51.5074)",
                Sid::new(OGC_GEO, "wktLiteral"),
                true,
            ),
            ("POINT(-0.1278 51.5074)", Sid::new(2, "string"), false),
            (
                "LINESTRING(0 0, 1 1)",
                Sid::new(OGC_GEO, "wktLiteral"),
                false,
            ),
        ] {
            let batch = Batch::new(
                Arc::from(vec![VarId(0)].into_boxed_slice()),
                vec![vec![Binding::lit(FlakeValue::String(wkt.into()), datatype)]],
            )
            .unwrap();
            let args = [
                Expression::Var(VarId(0)),
                Expression::Const(FlakeValue::String(paris.into())),
            ];
            let found = eval_geof_distance(&args, &batch.row_view(0).unwrap(), None).unwrap();
            match found {
                Some(ComparableValue::Double(d)) => {
                    assert!(known && (d - 343_500.0).abs() < 5_000.0, "{wkt}: {d} m");
                }
                None => assert!(!known, "{wkt}"),
                other => panic!("no distance: {other:?}"),
            }
        }
    }
}
