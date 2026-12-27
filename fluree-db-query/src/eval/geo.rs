//! Geospatial function implementations
//!
//! Implements OGC GeoSPARQL functions: geof:distance, geof:sfContains,
//! geof:sfWithin, geof:sfIntersects

use crate::binding::{Binding, RowAccess};
use crate::context::ExecutionContext;
use crate::error::{QueryError, Result};
use crate::ir::{Expression, Function};
use crate::parse::UnresolvedDatatypeConstraint;
use ::geo::coordinate_position::{CoordPos, CoordinatePosition};
use ::geo::{Geometry, Relate};
use fluree_db_core::geo::haversine_distance;
use fluree_db_core::{FlakeValue, GeoPointBits, Sid};
use fluree_db_spatial::cells::{parse_wkt, point};

use super::helpers::check_arity;
use super::value::ComparableValue;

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
    let Some(a) = geometry_of(&args[0], row, ctx)?.as_ref().and_then(as_point) else {
        return Ok(None);
    };
    let Some(b) = geometry_of(&args[1], row, ctx)?.as_ref().and_then(as_point) else {
        return Ok(None);
    };
    Ok(Some(ComparableValue::Double(distance(a, b))))
}

/// The distance between two points, in meters.
pub(crate) fn distance(a: GeoPointBits, b: GeoPointBits) -> f64 {
    haversine_distance(a.lat(), a.lng(), b.lat(), b.lng())
}

pub(crate) fn as_point(shape: &Geometry<f64>) -> Option<GeoPointBits> {
    match shape {
        Geometry::Point(p) => GeoPointBits::new(p.y(), p.x()),
        _ => None,
    }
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
pub(crate) fn relates(func: &Function, a: &Geometry<f64>, b: &Geometry<f64>) -> Result<bool> {
    // A point against an area needs one walk of its edge, not the whole
    // relation matrix.
    let around = |area: &Geometry<f64>, p: &Geometry<f64>| match (area, p) {
        (Geometry::Polygon(_) | Geometry::MultiPolygon(_), Geometry::Point(p)) => {
            Some(area.coordinate_position(&p.0))
        }
        _ => None,
    };
    let holds = match func {
        Function::GeofSfContains => match around(a, b) {
            Some(at) => at == CoordPos::Inside,
            None => a.relate(b).is_contains(),
        },
        Function::GeofSfWithin => match around(b, a) {
            Some(at) => at == CoordPos::Inside,
            None => a.relate(b).is_within(),
        },
        Function::GeofSfIntersects => match around(a, b).or_else(|| around(b, a)) {
            Some(at) => at != CoordPos::Outside,
            None => a.relate(b).is_intersects(),
        },
        other => {
            return Err(QueryError::Internal(format!(
                "{other:?} is not a geometry relation"
            )))
        }
    };
    Ok(holds)
}

/// The geometry `expr` gives: a `geo:wktLiteral`, or WKT written in the query
/// as a plain string. Plain text in the data is text, which no index of
/// geometries holds.
pub(crate) fn geometry_of<R: RowAccess>(
    expr: &Expression,
    row: &R,
    ctx: Option<&ExecutionContext<'_>>,
) -> Result<Option<Geometry<f64>>> {
    // A variable's datatype is read from its binding: a literal still in the
    // index's encoding evaluates to its text alone.
    let is_wkt = match expr {
        Expression::Const(_) => true,
        Expression::Var(var) => match row.get(*var) {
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
        ) => Some(point(bits)),
        Some(ComparableValue::String(wkt)) if is_wkt => parse_wkt(&wkt),
        Some(ComparableValue::TypedLiteral {
            val: FlakeValue::String(wkt),
            dtc,
        }) => {
            let typed = matches!(dtc, Some(UnresolvedDatatypeConstraint::Explicit(datatype))
                if &*datatype == fluree_vocab::geo::WKT_LITERAL);
            (is_wkt || typed).then(|| parse_wkt(&wkt)).flatten()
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
