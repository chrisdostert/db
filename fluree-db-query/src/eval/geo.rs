//! Geospatial function implementations
//!
//! Implements OGC GeoSPARQL functions: geof:distance, geof:sfContains,
//! geof:sfWithin, geof:sfIntersects

use crate::binding::RowAccess;
use crate::context::ExecutionContext;
use crate::error::{QueryError, Result};
use crate::ir::{Expression, Function};
use ::geo::{Geometry, Relate};
use fluree_db_core::{geo, FlakeValue, GeoPointBits};
use std::str::FromStr;

use super::helpers::check_arity;
use super::value::ComparableValue;

pub fn eval_geof_distance<R: RowAccess>(
    args: &[Expression],
    row: &R,
    ctx: Option<&ExecutionContext<'_>>,
) -> Result<Option<ComparableValue>> {
    check_arity(args, 2, "geof:distance")?;
    let v1 = args[0].eval_to_comparable(row, ctx)?;
    let v2 = args[1].eval_to_comparable(row, ctx)?;

    match (&v1, &v2) {
        (None, _) | (_, None) => Ok(None), // unbound variable
        _ => {
            let coords1 = extract_geo_coords(&v1);
            let coords2 = extract_geo_coords(&v2);

            match (coords1, coords2) {
                (Some((lat1, lng1)), Some((lat2, lng2))) => {
                    let distance = geo::haversine_distance(lat1, lng1, lat2, lng2);
                    Ok(Some(ComparableValue::Double(distance)))
                }
                _ => Err(QueryError::InvalidFilter(
                    "geof:distance requires point arguments".to_string(),
                )),
            }
        }
    }
}

/// Extract (lat, lng) from a ComparableValue
///
/// Supports:
/// - GeoPoint: direct extraction from packed representation
/// - String/TypedLiteral: parse WKT POINT format
fn extract_geo_coords(val: &Option<ComparableValue>) -> Option<(f64, f64)> {
    match val {
        Some(ComparableValue::GeoPoint(bits)) => Some((bits.lat(), bits.lng())),
        Some(ComparableValue::String(s)) => geo::try_extract_point(s),
        Some(ComparableValue::TypedLiteral { val, .. }) => match val {
            FlakeValue::GeoPoint(bits) => Some((bits.lat(), bits.lng())),
            FlakeValue::String(s) => geo::try_extract_point(s),
            _ => None,
        },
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
    let Some(a) = args[0].eval_to_comparable(row, ctx)?.and_then(geometry) else {
        return Ok(None);
    };
    let Some(b) = args[1].eval_to_comparable(row, ctx)?.and_then(geometry) else {
        return Ok(None);
    };
    let relation = a.relate(&b);
    let holds = match func {
        Function::GeofSfContains => relation.is_contains(),
        Function::GeofSfWithin => relation.is_within(),
        Function::GeofSfIntersects => relation.is_intersects(),
        other => {
            return Err(QueryError::Internal(format!(
                "{other:?} is not a geometry relation"
            )))
        }
    };
    Ok(Some(ComparableValue::Bool(holds)))
}

/// The geometry a value holds: an inline point or WKT text.
fn geometry(val: ComparableValue) -> Option<Geometry<f64>> {
    match val {
        ComparableValue::GeoPoint(bits)
        | ComparableValue::TypedLiteral {
            val: FlakeValue::GeoPoint(bits),
            ..
        } => Some(point(bits)),
        ComparableValue::String(wkt) => parse_wkt(&wkt),
        ComparableValue::TypedLiteral {
            val: FlakeValue::String(wkt),
            ..
        } => parse_wkt(&wkt),
        _ => None,
    }
}

fn point(bits: GeoPointBits) -> Geometry<f64> {
    ::geo::Point::new(bits.lng(), bits.lat()).into()
}

/// WKT in CRS84, GeoSPARQL's default reference system, named or not. Text in
/// another one is no geometry here: its coordinates mean something else.
///
/// A point takes the precision a stored one has ([`GeoPointBits`]), so the
/// same point is equal to itself whether it was stored or written in a query.
fn parse_wkt(text: &str) -> Option<Geometry<f64>> {
    const CRS84: &str = "<http://www.opengis.net/def/crs/OGC/1.3/CRS84>";
    let text = text.trim_start();
    let text = text.strip_prefix(CRS84).unwrap_or(text);
    match wkt::Wkt::<f64>::from_str(text).ok()?.try_into().ok()? {
        Geometry::Point(p) => GeoPointBits::new(p.y(), p.x()).map(point),
        shape => Some(shape),
    }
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

    use crate::binding::{Batch, Binding};
    use crate::var_registry::VarId;
    use fluree_db_core::Sid;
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

    #[test]
    fn test_geof_distance_with_wkt_strings() {
        let schema: Arc<[VarId]> = Arc::from(vec![VarId(0), VarId(1)].into_boxed_slice());
        let col0 = vec![Binding::lit(
            FlakeValue::String("POINT(2.3522 48.8566)".to_string()), // Paris (lng, lat)
            Sid::new(2, "string"),
        )];
        let col1 = vec![Binding::lit(
            FlakeValue::String("POINT(-0.1278 51.5074)".to_string()), // London (lng, lat)
            Sid::new(2, "string"),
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

    #[test]
    fn test_geof_distance_with_non_point_returns_error() {
        let schema: Arc<[VarId]> = Arc::from(vec![VarId(0), VarId(1)].into_boxed_slice());
        let col0 = vec![Binding::lit(
            FlakeValue::String("LINESTRING(0 0, 1 1, 2 2)".to_string()),
            Sid::new(2, "string"),
        )];
        let col1 = vec![Binding::lit(
            FlakeValue::String("POINT(2.3522 48.8566)".to_string()),
            Sid::new(2, "string"),
        )];
        let batch = Batch::new(schema, vec![col0, col1]).unwrap();
        let row = batch.row_view(0).unwrap();

        let result = eval_geof_distance::<_>(
            &[Expression::Var(VarId(0)), Expression::Var(VarId(1))],
            &row,
            None,
        );

        assert!(result.is_err());
    }
}
