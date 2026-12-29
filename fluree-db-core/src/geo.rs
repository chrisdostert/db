//! Geographic utilities for GeoSPARQL POINT handling.
//!
//! This module provides:
//! - WKT POINT extraction for inline storage as GeoPoint
//! - Haversine distance calculation

/// Detect POINT geometry and extract coordinates without full WKT parsing.
///
/// Returns `Some((lat, lng))` for valid 2D POINT literals, `None` otherwise.
///
/// # Parsing Decisions
///
/// - Case-sensitive: only "POINT" (most common in real data)
/// - No SRID prefix support (v1)
/// - Rejects POINT EMPTY, POINT Z/M/ZM (3D/4D variants)
///
/// # Coordinate Order
///
/// WKT uses (lng, lat) order. This function returns (lat, lng) to match
/// the encoding order in [`GeoPointBits`](crate::value::GeoPointBits).
///
/// # Examples
///
/// ```
/// use fluree_db_core::geo::try_extract_point;
///
/// // Valid POINT
/// assert_eq!(try_extract_point("POINT(2.3522 48.8566)"), Some((48.8566, 2.3522)));
///
/// // Not a point
/// assert_eq!(try_extract_point("LINESTRING(0 0, 1 1)"), None);
///
/// // Out of range latitude
/// assert_eq!(try_extract_point("POINT(0 91)"), None);
/// ```
pub fn try_extract_point(wkt: &str) -> Option<(f64, f64)> {
    let wkt = wkt.trim();

    // Must start with "POINT" (case-sensitive)
    if !wkt.starts_with("POINT") {
        return None;
    }

    // Reject POINT EMPTY
    if wkt.contains("EMPTY") {
        return None;
    }

    // Find the parentheses
    let start = wkt.find('(')?;
    let end = wkt.rfind(')')?;
    if start >= end {
        return None;
    }

    // Extract and parse coordinates
    let coords = wkt[start + 1..end].trim();
    let mut parts = coords.split_whitespace();

    // WKT order is (lng, lat) - swap for our (lat, lng) convention
    let lng: f64 = parts.next()?.parse().ok()?;
    let lat: f64 = parts.next()?.parse().ok()?;

    // Reject 3D/4D (Z, M, ZM)
    if parts.next().is_some() {
        return None;
    }

    // Validate coordinate ranges
    if !lat.is_finite() || !lng.is_finite() {
        return None;
    }
    if !(-90.0..=90.0).contains(&lat) {
        return None;
    }
    if !(-180.0..=180.0).contains(&lng) {
        return None;
    }

    Some((lat, lng))
}

/// The Earth's mean radius, in meters.
pub const EARTH_RADIUS_M: f64 = 6_371_000.0;

/// Haversine distance between two points in meters.
///
/// Uses spherical Earth approximation (mean radius 6,371,000m).
/// Accuracy is ~0.3% for most practical distances.
///
/// # Arguments
///
/// * `lat1`, `lng1` - First point coordinates in degrees
/// * `lat2`, `lng2` - Second point coordinates in degrees
///
/// # Returns
///
/// Distance in meters.
///
/// # Example
///
/// ```
/// use fluree_db_core::geo::haversine_distance;
///
/// // Paris to London: ~343 km
/// let d = haversine_distance(48.8566, 2.3522, 51.5074, -0.1278);
/// assert!((d - 343_000.0).abs() < 10_000.0);
/// ```
pub fn haversine_distance(lat1: f64, lng1: f64, lat2: f64, lng2: f64) -> f64 {
    let lat1_r = lat1.to_radians();
    let lat2_r = lat2.to_radians();
    let dlat = (lat2 - lat1).to_radians();
    let dlng = (lng2 - lng1).to_radians();

    let a = (dlat / 2.0).sin().powi(2) + lat1_r.cos() * lat2_r.cos() * (dlng / 2.0).sin().powi(2);

    EARTH_RADIUS_M * 2.0 * a.sqrt().asin()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_try_extract_point_valid() {
        // Standard WKT POINT
        assert_eq!(
            try_extract_point("POINT(2.3522 48.8566)"),
            Some((48.8566, 2.3522))
        );

        // With extra whitespace
        assert_eq!(
            try_extract_point("  POINT( 2.3522  48.8566 )  "),
            Some((48.8566, 2.3522))
        );

        // Negative coordinates
        assert_eq!(
            try_extract_point("POINT(-0.1278 51.5074)"),
            Some((51.5074, -0.1278))
        );

        // Boundary values
        assert_eq!(try_extract_point("POINT(180 90)"), Some((90.0, 180.0)));
        assert_eq!(try_extract_point("POINT(-180 -90)"), Some((-90.0, -180.0)));
    }

    #[test]
    fn test_try_extract_point_invalid() {
        // Not a POINT
        assert_eq!(try_extract_point("LINESTRING(0 0, 1 1)"), None);
        assert_eq!(try_extract_point("POLYGON((0 0, 1 0, 1 1, 0 0))"), None);

        // Case sensitive
        assert_eq!(try_extract_point("point(0 0)"), None);
        assert_eq!(try_extract_point("Point(0 0)"), None);

        // POINT EMPTY
        assert_eq!(try_extract_point("POINT EMPTY"), None);

        // 3D/4D
        assert_eq!(try_extract_point("POINT(0 0 0)"), None);
        assert_eq!(try_extract_point("POINT(0 0 0 0)"), None);

        // Out of range
        assert_eq!(try_extract_point("POINT(0 91)"), None);
        assert_eq!(try_extract_point("POINT(0 -91)"), None);
        assert_eq!(try_extract_point("POINT(181 0)"), None);
        assert_eq!(try_extract_point("POINT(-181 0)"), None);

        // Invalid format
        assert_eq!(try_extract_point("POINT()"), None);
        assert_eq!(try_extract_point("POINT(0)"), None);
        assert_eq!(try_extract_point("POINT(abc def)"), None);
    }

    #[test]
    fn test_haversine_distance() {
        // Same point
        assert!((haversine_distance(0.0, 0.0, 0.0, 0.0)).abs() < 0.001);

        // Paris to London (~343 km)
        let d = haversine_distance(48.8566, 2.3522, 51.5074, -0.1278);
        assert!((d - 343_500.0).abs() < 5_000.0);

        // Equator, 1 degree of longitude (~111 km)
        let d = haversine_distance(0.0, 0.0, 0.0, 1.0);
        assert!((d - 111_195.0).abs() < 500.0);

        // Poles (antipodal, ~20,000 km)
        let d = haversine_distance(90.0, 0.0, -90.0, 0.0);
        assert!((d - 20_015_086.0).abs() < 1000.0);
    }
}
