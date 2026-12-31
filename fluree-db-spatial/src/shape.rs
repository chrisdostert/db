//! What two geometries have to do with each other, and the area of one.
//!
//! An edge is straight in degrees, as GeoSPARQL's CRS84 has it, for the
//! relations and the areas alike: the parts of a place add up to it.

use crate::cells::{parse_wkt, point};
use fluree_db_core::GeoPointBits;
use geo::coordinate_position::{CoordPos, CoordinatePosition};
use geo::{BooleanOps, BoundingRect, Euclidean, Geodesic, Intersects, Length, LinesIter, Relate};
use geo_types::{Coord, Geometry, Line, LineString, MultiLineString, MultiPolygon, Polygon, Rect};
use rstar::RTree;
use std::sync::{Arc, OnceLock};

/// A geometry, with what testing it against many others needs worked out once.
pub struct Shape {
    geometry: Geometry<f64>,
    bounds: Option<Rect<f64>>,
    /// The edges of areas, by where they are.
    edges: OnceLock<RTree<Line<f64>>>,
    area: OnceLock<f64>,
}

impl From<Geometry<f64>> for Shape {
    fn from(geometry: Geometry<f64>) -> Self {
        Self {
            bounds: geometry.bounding_rect(),
            geometry,
            edges: OnceLock::new(),
            area: OnceLock::new(),
        }
    }
}

impl Shape {
    /// The shape `text` gives, if it is one ([`parse_wkt`]).
    pub fn parse(text: &str) -> Option<Self> {
        parse_wkt(text).map(Self::from)
    }

    pub fn geometry(&self) -> &Geometry<f64> {
        &self.geometry
    }

    /// The point this is, if it is one.
    pub fn as_point(&self) -> Option<GeoPointBits> {
        match &self.geometry {
            Geometry::Point(p) => GeoPointBits::new(p.y(), p.x()),
            _ => None,
        }
    }

    /// `geof:sfContains`: all of `other` is in this, and not on its edge alone.
    pub fn contains(&self, other: &Self) -> bool {
        match (self.areas(), &other.geometry) {
            (Some(_), Geometry::Point(p)) => self.position(p.0) == CoordPos::Inside,
            (Some(_), _) if other.areas().is_some() => {
                self.near(other)
                    && match self.edges_meet(other) {
                        true => self.geometry.relate(&other.geometry).is_contains(),
                        false => self.surrounds(other),
                    }
            }
            (Some(_), other_geometry) => match lines(other_geometry) {
                Some(lines) if !self.edge_meets(lines) => self.holds_starts(lines, true),
                _ => self.geometry.relate(other_geometry).is_contains(),
            },
            _ => self.geometry.relate(&other.geometry).is_contains(),
        }
    }

    /// `geof:sfIntersects`: the two have a point in common.
    pub fn intersects(&self, other: &Self) -> bool {
        match (&self.geometry, &other.geometry) {
            (_, Geometry::Point(p)) if self.areas().is_some() => {
                self.position(p.0) != CoordPos::Outside
            }
            (Geometry::Point(_), _) if other.areas().is_some() => other.intersects(self),
            _ if self.areas().is_some() && other.areas().is_some() => {
                self.near(other)
                    && (self.edges_meet(other)
                        || self.has_ring_of(other)
                        || other.has_ring_of(self))
            }
            _ => match (lines(&self.geometry), lines(&other.geometry)) {
                (None, Some(lines)) if self.areas().is_some() => {
                    self.edge_meets(lines) || self.holds_starts(lines, false)
                }
                (Some(_), None) if other.areas().is_some() => other.intersects(self),
                _ => self.geometry.relate(&other.geometry).is_intersects(),
            },
        }
    }

    /// `geof:intersection`: of two areas, the areas inside both (the edge they
    /// may share besides is no area); of a line and an area, the line inside
    /// it; of a point and any other, the point. None for two lines, whose is
    /// not worked out.
    pub fn intersection(self: &Arc<Self>, other: &Arc<Self>) -> Option<Arc<Self>> {
        let made = |areas| Arc::new(Self::from(Geometry::MultiPolygon(areas)));
        let none = || made(MultiPolygon(vec![]));
        for (one, two) in [(self, other), (other, self)] {
            if matches!(one.geometry, Geometry::Point(_)) {
                return Some(match one.intersects(two) {
                    true => Arc::clone(one),
                    false => none(),
                });
            }
        }
        for (line, area) in [(self, other), (other, self)] {
            if let Some(lines) = lines(&line.geometry) {
                let (inside, _) = area.divide(lines)?;
                return Some(Arc::new(Self::from(Geometry::MultiLineString(inside))));
            }
        }
        self.areas().and(other.areas())?;
        if !self.near(other) {
            return Some(none());
        }
        if !self.edges_meet(other) {
            if self.surrounds(other) {
                return Some(Arc::clone(other));
            }
            if other.surrounds(self) {
                return Some(Arc::clone(self));
            }
            if !self.has_ring_of(other) && !other.has_ring_of(self) {
                return Some(none());
            }
        }
        Some(made(
            self.part_near(other).intersection(&other.part_near(self)),
        ))
    }

    /// The part of `lines` inside this and the part outside it, if it is an
    /// area.
    pub fn divide(
        &self,
        lines: &[LineString<f64>],
    ) -> Option<(MultiLineString<f64>, MultiLineString<f64>)> {
        self.areas()?;
        let (mut inside, mut outside) = (vec![], vec![]);
        for line in lines {
            let Some(around) = line.bounding_rect() else {
                continue;
            };
            if !self.bounds.is_some_and(|b| b.intersects(&around)) {
                outside.push(line.clone());
                continue;
            }
            // Where no edge is near, one point tells where all of it lies.
            if self.edges_in(around).next().is_none() {
                match self.position(line.0[0]) {
                    CoordPos::Inside => inside.push(line.clone()),
                    _ => outside.push(line.clone()),
                }
                continue;
            }
            let (near, whole) = (self.part_in(around), MultiLineString(vec![line.clone()]));
            // Where a line only touches an edge, rounding leaves a piece of it
            // a tenth of a millimeter long on the other side.
            let real = |piece: &LineString<f64>| piece.length::<Euclidean>() > 1e-8;
            inside.extend(near.clip(&whole, false).into_iter().filter(real));
            outside.extend(near.clip(&whole, true).into_iter().filter(real));
        }
        Some((MultiLineString(inside), MultiLineString(outside)))
    }

    /// `geof:metricArea`: the area on the WGS 84 ellipsoid, in square meters;
    /// none, of points and lines. Rings may run either way, as WKT's may.
    pub fn area(&self) -> f64 {
        fn of(geometry: &Geometry<f64>) -> f64 {
            match geometry {
                Geometry::GeometryCollection(all) => all.iter().map(of).sum(),
                other => areas(other)
                    .into_iter()
                    .flatten()
                    .map(|one| {
                        let holes: f64 = one.interiors().iter().map(ring_area).sum();
                        ring_area(one.exterior()) - holes
                    })
                    .sum(),
            }
        }
        *self.area.get_or_init(|| of(&self.geometry))
    }

    /// `geof:metricLength`: how long its lines are, in meters, along the
    /// WGS 84 ellipsoid; none, of points. Not told of what has an area.
    pub fn length(&self) -> Option<f64> {
        fn of(geometry: &Geometry<f64>) -> Option<f64> {
            match geometry {
                Geometry::GeometryCollection(all) => all.iter().map(of).sum(),
                Geometry::Point(_) | Geometry::MultiPoint(_) => Some(0.0),
                other => Some(lines(other)?.iter().map(Length::length::<Geodesic>).sum()),
            }
        }
        of(&self.geometry)
    }

    fn areas(&self) -> Option<&[Polygon<f64>]> {
        areas(&self.geometry)
    }

    fn position(&self, at: Coord<f64>) -> CoordPos {
        self.geometry.coordinate_position(&at)
    }

    /// Whether the boxes around the two meet.
    fn near(&self, other: &Self) -> bool {
        matches!((self.bounds, other.bounds), (Some(a), Some(b)) if a.intersects(&b))
    }

    /// The part of this that may share something with `other`.
    fn part_near(&self, other: &Self) -> MultiPolygon<f64> {
        other
            .bounds
            .map_or(MultiPolygon(vec![]), |bounds| self.part_in(bounds))
    }

    /// The part of this in `bounds`, and a little around them: an overlay
    /// takes its time by all the edges it is given, and a county has a hundred
    /// for each a town in it has.
    fn part_in(&self, bounds: Rect<f64>) -> MultiPolygon<f64> {
        let areas = self.areas().unwrap_or_default();
        let part = |one: &Polygon<f64>| {
            let outer = clip(one.exterior(), bounds)?;
            let holes = one.interiors().iter().filter_map(|hole| clip(hole, bounds));
            Some(Polygon::new(outer, holes.collect()))
        };
        MultiPolygon(areas.iter().filter_map(part).collect())
    }

    fn edges(&self) -> &RTree<Line<f64>> {
        self.edges.get_or_init(|| {
            let areas = self.areas().unwrap_or_default();
            RTree::bulk_load(areas.iter().flat_map(LinesIter::lines_iter).collect())
        })
    }

    /// Whether the edges of two areas have a point in common.
    fn edges_meet(&self, other: &Self) -> bool {
        self.edges()
            .intersection_candidates_with_other_tree(other.edges())
            .any(|(a, b)| a.intersects(b))
    }

    /// The edges of this area with any part in `bounds`, looked through one by
    /// one: a line asks once or twice, and [`Self::edges`] takes as long to
    /// build as hundreds of such looks.
    fn edges_in(&self, bounds: Rect<f64>) -> impl Iterator<Item = Line<f64>> + '_ {
        let near = self.bounds.is_some_and(|b| b.intersects(&bounds));
        let areas = self.areas().filter(|_| near).unwrap_or_default();
        areas
            .iter()
            .flat_map(LinesIter::lines_iter)
            .filter(move |edge| edge.bounding_rect().intersects(&bounds))
    }

    /// Whether an edge of this area and one of `lines` have a point in common.
    fn edge_meets(&self, lines: &[LineString<f64>]) -> bool {
        lines.iter().any(|line| {
            line.bounding_rect().is_some_and(|around| {
                self.edges_in(around)
                    .any(|edge| line.lines().any(|part| edge.intersects(&part)))
            })
        })
    }

    /// Whether this area holds all of `lines`, or any, none meeting its edge:
    /// one point of each then tells where the whole of it lies.
    fn holds_starts(&self, lines: &[LineString<f64>], all: bool) -> bool {
        let mut starts = lines.iter().filter_map(|line| line.0.first()).peekable();
        let inside = |at: &Coord<f64>| self.position(*at) == CoordPos::Inside;
        match all {
            true => starts.peek().is_some() && starts.all(inside),
            false => starts.any(inside),
        }
    }

    /// Where each ring of an area starts. Of two areas whose edges do not
    /// meet, one point tells where the whole ring lies in the other.
    fn rings(&self) -> impl Iterator<Item = Coord<f64>> + '_ {
        let areas = self.areas().unwrap_or_default();
        areas
            .iter()
            .flat_map(|one| std::iter::once(one.exterior()).chain(one.interiors()))
            .filter_map(|ring| ring.0.first().copied())
    }

    fn has_ring_of(&self, other: &Self) -> bool {
        other
            .rings()
            .any(|at| self.position(at) == CoordPos::Inside)
    }

    /// Whether this holds all of `other`, their edges not meeting: every ring
    /// of `other` is inside, and no ring of this, a hole's say, is in `other`.
    fn surrounds(&self, other: &Self) -> bool {
        other
            .rings()
            .all(|at| self.position(at) == CoordPos::Inside)
            && !other.has_ring_of(self)
    }
}

impl From<GeoPointBits> for Shape {
    fn from(at: GeoPointBits) -> Self {
        point(at).into()
    }
}

fn lines(geometry: &Geometry<f64>) -> Option<&[LineString<f64>]> {
    match geometry {
        Geometry::LineString(one) => Some(std::slice::from_ref(one)),
        Geometry::MultiLineString(many) => Some(&many.0),
        _ => None,
    }
}

fn areas(geometry: &Geometry<f64>) -> Option<&[Polygon<f64>]> {
    match geometry {
        Geometry::Polygon(one) => Some(std::slice::from_ref(one)),
        Geometry::MultiPolygon(many) => Some(&many.0),
        _ => None,
    }
}

/// The part of a ring around `bounds` (Sutherland and Hodgman), if any: what it
/// goes around is the same everywhere inside them. Where it leaves and comes
/// back it runs along a box a little larger, clear of all that is in `bounds`.
fn clip(ring: &LineString<f64>, bounds: Rect<f64>) -> Option<LineString<f64>> {
    let margin = (bounds.width() + bounds.height()).max(1e-6) / 64.0;
    let (min, max) = (bounds.min(), bounds.max());
    let mut kept = ring.0.clone();
    // Which coordinate is measured, against what limit, and which way.
    for (across, limit, way) in [
        (true, min.x - margin, 1.0),
        (true, max.x + margin, -1.0),
        (false, min.y - margin, 1.0),
        (false, max.y + margin, -1.0),
    ] {
        let within = |at: Coord<f64>| (if across { at.x } else { at.y } - limit) * way;
        let mut last = *kept.last()?;
        if kept.iter().all(|&at| within(at) >= 0.0) {
            continue;
        }
        let mut next = Vec::with_capacity(kept.len());
        for at in kept {
            let (from, to) = (within(last), within(at));
            if from * to < 0.0 {
                next.push(last + (at - last) * (from / (from - to)));
            }
            if to >= 0.0 {
                next.push(at);
            }
            last = at;
        }
        kept = next;
    }
    (kept.len() > 2).then_some(LineString(kept))
}

/// The area a ring goes around, in square meters.
///
/// The ellipsoid's area between the equator and a latitude, per radian of
/// longitude, is `b² Σ (k+1)/(2k+1) e²ᵏ sin²ᵏ⁺¹`. Written in sines of its odd
/// multiples, its integral along a straight edge is exact, however long the
/// edge. The terms past `e⁶` are under two parts in a billion.
fn ring_area(ring: &LineString<f64>) -> f64 {
    const FLATTENING: f64 = 1.0 / 298.257_223_563;
    const E2: f64 = FLATTENING * (2.0 - FLATTENING);
    const E4: f64 = E2 * E2;
    const E6: f64 = E4 * E2;
    const POLAR_RADIUS_M: f64 = 6_378_137.0 * (1.0 - FLATTENING);
    const SINES: [f64; 4] = [
        1.0 + E2 / 2.0 + 3.0 * E4 / 8.0 + 5.0 * E6 / 16.0,
        -(E2 / 6.0 + 3.0 * E4 / 16.0 + 3.0 * E6 / 16.0),
        3.0 * E4 / 80.0 + E6 / 16.0,
        -E6 / 112.0,
    ];
    // sin(kx) / sin(x), of sin²(x), for the odd k.
    let multiples = |x: f64| {
        [
            1.0,
            3.0 - 4.0 * x,
            5.0 - x * (20.0 - 16.0 * x),
            7.0 - x * (56.0 - x * (112.0 - 64.0 * x)),
        ]
    };
    let under = |edge: Line<f64>| {
        let half = (edge.end.y - edge.start.y).to_radians() / 2.0;
        let middle = (edge.start.y.to_radians() + half).sin();
        // sin(x)/x, which is 1 to the last bit where x is this small.
        let spread = if half.abs() < 1e-8 {
            1.0
        } else {
            half.sin() / half
        };
        let (at, by) = (
            multiples(middle * middle),
            multiples((half * spread).powi(2)),
        );
        let sines: f64 = (0..4)
            .map(|i| SINES[i] * at[i] * by[i] / (2 * i + 1) as f64)
            .sum();
        edge.dx().to_radians() * middle * spread * sines
    };
    let all: f64 = ring.lines().map(under).sum();
    all.abs() * POLAR_RADIUS_M * POLAR_RADIUS_M
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A star around `(x, y)`, its rim going in and out, with a hole.
    fn star(x: f64, y: f64, size: f64, points: usize) -> Shape {
        let ring = |size: f64, dent: f64| {
            let at = |i: usize| {
                let turn = std::f64::consts::TAU * i as f64 / points as f64;
                let away = if i.is_multiple_of(2) {
                    size
                } else {
                    size * dent
                };
                Coord {
                    x: x + away * turn.cos(),
                    y: y + away * turn.sin(),
                }
            };
            LineString((0..points).map(at).collect())
        };
        Geometry::Polygon(Polygon::new(ring(size, 0.6), vec![ring(size / 3.0, 0.8)])).into()
    }

    /// What is settled by the edges near by, and what is overlaid only in
    /// part, is what the whole shapes give.
    #[test]
    fn a_part_answers_as_the_whole_does() {
        let county = Arc::new(star(10.0, 50.0, 2.0, 400));
        let [mut met, mut held, mut apart] = [0; 3];
        for i in 0..400 {
            let (across, up) = (f64::from(i % 20), f64::from(i / 20));
            let size = [0.02, 0.2, 0.9][i as usize % 3];
            let town = Arc::new(star(7.7 + across * 0.24, 47.7 + up * 0.24, size, 24));
            let relation = county.geometry.relate(&town.geometry);
            assert_eq!(county.intersects(&town), relation.is_intersects(), "{i}");
            assert_eq!(county.contains(&town), relation.is_contains(), "{i}");
            assert_eq!(town.contains(&county), relation.is_within(), "{i}");
            let whole = |shape: &Shape| MultiPolygon(shape.areas().unwrap().to_vec());
            let expected = whole(&county).intersection(&whole(&town));
            let expected = Shape::from(Geometry::MultiPolygon(expected)).area();
            for (a, b) in [(&county, &town), (&town, &county)] {
                let found = a.intersection(b).unwrap().area();
                let off = (found - expected).abs() / town.area();
                assert!(off < 1e-6, "{i}: {found} is not {expected}");
            }
            match (relation.is_contains(), relation.is_intersects()) {
                (true, _) => held += 1,
                (_, true) => met += 1,
                _ => apart += 1,
            }
        }
        assert!(met > 20 && held > 20 && apart > 20, "{met} {held} {apart}");
    }

    /// A line is divided where it crosses an edge, a hole's too, and nowhere
    /// else, whichever way it runs; all of it is in one part or the other.
    #[test]
    fn a_line_is_what_is_inside_an_area_and_what_is_outside() {
        let county = star(10.0, 50.0, 2.0, 400);
        let whole = MultiPolygon(county.areas().unwrap().to_vec());
        let [mut crossing, mut held, mut apart] = [0; 3];
        for i in 0..400 {
            let from = Coord {
                x: 7.5 + f64::from(i % 20) * 0.25,
                y: 47.5 + f64::from(i / 20) * 0.25,
            };
            let along = Coord {
                x: f64::from(i % 7 - 3) * 0.05,
                y: f64::from(i % 5 - 2) * 0.07 + 0.01,
            };
            let road = LineString(vec![from, from + along, from + along * 3.0]);
            let (inside, outside) = county.divide(std::slice::from_ref(&road)).unwrap();
            // Alone, and with another that is inside whatever it does.
            let more = LineString(vec![(11.0, 50.0).into(), (11.1, 50.02).into()]);
            let both = MultiLineString(vec![road.clone(), more]);
            for lines in [
                Geometry::LineString(road.clone()),
                Geometry::MultiLineString(both),
            ] {
                let relation = county.geometry.relate(&lines);
                let lines = Shape::from(lines);
                assert_eq!(county.contains(&lines), relation.is_contains(), "{i}");
                assert_eq!(county.intersects(&lines), relation.is_intersects(), "{i}");
                assert_eq!(lines.intersects(&county), relation.is_intersects(), "{i}");
            }
            let lies = |part: &MultiLineString<f64>, as_said: bool| {
                part.lines_iter().all(|l| {
                    let middle = l.start + l.delta() / 2.0;
                    (whole.coordinate_position(&middle) == CoordPos::Inside) == as_said
                })
            };
            assert!(lies(&inside, true) && lies(&outside, false), "{i}");
            let [all, a, b] = [
                road.length::<Euclidean>(),
                inside.length::<Euclidean>(),
                outside.length::<Euclidean>(),
            ];
            assert!((all - a - b).abs() < 1e-7, "{i}: {a} and {b} of {all}");
            match (a > 0.0, b > 0.0) {
                (true, true) => crossing += 1,
                (true, false) => held += 1,
                _ => apart += 1,
            }
        }
        assert!(
            crossing > 20 && held > 20 && apart > 20,
            "{crossing} {held} {apart}"
        );
        assert!(
            Shape::parse("POINT(1 1)").unwrap().divide(&[]).is_none(),
            "no area"
        );
    }
}
