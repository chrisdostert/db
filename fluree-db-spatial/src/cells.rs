//! Map cells: the keys geometries are indexed by place under.
//!
//! The map is the grid stored points already sit on
//! ([`fluree_db_core::GeoPointBits`]): 30 bits of longitude by 30 bits of
//! latitude, linear in degrees. A cell is a square of it whose side is a power
//! of two, and its id orders cells so that everything inside one has an id
//! between [`Cell::first`] and [`Cell::last`]. The Simple Features relations
//! are planar in degrees too, so whether a cell lies inside a shape is decided
//! exactly, not on another projection's cells.
//!
//! [`cover`] gives the cells a shape lies in, each marked [`Covered::inside`]
//! when the shape contains all of it: a point there needs no look at the shape.

use fluree_db_core::geo::EARTH_RADIUS_M;
use fluree_db_core::GeoPointBits;
use geo::CoordsIter;
use geo_types::{Coord, Geometry, LineString};
use std::collections::BinaryHeap;

/// Bits of each coordinate, and so the levels below the whole map.
const BITS: u32 = 30;

/// Degrees to grid steps, as [`GeoPointBits`] scales them.
const STEPS: f64 = ((1u64 << BITS) - 1) as f64;

/// Slack, in grid steps, around a cell when an edge is tested against it: far
/// above the rounding of a scaled coordinate (2^-22), far below a step. A cell
/// an edge comes this near is one the shape's own rows decide.
const SLACK: f64 = 1.0 / 1024.0;

/// A square of the map, as an id: the interleaved bits of its corner down to
/// its level, then a one, then zeros. Any two cells are nested or disjoint.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Cell(u64);

impl Cell {
    const WORLD: Cell = Cell(1 << (2 * BITS));

    /// The cell a stored point is.
    pub fn of_point(point: GeoPointBits) -> Cell {
        let bits = point.as_u64();
        let mask = (1 << BITS) - 1;
        Cell(((spread(bits & mask) | spread((bits >> BITS) & mask) << 1) << 1) | 1)
    }

    /// The stored point a smallest cell is; none for a larger one.
    pub fn as_point(self) -> Option<GeoPointBits> {
        let bits = self.0 >> 1;
        (self.low_bit() == 1).then(|| GeoPointBits(gather(bits) | gather(bits >> 1) << BITS))
    }

    /// The cell `id` names, if it names one.
    pub fn from_id(id: u64) -> Option<Cell> {
        (id != 0 && id.trailing_zeros().is_multiple_of(2) && id >> (2 * BITS + 1) == 0)
            .then_some(Cell(id))
    }

    pub fn id(self) -> u64 {
        self.0
    }

    /// The lowest id of a cell inside this one.
    pub fn first(self) -> u64 {
        self.0 - (self.low_bit() - 1)
    }

    /// The highest id of a cell inside this one.
    pub fn last(self) -> u64 {
        self.0 + (self.low_bit() - 1)
    }

    /// The cells this one lies in, nearest first, up to the whole map.
    pub fn ancestors(self) -> impl Iterator<Item = Cell> {
        std::iter::successors(self.parent(), |cell| cell.parent())
    }

    fn parent(self) -> Option<Cell> {
        (self != Self::WORLD).then(|| self.at_height(self.height() + 1))
    }

    /// How many times larger than the smallest cells it is, as a power of 4:
    /// 0 for a stored point's, 30 for the whole map.
    pub fn height(self) -> u32 {
        self.0.trailing_zeros() / 2
    }

    /// The cell of `height`, no less than its own, that this one lies in.
    pub fn at_height(self, height: u32) -> Cell {
        debug_assert!((self.height()..=BITS).contains(&height));
        let low = 1 << (2 * height);
        Cell(self.0 & !(low - 1) | low)
    }

    /// Whether this cell lies in `outer` and away from its border, so that
    /// whatever comes near this cell is in that one.
    pub fn clear_within(self, outer: Cell) -> bool {
        let ((a, inner_side), (b, side)) = (self.square(), outer.square());
        [(a.x, b.x), (a.y, b.y)]
            .iter()
            .all(|(low, outer_low)| low > outer_low && low + inner_side < outer_low + side)
    }

    fn children(self) -> Option<[Cell; 4]> {
        let low = self.low_bit() >> 2;
        (low != 0).then(|| [0, 1, 2, 3].map(|i| Cell(self.0 - self.low_bit() + (2 * i + 1) * low)))
    }

    fn low_bit(self) -> u64 {
        self.0 & self.0.wrapping_neg()
    }

    /// The cell's square: its low corner and its side, in grid steps. The
    /// smallest cells are centred on the stored points, so none is ever on the
    /// border of two.
    fn square(self) -> (Coord<f64>, f64) {
        let corner = (self.0 - self.low_bit()) >> 1;
        let side = (1u64 << (self.0.trailing_zeros() / 2)) as f64;
        let (x, y) = (
            gather(corner) as f64 - 0.5,
            gather(corner >> 1) as f64 - 0.5,
        );
        (Coord { x, y }, side)
    }
}

/// `n`'s low 32 bits, each moved to twice its place.
fn spread(mut n: u64) -> u64 {
    n = (n | n << 16) & 0x0000_FFFF_0000_FFFF;
    n = (n | n << 8) & 0x00FF_00FF_00FF_00FF;
    n = (n | n << 4) & 0x0F0F_0F0F_0F0F_0F0F;
    n = (n | n << 2) & 0x3333_3333_3333_3333;
    (n | n << 1) & 0x5555_5555_5555_5555
}

/// The inverse of [`spread`], ignoring the odd bits.
fn gather(mut n: u64) -> u64 {
    n &= 0x5555_5555_5555_5555;
    n = (n | n >> 1) & 0x3333_3333_3333_3333;
    n = (n | n >> 2) & 0x0F0F_0F0F_0F0F_0F0F;
    n = (n | n >> 4) & 0x00FF_00FF_00FF_00FF;
    n = (n | n >> 8) & 0x0000_FFFF_0000_FFFF;
    (n | n >> 16) & 0x0000_0000_FFFF_FFFF
}

/// A stored point as a geometry.
pub fn point(bits: GeoPointBits) -> Geometry<f64> {
    geo::Point::new(bits.lng(), bits.lat()).into()
}

/// WKT in CRS84, GeoSPARQL's default reference system, named or not. Text in
/// another one is no geometry here: its coordinates mean something else.
///
/// A point takes the precision a stored one has ([`GeoPointBits`]), so the
/// same point is equal to itself whether it was stored or written in a query.
pub fn parse_wkt(text: &str) -> Option<Geometry<f64>> {
    const CRS84: &str = "<http://www.opengis.net/def/crs/OGC/1.3/CRS84>";
    let text = text.trim_start();
    let text = text.strip_prefix(CRS84).unwrap_or(text);
    match text.parse::<wkt::Wkt<f64>>().ok()?.try_into().ok()? {
        Geometry::Point(p) => GeoPointBits::new(p.y(), p.x()).map(point),
        shape => {
            let valid = shape.coords_iter().all(on_map);
            valid.then_some(shape)
        }
    }
}

/// `shape` as WKT, in CRS84: what [`parse_wkt`] reads.
pub fn write_wkt(shape: &Geometry<f64>) -> String {
    wkt::ToWkt::wkt_string(shape)
}

/// Whether `at` is a longitude and a latitude.
fn on_map(at: Coord<f64>) -> bool {
    at.x.abs() <= 180.0 && at.y.abs() <= 90.0
}

/// The cells that hold every place within `meters` of a point, a few more
/// besides, none in another: those of the box around the circle, two boxes
/// where it crosses the antimeridian.
pub fn cells_near(at: GeoPointBits, meters: f64) -> Vec<Cell> {
    const LIMIT: usize = 16;
    let angle = meters / EARTH_RADIUS_M;
    let (lat, lng) = (at.lat().to_radians(), at.lng());
    // Beyond rounding, both the stored points' and this function's.
    let wider = |radians: f64| radians.to_degrees() * (1.0 + 1e-9) + 1e-6;
    let (south, north) = (at.lat() - wider(angle), at.lat() + wider(angle));
    // A circle with a pole in it has every longitude.
    let east = if south <= -90.0 || north >= 90.0 {
        180.0
    } else {
        wider((angle.sin() / lat.cos()).min(1.0).asin())
    };
    let sides = match (lng - east, lng + east) {
        _ if east >= 180.0 => vec![(-180.0, 180.0)],
        (west, east) if west < -180.0 => vec![(west + 360.0, 180.0), (-180.0, east)],
        (west, east) if east > 180.0 => vec![(west, 180.0), (-180.0, east - 360.0)],
        sides => vec![sides],
    };
    let mut cells: Vec<Cell> = sides
        .into_iter()
        .flat_map(|(west, east)| {
            let corner = |x: f64, y: f64| Coord {
                x: x.clamp(-180.0, 180.0),
                y: y.clamp(-90.0, 90.0),
            };
            cover(
                &geo_types::Rect::new(corner(west, south), corner(east, north)).into(),
                LIMIT,
            )
        })
        .map(|covered| covered.cell)
        .collect();
    cells.sort_unstable();
    cells.dedup();
    // The two boxes can share a coarse cell: keep the cells disjoint.
    let all = cells.clone();
    cells.retain(|cell| {
        !cell
            .ancestors()
            .any(|outer| all.binary_search(&outer).is_ok())
    });
    cells
}

/// A cell of a shape's covering.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Covered {
    pub cell: Cell,
    /// The shape's interior contains all of the cell.
    pub inside: bool,
}

/// The cells `shape` is indexed under: [`cover`] at the detail it is worth.
///
/// A row costs about what a few of a shape's points do, and saves reading all
/// of them for a point in an inside cell. So a parcel of a few corners takes 8,
/// and a boundary of thousands up to 128, which answers for 7 to 8 of every 10
/// points in a US state, county or city (TIGER/Line 2026) without the shape.
pub fn index_cells(shape: &Geometry<f64>) -> Vec<Covered> {
    cover(shape, (shape.coords_count() / 16).clamp(8, 128))
}

/// The disjoint cells `shape` lies in, by id, at most `limit` of them unless
/// its coarsest covering needs more: the largest cells its edge crosses are
/// divided first. Empty for an empty shape, and for one with a coordinate off
/// the map.
///
/// The same shape always gets the same cells, which is what lets a retraction
/// find the rows its assertion wrote.
pub fn cover(shape: &Geometry<f64>, limit: usize) -> Vec<Covered> {
    let Some(edges) = Edges::of(shape) else {
        return Vec::new();
    };
    let mut done: Vec<Covered> = Vec::new();
    // Cells an edge crosses, largest first, then by id.
    let mut open = BinaryHeap::from([Crossed {
        side: Cell::WORLD.low_bit(),
        cell: Cell::WORLD,
        edges: (0..edges.segments.len() as u32).collect(),
    }]);
    while let Some(crossed) = open.pop() {
        let Some(children) = crossed.cell.children() else {
            done.push(Covered {
                cell: crossed.cell,
                inside: false,
            });
            continue;
        };
        let mut inside = Vec::new();
        let mut on_edge = Vec::new();
        for cell in children {
            let (corner, side) = cell.square();
            let crossing: Vec<u32> = crossed
                .edges
                .iter()
                .copied()
                .filter(|&i| crosses(edges.segments[i as usize], corner, side))
                .collect();
            if !crossing.is_empty() {
                on_edge.push(Crossed {
                    side: cell.low_bit(),
                    cell,
                    edges: crossing,
                });
            } else if edges.contain(Coord {
                x: corner.x + side / 2.0,
                y: corner.y + side / 2.0,
            }) {
                inside.push(Covered { cell, inside: true });
            }
        }
        let growth = inside.len() + on_edge.len();
        // A single child narrows the covering for free.
        if growth > 1 && done.len() + open.len() + growth > limit {
            done.push(Covered {
                cell: crossed.cell,
                inside: false,
            });
            continue;
        }
        done.extend(inside);
        open.extend(on_edge);
    }
    done.sort_unstable();
    done
}

/// A cell an edge of the shape crosses, with the edges that do.
struct Crossed {
    side: u64,
    cell: Cell,
    edges: Vec<u32>,
}

impl Crossed {
    fn key(&self) -> (u64, std::cmp::Reverse<Cell>) {
        (self.side, std::cmp::Reverse(self.cell))
    }
}

impl PartialEq for Crossed {
    fn eq(&self, other: &Self) -> bool {
        self.key() == other.key()
    }
}
impl Eq for Crossed {}
impl PartialOrd for Crossed {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Crossed {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.key().cmp(&other.key())
    }
}

type Segment = [Coord<f64>; 2];

/// A shape's edges on the grid. A point is an edge from itself to itself.
struct Edges {
    segments: Vec<Segment>,
    /// The polygons' edges: the ranges of `segments` each polygon's rings are.
    /// Polygons of one shape may overlap, so each decides its own interior.
    polygons: Vec<std::ops::Range<usize>>,
}

impl Edges {
    fn of(shape: &Geometry<f64>) -> Option<Edges> {
        if !shape.coords_iter().all(on_map) {
            return None;
        }
        let mut edges = Edges {
            segments: Vec::new(),
            polygons: Vec::new(),
        };
        edges.add(shape);
        (!edges.segments.is_empty()).then_some(edges)
    }

    fn add(&mut self, shape: &Geometry<f64>) {
        match shape {
            Geometry::Point(p) => self.add_line(&[p.0]),
            Geometry::MultiPoint(points) => points.iter().for_each(|p| self.add_line(&[p.0])),
            Geometry::Line(line) => self.add_line(&[line.start, line.end]),
            Geometry::LineString(line) => self.add_line(&line.0),
            Geometry::MultiLineString(lines) => lines.iter().for_each(|l| self.add_line(&l.0)),
            Geometry::Polygon(p) => self.add_polygon(p.exterior(), p.interiors()),
            Geometry::MultiPolygon(polygons) => polygons
                .iter()
                .for_each(|p| self.add_polygon(p.exterior(), p.interiors())),
            Geometry::Rect(r) => self.add(&r.to_polygon().into()),
            Geometry::Triangle(t) => self.add(&t.to_polygon().into()),
            Geometry::GeometryCollection(shapes) => shapes.iter().for_each(|s| self.add(s)),
        }
    }

    fn add_line(&mut self, line: &[Coord<f64>]) {
        let on_grid = |c: &Coord<f64>| Coord {
            x: (c.x + 180.0) / 360.0 * STEPS,
            y: (c.y + 90.0) / 180.0 * STEPS,
        };
        match line {
            [point] => self.segments.push([on_grid(point); 2]),
            _ => self
                .segments
                .extend(line.windows(2).map(|w| [on_grid(&w[0]), on_grid(&w[1])])),
        }
    }

    fn add_polygon(&mut self, exterior: &LineString<f64>, holes: &[LineString<f64>]) {
        let start = self.segments.len();
        self.add_line(&exterior.0);
        holes.iter().for_each(|hole| self.add_line(&hole.0));
        self.polygons.push(start..self.segments.len());
    }

    /// Whether a polygon's interior has `at`, which no edge comes near.
    fn contain(&self, at: Coord<f64>) -> bool {
        self.polygons.iter().any(|polygon| {
            let crossed = self.segments[polygon.clone()]
                .iter()
                .filter(|[a, b]| {
                    (a.y > at.y) != (b.y > at.y)
                        && at.x < (b.x - a.x) * (at.y - a.y) / (b.y - a.y) + a.x
                })
                .count();
            crossed % 2 == 1
        })
    }
}

/// Whether `segment` comes within [`SLACK`] of the square at `corner`.
fn crosses([a, b]: Segment, corner: Coord<f64>, side: f64) -> bool {
    let (low, high) = (
        Coord {
            x: corner.x - SLACK,
            y: corner.y - SLACK,
        },
        Coord {
            x: corner.x + side + SLACK,
            y: corner.y + side + SLACK,
        },
    );
    // Clip the segment to the square one axis at a time.
    let (mut from, mut to) = (0.0f64, 1.0f64);
    for (start, delta, low, high) in [
        (a.x, b.x - a.x, low.x, high.x),
        (a.y, b.y - a.y, low.y, high.y),
    ] {
        if delta == 0.0 {
            if start < low || start > high {
                return false;
            }
            continue;
        }
        let (t0, t1) = ((low - start) / delta, (high - start) / delta);
        from = from.max(t0.min(t1));
        to = to.min(t0.max(t1));
    }
    // A segment through a corner alone may round either way: keep it.
    from <= to + 1e-12
}

#[cfg(test)]
mod tests {
    use super::*;
    use geo::{Contains, Intersects};
    use geo_types::{point, polygon, MultiPolygon, Point, Polygon};

    /// Numbers that look random and are the same every run.
    struct Numbers(u64);
    impl Numbers {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        }
        fn between(&mut self, low: f64, high: f64) -> f64 {
            low + self.next() * (high - low)
        }
    }

    fn stored(x: f64, y: f64) -> (Cell, Point<f64>) {
        let bits = GeoPointBits::new(y, x).unwrap();
        (Cell::of_point(bits), Point::new(bits.lng(), bits.lat()))
    }

    /// A star-shaped polygon, with a hole in every other one.
    fn star(numbers: &mut Numbers, x: f64, y: f64, size: f64, corners: usize) -> Polygon<f64> {
        let mut ring = |scale: f64| -> LineString<f64> {
            (0..corners)
                .map(|i| {
                    let turn = i as f64 / corners as f64 * std::f64::consts::TAU;
                    let reach = size * scale * numbers.between(0.4, 1.0);
                    (
                        (x + reach * turn.cos()).clamp(-180.0, 180.0),
                        (y + reach * turn.sin()).clamp(-90.0, 90.0),
                    )
                })
                .collect::<Vec<_>>()
                .into()
        };
        let exterior = ring(1.0);
        let holes = if corners.is_multiple_of(2) {
            vec![ring(0.3)]
        } else {
            vec![]
        };
        Polygon::new(exterior, holes)
    }

    #[test]
    fn a_cell_holds_what_its_ancestors_say_it_does() {
        let (cell, _) = stored(-112.074, 33.4484);
        assert_eq!(cell.first(), cell.last());
        let ancestors: Vec<Cell> = cell.ancestors().collect();
        assert_eq!(ancestors.len(), BITS as usize);
        assert_eq!(ancestors.last(), Some(&Cell::WORLD));
        for ancestor in ancestors {
            assert!((ancestor.first()..=ancestor.last()).contains(&cell.id()));
            assert_eq!(Cell::from_id(ancestor.id()), Some(ancestor));
            let children = ancestor.children().unwrap();
            assert!(children.iter().all(|c| c.parent() == Some(ancestor)));
            assert_eq!(children[0].first(), ancestor.first());
            assert_eq!(children[3].last(), ancestor.last());
        }
        assert_eq!(Cell::from_id(0), None);
        assert_eq!(Cell::from_id(2), None);
    }

    /// Every point a shape has lies in a cell of its covering, and every point
    /// of an inside cell is one the shape contains, from a parcel's size to a
    /// country's, over the whole map.
    #[test]
    fn a_covering_agrees_with_the_shape_at_every_point() {
        let mut numbers = Numbers(7);
        let mut tally = std::collections::BTreeMap::new();
        for round in 0..400 {
            let size = 10f64.powf(numbers.between(-4.0, 1.5));
            let (x, y) = (numbers.between(-180.0, 180.0), numbers.between(-90.0, 90.0));
            let corners = 3 + round % 60;
            let shape: Geometry<f64> = if round % 7 == 0 {
                // Parts that may overlap.
                MultiPolygon(vec![
                    star(&mut numbers, x, y, size, corners),
                    star(&mut numbers, (x + size).min(180.0), y, size, corners),
                ])
                .into()
            } else {
                star(&mut numbers, x, y, size, corners).into()
            };
            let limit = [8, 16, 32, 64, 128][round % 5];
            let cells = cover(&shape, limit);
            let (inside_hits, hits) = tally.entry(limit).or_insert((0, 0));
            assert!(!cells.is_empty() && cells.len() <= limit.max(4));
            assert!(cells
                .windows(2)
                .all(|w| w[0].cell.last() < w[1].cell.first()));
            for _ in 0..200 {
                let (cell, point) = stored(
                    numbers.between(x - size, x + size).clamp(-180.0, 180.0),
                    numbers.between(y - size, y + size).clamp(-90.0, 90.0),
                );
                let found = cells
                    .iter()
                    .find(|c| (c.cell.first()..=c.cell.last()).contains(&cell.id()));
                if shape.intersects(&point) {
                    *hits += 1;
                    assert!(found.is_some(), "missed {point:?} of {shape:?}");
                }
                if found.is_some_and(|c| c.inside) {
                    *inside_hits += 1;
                    assert!(shape.contains(&point), "{point:?} is not in {shape:?}");
                }
            }
        }
        for (limit, (inside, hits)) in tally {
            println!("{limit} cells: {inside} of {hits} points need no shape");
            assert!(hits > 5_000 && (limit < 64 || inside > hits / 10));
        }
    }

    #[test]
    fn points_lines_and_the_edges_of_the_map_are_covered() {
        let (cell, point) = stored(-112.074, 33.4484);
        let covered = cover(&point.into(), 8);
        assert_eq!(covered.len(), 1);
        assert!(covered[0].cell == cell || cell.ancestors().any(|c| c == covered[0].cell));
        for corner in [(-180.0, -90.0), (180.0, 90.0), (180.0, -90.0), (0.0, 0.0)] {
            let (cell, point) = stored(corner.0, corner.1);
            assert!(cover(&point.into(), 8)
                .iter()
                .any(|c| (c.cell.first()..=c.cell.last()).contains(&cell.id())));
        }
        let line: Geometry<f64> = LineString::from(vec![(0.0, 0.0), (10.0, 10.0)]).into();
        assert!(cover(&line, 16).iter().all(|c| !c.inside));
        let world = polygon![(x: -180.0, y: -90.0), (x: 180.0, y: -90.0), (x: 180.0, y: 90.0), (x: -180.0, y: 90.0)];
        assert!(cover(&world.into(), 16).iter().any(|c| c.inside));
        assert!(cover(&point! { x: 181.0, y: 0.0 }.into(), 8).is_empty());
        assert!(cover(&LineString::<f64>::new(vec![]).into(), 8).is_empty());
    }

    #[test]
    fn a_point_is_its_cell_and_back() {
        let mut numbers = Numbers(3);
        for _ in 0..1000 {
            let at = GeoPointBits::new(
                numbers.next() * 180.0 - 90.0,
                numbers.next() * 360.0 - 180.0,
            )
            .unwrap();
            let cell = Cell::of_point(at);
            assert_eq!((cell.height(), cell.as_point()), (0, Some(at)));
            let outer = cell.at_height(1 + (numbers.next() * 29.0) as u32);
            assert_eq!(outer.as_point(), None);
            assert!(cell.ancestors().any(|c| c == outer));
            assert!((outer.first()..=outer.last()).contains(&cell.id()));
        }
        let corner = Cell::of_point(GeoPointBits::new(-90.0, -180.0).unwrap());
        assert!(!corner.clear_within(corner.at_height(3)));
        assert!(!corner.clear_within(corner));
    }

    /// Whatever the circle, over a pole or the antimeridian, no place in it
    /// is outside its cells, and each is in one of them.
    #[test]
    fn the_cells_near_a_point_hold_every_place_near_it() {
        let mut numbers = Numbers(9);
        let mut near = 0;
        for round in 0..400 {
            let (lat, lng) = match round % 4 {
                0 => (89.0 + numbers.next(), numbers.next() * 360.0 - 180.0),
                1 => (numbers.next() * 180.0 - 90.0, 179.5 + numbers.next() / 2.0),
                2 => (-numbers.next() - 89.0, -180.0),
                _ => (
                    numbers.next() * 180.0 - 90.0,
                    numbers.next() * 360.0 - 180.0,
                ),
            };
            let at = GeoPointBits::new(lat, lng).unwrap();
            let meters = 10f64.powf(numbers.next() * 7.4);
            let cells = cells_near(at, meters);
            for _ in 0..200 {
                // Around the point, by its radius and direction.
                let (away, turn) = (
                    meters / EARTH_RADIUS_M * (numbers.next() * 1.1),
                    numbers.next() * std::f64::consts::TAU,
                );
                let (from, x) = (at.lat().to_radians(), at.lng().to_radians());
                let to = (from.sin() * away.cos() + from.cos() * away.sin() * turn.cos()).asin();
                let y = x
                    + (turn.sin() * away.sin() * from.cos())
                        .atan2(away.cos() - from.sin() * to.sin());
                let lng = (y.to_degrees() + 540.0).rem_euclid(360.0) - 180.0;
                let place = GeoPointBits::new(to.to_degrees().clamp(-90.0, 90.0), lng).unwrap();
                let d = fluree_db_core::geo::haversine_distance(
                    at.lat(),
                    at.lng(),
                    place.lat(),
                    place.lng(),
                );
                let id = Cell::of_point(place).id();
                let holding = cells
                    .iter()
                    .filter(|c| (c.first()..=c.last()).contains(&id))
                    .count();
                assert!(holding <= 1, "cells overlap");
                if d <= meters {
                    near += 1;
                    assert_eq!(holding, 1, "{d} m of {meters} around {at:?}: {place:?}");
                }
            }
        }
        assert!(near > 10_000);
    }
}
