//! The rows of the map order ([`RunSortOrder::Cell`]): for each geometry
//! fact, one per map cell it lies in.
//!
//! They are derived from the fact alone, wherever an index is written or a
//! fact is laid over one, so a retraction derives the rows its assertion did
//! and every rule about a fact (its history, what a later event supersedes)
//! holds for its rows without knowing of them.
//!
//! A row is the fact's own, with `o_key` the cell. A point's keeps its list
//! place in `o_i`, and its cell is the point. A shape's has the type
//! [`OType::MAP_CELL`], whatever type its text has in this ledger, and
//! its `o_i` is a [`ShapeRef`]: the text, and whether the cell is inside it.
//!
//! [`RunSortOrder::Cell`]: super::run_record::RunSortOrder::Cell

use super::run_record::LIST_INDEX_NONE;
use super::run_record_v2::RunRecordV2;
use fluree_db_core::o_type::OType;
use fluree_db_core::o_type_registry::OTypeRegistry;
use fluree_db_core::GeoPointBits;
use fluree_db_spatial::cells::{index_cells, parse_wkt, Cell};
use rustc_hash::FxHashMap;
use std::io;

/// What a shape's row says in `o_i`: `string id (32) | list place (31) |
/// inside (1)`. The place is hashed: it only tells apart the rows of one
/// shape held twice by the same subject and property.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ShapeRef {
    /// The shape's text.
    pub string_id: u32,
    /// The shape contains all of the row's cell.
    pub inside: bool,
}

impl ShapeRef {
    fn pack(self, place: u64) -> u64 {
        let place = match place {
            LIST_INDEX_NONE => 0,
            place => place.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 33 | 1,
        };
        u64::from(self.string_id) << 32 | place << 1 | u64::from(self.inside)
    }

    pub fn unpack(o_i: u64) -> Self {
        Self {
            string_id: (o_i >> 32) as u32,
            inside: o_i & 1 == 1,
        }
    }
}

/// The cells of one shape, by id: each `cell id << 1 | inside`.
pub type PackedCells = Box<[u64]>;

/// The cells `text` is indexed under; none if it is no geometry.
pub fn cells_of(text: &str) -> PackedCells {
    parse_wkt(text).map_or_else(Box::default, |shape| {
        index_cells(&shape)
            .into_iter()
            .map(|c| c.cell.id() << 1 | u64::from(c.inside))
            .collect()
    })
}

/// The cells of the shapes a batch of facts holds, by their text's string id.
#[derive(Clone, Debug, Default)]
pub struct ShapeCells {
    wkt_literal: Option<OType>,
    shapes: FxHashMap<u32, PackedCells>,
}

impl ShapeCells {
    pub fn new(registry: &OTypeRegistry) -> Self {
        Self::of_type(registry.wkt_literal())
    }

    /// For facts whose shapes' text has the type `wkt_literal`.
    pub fn of_type(wkt_literal: Option<OType>) -> Self {
        Self {
            wkt_literal,
            shapes: FxHashMap::default(),
        }
    }

    /// The string id of the text a fact's shape is, if it holds one.
    pub fn shape_of(&self, o_type: u16, o_key: u64) -> Option<u32> {
        (Some(o_type) == self.wkt_literal.map(OType::as_u16)).then_some(o_key as u32)
    }

    pub fn contains(&self, string_id: u32) -> bool {
        self.shapes.contains_key(&string_id)
    }

    pub fn insert(&mut self, string_id: u32, cells: PackedCells) {
        self.shapes.insert(string_id, cells);
    }

    pub fn is_empty(&self) -> bool {
        self.shapes.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (u32, &[u64])> {
        self.shapes.iter().map(|(&id, cells)| (id, &**cells))
    }

    /// Hand `fact`'s rows to `sink`: none for a fact that holds no geometry.
    /// A shape whose cells were not inserted is an error, never a fact quietly
    /// left out of the map.
    pub fn rows(
        &self,
        fact: &RunRecordV2,
        mut sink: impl FnMut(RunRecordV2) -> io::Result<()>,
    ) -> io::Result<()> {
        if fact.o_type == OType::GEO_POINT.as_u16() {
            return sink(RunRecordV2 {
                o_key: Cell::of_point(GeoPointBits(fact.o_key)).id(),
                ..*fact
            });
        }
        let Some(string_id) = self.shape_of(fact.o_type, fact.o_key) else {
            return Ok(());
        };
        let cells = self
            .shapes
            .get(&string_id)
            .ok_or_else(|| io::Error::other(format!("no cells for the shape {string_id}")))?;
        cells.iter().try_for_each(|&packed| {
            let shape = ShapeRef {
                string_id,
                inside: packed & 1 == 1,
            };
            sink(RunRecordV2 {
                o_type: OType::MAP_CELL.as_u16(),
                o_key: packed >> 1,
                o_i: shape.pack(fact.o_i),
                ..*fact
            })
        })
    }

    /// [`Self::rows`] of each event's fact, each with its event's op.
    pub fn events<'a>(
        &self,
        events: impl IntoIterator<Item = &'a (RunRecordV2, u8)>,
    ) -> io::Result<Vec<(RunRecordV2, u8)>> {
        let mut out = Vec::new();
        for (fact, op) in events {
            self.rows(fact, |row| {
                out.push((row, *op));
                Ok(())
            })?;
        }
        Ok(out)
    }

    /// The cells as bytes, for [`Self::decode`]: the type of a shape's text,
    /// then per shape its string id, the number of its cells, and the cells,
    /// all little-endian.
    pub fn encode(&self) -> Vec<u8> {
        let wkt = self.wkt_literal.unwrap_or(OType::RESERVED);
        let mut out = wkt.as_u16().to_le_bytes().to_vec();
        for (id, cells) in self.iter() {
            out.extend(id.to_le_bytes());
            out.extend((cells.len() as u32).to_le_bytes());
            out.extend(cells.iter().flat_map(|c| c.to_le_bytes()));
        }
        out
    }

    /// What [`Self::encode`] wrote, each shape under the id `rename` gives it.
    pub fn decode(bytes: &[u8], rename: impl Fn(u32) -> io::Result<u32>) -> io::Result<Self> {
        let truncated = || io::Error::new(io::ErrorKind::InvalidData, "shape cells: truncated");
        let (wkt, mut rest) = bytes.split_first_chunk::<2>().ok_or_else(truncated)?;
        let wkt = OType::from_u16(u16::from_le_bytes(*wkt));
        let mut read = Self {
            wkt_literal: (wkt != OType::RESERVED).then_some(wkt),
            shapes: FxHashMap::default(),
        };
        while let Some((head, tail)) = rest.split_first_chunk::<8>() {
            let [id, count] = [&head[..4], &head[4..]]
                .map(|word| u32::from_le_bytes(word.try_into().expect("four bytes")));
            let (cells, tail) = tail
                .split_at_checked(count as usize * 8)
                .ok_or_else(truncated)?;
            let cells = cells
                .chunks_exact(8)
                .map(|cell| u64::from_le_bytes(cell.try_into().expect("eight bytes")))
                .collect();
            read.insert(rename(id)?, cells);
            rest = tail;
        }
        rest.is_empty().then_some(read).ok_or_else(truncated)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fluree_db_core::subject_id::SubjectId;
    use fluree_db_core::DatatypeDictId;

    fn fact(o_type: OType, o_key: u64, o_i: u64) -> RunRecordV2 {
        RunRecordV2::new(3, SubjectId(7), 11, o_type, o_key, o_i, 5)
    }

    fn rows(cells: &ShapeCells, fact: &RunRecordV2) -> Vec<RunRecordV2> {
        let mut out = Vec::new();
        cells
            .rows(fact, |row| {
                out.push(row);
                Ok(())
            })
            .unwrap();
        out
    }

    #[test]
    fn a_fact_has_a_row_per_cell_of_its_geometry() {
        let registry = OTypeRegistry::new(&[fluree_vocab::geo::WKT_LITERAL.to_string()]);
        let wkt = OType::customer_datatype(DatatypeDictId::RESERVED_COUNT);
        assert_eq!(registry.wkt_literal(), Some(wkt));
        let mut cells = ShapeCells::new(&registry);
        let circle: Vec<String> = (0..=1000)
            .map(|step| f64::from(step % 1000) / 1000.0 * std::f64::consts::TAU)
            .map(|turn| format!("{} {}", 40.0 * turn.cos(), 40.0 * turn.sin()))
            .collect();
        let circle = cells_of(&format!("POLYGON(({}))", circle.join(", ")));
        assert!(circle.iter().any(|c| c & 1 == 1) && circle.iter().any(|c| c & 1 == 0));
        cells.insert(42, circle.clone());

        let shape = fact(wkt, 42, LIST_INDEX_NONE);
        let of_shape = rows(&cells, &shape);
        assert_eq!(of_shape.len(), circle.len());
        for (row, packed) in of_shape.iter().zip(&circle) {
            assert_eq!(
                (row.s_id, row.p_id, row.t, row.g_id),
                (shape.s_id, 11, 5, 3)
            );
            assert_eq!(row.o_type, OType::MAP_CELL.as_u16());
            assert_eq!(row.o_key, packed >> 1);
            let found = ShapeRef::unpack(row.o_i);
            assert_eq!((found.string_id, found.inside), (42, packed & 1 == 1));
        }
        // Held again as a list member, its rows are other rows of the same shape.
        let listed = rows(&cells, &fact(wkt, 42, 0));
        assert!(listed
            .iter()
            .zip(&of_shape)
            .all(|(a, b)| a.o_i != b.o_i && ShapeRef::unpack(a.o_i) == ShapeRef::unpack(b.o_i)));

        let point = GeoPointBits::new(33.4484, -112.074).unwrap();
        let of_point = rows(&cells, &fact(OType::GEO_POINT, point.as_u64(), 9));
        assert_eq!(of_point.len(), 1);
        assert_eq!(of_point[0].o_key, Cell::of_point(point).id());
        assert_eq!(of_point[0].o_i, 9);

        // The same text as a string is no geometry; an unknown shape is an error.
        assert!(rows(&cells, &fact(OType::XSD_STRING, 42, LIST_INDEX_NONE)).is_empty());
        assert!(cells
            .rows(&fact(wkt, 43, LIST_INDEX_NONE), |_| Ok(()))
            .is_err());
    }

    #[test]
    fn cells_read_back_under_other_ids() {
        let mut cells = ShapeCells::default();
        cells.insert(1, cells_of("LINESTRING(1 1, 2 5)"));
        cells.insert(2, cells_of("not a shape"));
        let bytes = cells.encode();
        let read = ShapeCells::decode(&bytes, |id| Ok(id + 100)).unwrap();
        assert_eq!(read.shapes[&101], cells.shapes[&1]);
        assert!(!read.shapes[&101].is_empty() && read.shapes[&102].is_empty());
        assert!(ShapeCells::decode(&bytes[..bytes.len() - 1], Ok).is_err());
    }
}
