//! The cells of the shapes a build writes, for the map order's rows
//! ([`fluree_db_binary_index::format::shape_cells`]).

use fluree_db_binary_index::format::run_record::RunRecord;
use fluree_db_binary_index::format::shape_cells::{cells_of, PackedCells, ShapeCells};
use fluree_db_core::o_type_registry::OTypeRegistry;
use fluree_db_core::DatatypeDictId;
use rayon::prelude::*;
use rustc_hash::FxHashMap;

/// Insert the cells of the shapes `records` hold that `cells` lacks, in
/// parallel: `strings` are the texts their string ids name, and `rename` gives
/// the id each is inserted under.
pub(crate) fn cover_shapes(
    cells: &mut ShapeCells,
    registry: &OTypeRegistry,
    records: &[RunRecord],
    strings: &[Vec<u8>],
    rename: impl Fn(u32) -> Result<u32, String>,
) -> Result<(), String> {
    let Some(wkt) = registry.wkt_literal() else {
        return Ok(());
    };
    let mut shapes: FxHashMap<u32, &str> = FxHashMap::default();
    for record in records {
        let o_type = registry.resolve(
            record.obj_kind(),
            DatatypeDictId::from_u16(record.dt),
            record.lang_id,
        );
        if o_type != wkt {
            continue;
        }
        let local = record.o_key as u32;
        let id = rename(local)?;
        if cells.contains(id) || shapes.contains_key(&id) {
            continue;
        }
        let text = strings
            .get(local as usize)
            .and_then(|bytes| std::str::from_utf8(bytes).ok())
            .ok_or_else(|| format!("shape {local} has no text"))?;
        shapes.insert(id, text);
    }
    let covered: Vec<(u32, PackedCells)> = shapes
        .into_par_iter()
        .map(|(id, text)| (id, cells_of(text)))
        .collect();
    for (id, shape) in covered {
        cells.insert(id, shape);
    }
    Ok(())
}
