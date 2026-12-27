//! Binary index wire formats: FIR6 (index root), FBR3 (branch), FLI3 (leaf),
//! leaflet column encoding, run record layout, and stats/schema encoding.

pub mod branch;
pub mod class_store;
pub mod column_block;
pub mod expanded_cas;
pub mod history_sidecar;
pub mod index_root;
pub mod leaf;
pub mod leaflet;
pub mod pool_delta;
pub mod run_record;
pub mod run_record_v2;
#[cfg(not(target_arch = "wasm32"))]
pub mod shape_cells;
pub mod stats_store;
pub mod stats_wire;
pub mod transitions;
pub mod wire_helpers;
