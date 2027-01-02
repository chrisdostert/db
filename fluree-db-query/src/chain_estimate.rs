//! The running row estimate of a WHERE join block.

use std::collections::HashSet;

use fluree_db_core::StatsView;

use crate::ir::triple::TriplePattern;
use crate::plan_node::StepEstimate;
use crate::var_registry::VarId;

/// The rows estimated to enter each step of one join block, threaded through
/// the block so every choice along the chain, and `EXPLAIN`, reads one number.
pub(crate) struct ChainEstimate<'a> {
    stats: Option<&'a StatsView>,
    /// Running product of the estimates of the steps so far.
    rows: f64,
    /// The latest step's estimate; `None` before the first, or without stats.
    step: Option<StepEstimate>,
}

impl<'a> ChainEstimate<'a> {
    /// A chain on top of a left side estimated to produce `left_rows` (one
    /// row when it reports none).
    pub(crate) fn new(stats: Option<&'a StatsView>, left_rows: Option<usize>) -> Self {
        Self {
            stats,
            rows: left_rows.map_or(1.0, |n| (n as f64).max(1.0)),
            step: None,
        }
    }

    pub(crate) fn stats(&self) -> Option<&'a StatsView> {
        self.stats
    }

    /// Advance past `tp`, in chain order, before its operator is built.
    /// `bound` is what the chain to its left binds.
    pub(crate) fn before_step(&mut self, tp: &TriplePattern, bound: &HashSet<VarId>) {
        self.step = self.stats.map(|stats| {
            let input_rows = self.rows;
            let pattern_rows = crate::planner::estimate_triple_row_count(tp, bound, Some(stats));
            self.rows *= pattern_rows;
            StepEstimate {
                input_rows,
                pattern_rows,
                output_rows: self.rows,
            }
        });
    }

    pub(crate) fn step(&self) -> Option<StepEstimate> {
        self.step
    }

    /// The rows entering the latest step.
    pub(crate) fn input_rows(&self) -> Option<f64> {
        self.step.map(|step| step.input_rows)
    }
}
