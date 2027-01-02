//! Rows that ask a node for several of its predicates, read in one scan.
//!
//! `VALUES ?s { … } VALUES ?p { … } ?s ?p ?o`, the read of these properties
//! of these things, drives the join with every pair of the two; so does what
//! these things are the object of, by these properties. A scan per pair opens
//! the same node's few rows once for each predicate asked; here the pairs of
//! a node share one scan of it, whose rows each pair takes its predicate's
//! from. A node with more rows than a batch, where seeking each predicate is
//! the cheaper, is left to the scan per pair.
//!
//! As with other unordered physical plans, output order is not guaranteed.

use super::*;

/// The fewest rows asking one node that a shared scan is opened for.
const SHARED_FROM: usize = 3;

/// What the pairs of a node and a predicate are read from the left as.
#[derive(Clone, Copy)]
pub(super) struct Pairs {
    /// Which end of the right pattern the node is.
    end: PatternPosition,
    node: usize,
    predicate: usize,
}

/// The pairs `binds` bind, when a scan of the node alone answers `pattern`:
/// one end and the predicate are bound from the left, and the other end is a
/// variable of its own nothing bounds.
pub(super) fn eligible(
    binds: &[BindInstruction],
    pattern: &TriplePattern,
    has_bounds: bool,
) -> Option<Pairs> {
    let (Ref::Var(s), Ref::Var(p), Term::Var(o)) = (&pattern.s, &pattern.p, &pattern.o) else {
        return None;
    };
    if s == p || p == o || has_bounds || pattern.dtc.is_some() {
        return None;
    }
    let (node, predicate) = match binds {
        [a, b] if b.position == PatternPosition::Predicate => (a, b),
        [b, a] if b.position == PatternPosition::Predicate => (a, b),
        _ => return None,
    };
    Some(Pairs {
        end: node.position,
        node: node.left_col,
        predicate: predicate.left_col,
    })
}

/// Whether a scan with the predicate left open yields `p`'s rows as one with
/// it bound does. The links of annotations are the exception: an open scan
/// hides those of the older encoding, and a bound one reads the others by
/// their own rule.
fn is_plain(p: &Ref) -> bool {
    match p {
        Ref::Sid(sid) => !fluree_db_core::is_annotation_predicate(sid),
        Ref::Iri(iri) => !iri.contains("reifies"),
        Ref::Var(_) => false,
    }
}

impl NestedLoopJoinOperator {
    /// Whether this execution may share scans: a current read, with nothing
    /// that says otherwise of one predicate's rows than of another's.
    pub(super) fn shares_nodes(&self, ctx: &ExecutionContext<'_>) -> bool {
        self.by_node.is_some()
            && !self.hide_list_members
            && !crate::execute::fast_paths_disabled()
            && self.mode.is_current()
            && !ctx.is_history_range()
            && !ctx.eager_materialization
            && !ctx.reasoning_active
            && ctx.policy_enforcer.as_ref().is_none_or(|p| p.is_root())
    }

    /// Take the whole current left batch, as the rows that share a node and
    /// those left to a scan each: a literal's, which equals others unlike it.
    pub(super) fn group_by_node(&mut self, view: Option<&TermView>) -> Result<()> {
        let Some(Pairs {
            node, predicate, ..
        }) = self.by_node
        else {
            return Ok(());
        };
        let batch_idx = self.ensure_current_batch_stored();
        let left = Arc::clone(&self.stored_left_batches[batch_idx]);
        let mut groups: Vec<Vec<usize>> = Vec::new();
        let mut group_of: FxHashMap<&Binding, usize> = FxHashMap::default();
        let mut plain: FxHashMap<&Binding, bool> = FxHashMap::default();
        for row in 0..left.len() {
            if self.has_poisoned_binding(&left, row) || self.has_invalid_binding_type(&left, row) {
                continue;
            }
            let of = left.get_by_col(row, node);
            let asked = left.get_by_col(row, predicate);
            let plain = match plain.get(asked) {
                Some(plain) => *plain,
                None => {
                    let mut pattern = self.right_pattern.clone();
                    let position = PatternPosition::Predicate;
                    substitute_binding(&mut pattern, position, asked, view, &mut None)?;
                    *plain.entry(asked).or_insert(is_plain(&pattern.p))
                }
            };
            if !of.is_iri_type() || !plain {
                self.per_row_backlog.push_back((batch_idx, row));
                continue;
            }
            let group = *group_of.entry(of).or_insert_with(|| {
                groups.push(Vec::new());
                groups.len() - 1
            });
            groups[group].push(row);
        }
        for rows in groups {
            if rows.len() >= SHARED_FROM {
                self.node_groups.push_back((batch_idx, rows));
            } else {
                self.per_row_backlog
                    .extend(rows.into_iter().map(|row| (batch_idx, row)));
            }
        }
        self.current_left_row = left.len();
        Ok(())
    }

    /// Read the node `rows` ask, once, and pair each with the rows of its
    /// predicate.
    pub(super) async fn read_by_node(
        &mut self,
        ctx: &ExecutionContext<'_>,
        batch_idx: usize,
        rows: Vec<usize>,
        view: Option<&TermView>,
    ) -> Result<()> {
        let Some(Pairs {
            end,
            node,
            predicate,
        }) = self.by_node
        else {
            return Ok(());
        };
        let Ref::Var(asked) = self.right_pattern.p else {
            return Ok(());
        };
        let left = Arc::clone(&self.stored_left_batches[batch_idx]);
        let (mut pattern, mut resolved) = (self.right_pattern.clone(), None);
        let of = left.get_by_col(rows[0], node);
        let bound = substitute_binding(&mut pattern, end, of, view, &mut resolved)?;
        if bound != Substitution::Bound {
            self.per_row_backlog
                .extend(rows.into_iter().map(|row| (batch_idx, row)));
            return Ok(());
        }
        let emit = EmitMask {
            p: true,
            ..self.right_emit
        };
        let mut scan = make_right_scan(
            pattern,
            None,
            emit,
            self.right_scan_inline_ops.clone(),
            None,
            resolved,
            self.mode,
            false,
        );
        scan.open(ctx).await?;
        let mut read = Vec::new();
        let mut len = 0;
        while let Some(batch) = scan.next_batch(ctx).await? {
            ctx.check_cancelled()?;
            len += batch.len();
            if len >= ctx.batch_size {
                break;
            }
            read.push(batch);
        }
        scan.close();
        if len >= ctx.batch_size {
            self.per_row_backlog
                .extend(rows.into_iter().map(|row| (batch_idx, row)));
            return Ok(());
        }
        tracing::debug!(predicates = rows.len(), rows = len, "node read once");

        for batch in read.iter().filter(|b| !b.is_empty()) {
            let schema = batch.schema();
            let Some(col) = schema.iter().position(|v| *v == asked) else {
                return Err(QueryError::Internal(
                    "a node's scan did not say which predicate each row is of".into(),
                ));
            };
            let kept: Vec<usize> = (0..schema.len()).filter(|c| *c != col).collect();
            let rest: Arc<[VarId]> = kept.iter().map(|c| schema[*c]).collect();
            // A node's rows are sorted by predicate: each run is one's.
            let mut start = 0;
            while start < batch.len() {
                let p = batch.get_by_col(start, col);
                let end = (start + 1..batch.len())
                    .find(|row| batch.get_by_col(*row, col) != p)
                    .unwrap_or(batch.len());
                let mut run = None;
                for row in &rows {
                    let wanted = left.get_by_col(*row, predicate);
                    if !(wanted.eq_for_join(p) || same_term(wanted, p, &self.norm)?) {
                        continue;
                    }
                    let run = match &run {
                        Some(run) => run,
                        None => run.insert(if kept.is_empty() {
                            Batch::empty_schema_with_len(end - start)
                        } else {
                            let columns = kept.iter().map(|c| {
                                (start..end)
                                    .map(|row| batch.get_by_col(row, *c).clone())
                                    .collect()
                            });
                            Batch::new(Arc::clone(&rest), columns.collect())?
                        }),
                    };
                    self.pending_output
                        .push_back((BatchRef::Stored(batch_idx), *row, run.clone()));
                }
                start = end;
            }
        }
        Ok(())
    }
}
