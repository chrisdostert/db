//! A filter that names IRIs is a table of keys.
//!
//! `FILTER(?p IN (<a>, <b>))` and `VALUES ?p { <a> <b> }` ask the same thing
//! of a variable every row binds, but only the table can drive a lookup: a
//! filter waits for its rows, so a join under it reads everything its other
//! patterns match. This rewrite turns the one into the other, so the planner
//! has a single form of "these keys are known" to order joins by.
//!
//! ## Soundness
//!
//! - **IRIs only.** On nodes `=`, `sameTerm` and a join agree: an IRI has one
//!   encoding and no value apart from its term. On literals they do not (see
//!   [`crate::filter_fold`]), so a list holding one stays a filter.
//! - **A variable every row of the group binds.** A filter rejects a row that
//!   leaves its variable unbound; a table would fill it in.
//! - **Each key once**, since a table multiplies rows and a filter does not.
//! - **Beside the pattern that binds the variable.** From there on the
//!   variable is bound either way, so a `MINUS` or `OPTIONAL` that follows
//!   sees the variables it saw before, in fewer rows.

use std::collections::HashSet;

use fluree_db_core::Sid;

use crate::binding::Binding;
use crate::ir::{Expression, Function, Pattern};
use crate::planner::{must_bind_vars, BindTargets};
use crate::var_registry::VarId;

/// Rewrite every filter in `patterns`, at any depth, that names the IRIs a
/// variable may be. A `SERVICE` body is left as written: its endpoint plans it.
pub(crate) fn filters_to_values(
    patterns: Vec<Pattern>,
    encode: &dyn Fn(&str) -> Option<Sid>,
) -> Vec<Pattern> {
    let mut out: Vec<Pattern> = Vec::with_capacity(patterns.len());
    for pattern in patterns {
        out.push(match pattern {
            service @ Pattern::Service(_) => service,
            other => other.map_subpatterns(&mut |inner| filters_to_values(inner, encode)),
        });
    }

    let mut at = 0;
    while at < out.len() {
        let Pattern::Filter(filter) = &out[at] else {
            at += 1;
            continue;
        };
        let mut tables = Vec::new();
        let mut rest = Vec::new();
        for test in filter.conjuncts() {
            match table_of(test, &out, encode) {
                Some(table) => tables.push(table),
                None => rest.push(test.clone()),
            }
        }
        if tables.is_empty() {
            at += 1;
            continue;
        }
        match rest.into_iter().reduce(and) {
            Some(rest) => out[at] = Pattern::Filter(rest),
            None => {
                out.remove(at);
            }
        }
        for (var, rows) in tables {
            let binder = binder_of(&out, var).expect("a table is made only for a bound variable");
            let vars = vec![var];
            out.insert(binder + 1, Pattern::Values { vars, rows });
        }
        // The patterns moved; a rewritten filter has nothing left to rewrite.
        at = 0;
    }
    out
}

fn and(left: Expression, right: Expression) -> Expression {
    Expression::Call {
        func: Function::And,
        args: vec![left, right],
    }
}

/// The table `test` stands for among `patterns`, or `None` to keep the test.
fn table_of(
    test: &Expression,
    patterns: &[Pattern],
    encode: &dyn Fn(&str) -> Option<Sid>,
) -> Option<(VarId, Vec<Vec<Binding>>)> {
    let (var, iris) = named_iris(test)?;
    binder_of(patterns, var)?;
    let mut seen = HashSet::new();
    let mut rows = Vec::with_capacity(iris.len());
    for iri in iris {
        let sid = encode(iri)?;
        if seen.insert(sid.clone()) {
            rows.push(vec![Binding::sid(sid)]);
        }
    }
    Some((var, rows))
}

/// The variable `test` holds for, and the IRIs it holds for: an `IN` list, an
/// equality, or an `||` of those over one variable.
fn named_iris(test: &Expression) -> Option<(VarId, Vec<&str>)> {
    let Expression::Call { func, args } = test else {
        return None;
    };
    match (func, args.as_slice()) {
        (Function::In, [Expression::Var(var), list @ ..]) if !list.is_empty() => Some((
            *var,
            list.iter()
                .map(Expression::constant_iri)
                .collect::<Option<_>>()?,
        )),
        (
            Function::Eq | Function::SameTerm,
            [Expression::Var(var), iri] | [iri, Expression::Var(var)],
        ) => Some((*var, vec![iri.constant_iri()?])),
        (Function::Or, [first, others @ ..]) => {
            let (var, mut iris) = named_iris(first)?;
            for other in others {
                let (same, more) = named_iris(other)?;
                if same != var {
                    return None;
                }
                iris.extend(more);
            }
            Some((var, iris))
        }
        _ => None,
    }
}

/// The first of `patterns` that binds `var` in every row it gives.
///
/// A search or a graph-source scan is not one: it takes its own limits and
/// filters, so the rows it gives depend on what is known before it runs.
fn binder_of(patterns: &[Pattern], var: VarId) -> Option<usize> {
    patterns.iter().position(|pattern| {
        matches!(
            pattern,
            Pattern::Triple(_)
                | Pattern::ListView(_)
                | Pattern::PropertyPath(_)
                | Pattern::EdgeAnnotation { .. }
                | Pattern::Union(_)
                | Pattern::Graph { .. }
                | Pattern::Subquery(_)
        ) && must_bind_vars(pattern, BindTargets::MayBeUnbound).contains(&var)
    })
}
