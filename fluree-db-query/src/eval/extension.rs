//! Functions of the application's own, named by an IRI (SPARQL 1.2 Query,
//! "Extensible Value Testing").
//!
//! A query calls one as `<iri>(…)`; the application says once, at its start,
//! what each computes ([`register`]). One nobody registered is an error, as
//! before.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, PoisonError, RwLock};

use super::value::ComparableValue;
use crate::binding::RowAccess;
use crate::context::ExecutionContext;
use crate::error::{QueryError, Result};
use crate::ir::Expression;

/// What a function computes of its arguments' texts; `None` leaves the call
/// unbound. It must answer the same for the same arguments, and read nothing
/// else.
pub type TextFunction = fn(&[&str]) -> Option<String>;

static REGISTERED: LazyLock<RwLock<HashMap<Box<str>, TextFunction>>> =
    LazyLock::new(Default::default);

/// Have `iri`, called in any query of this process, compute `function`.
pub fn register(iri: &str, function: TextFunction) {
    let mut all = REGISTERED.write().unwrap_or_else(PoisonError::into_inner);
    all.insert(iri.into(), function);
}

pub(super) fn eval_extension<R: RowAccess>(
    iri: &str,
    args: &[Expression],
    row: &R,
    ctx: Option<&ExecutionContext<'_>>,
) -> Result<Option<ComparableValue>> {
    let registered = REGISTERED
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .get(iri)
        .copied();
    let Some(function) = registered else {
        return Err(QueryError::InvalidFilter(format!(
            "Unknown function: {iri}"
        )));
    };
    let mut values = Vec::with_capacity(args.len());
    for arg in args {
        match arg.eval_to_comparable(row, ctx)? {
            Some(value) => values.push(value),
            None => return Ok(None),
        }
    }
    let texts: Option<Vec<&str>> = values.iter().map(ComparableValue::string_arg).collect();
    let Some(texts) = texts else {
        return Ok(None);
    };
    Ok(function(&texts).map(|text| ComparableValue::String(Arc::from(text))))
}
