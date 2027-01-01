//! Respelling a query's names for another ledger.
//!
//! A query is lowered against one ledger, so every name in it is a `Sid` of
//! that ledger's namespace table. A block that reads another ledger alone is
//! respelled once, in that ledger's `Sid`s, and then runs there as a query of
//! that ledger does: through its index, its batched joins and its fast paths,
//! none of which need to know where the query came from.

use super::expression::Expression;
use super::pattern::Pattern;
use super::term_components::Component;
use super::triple::{Ref, Term, TriplePattern};
use super::walk::{for_each_pattern_in, for_each_pattern_in_mut};
use crate::binding::Binding;
use crate::context::namespace_code_is_shared;
use crate::parse::encode::IriEncoder;
use fluree_db_core::{DatatypeConstraint, FlakeValue, LedgerSnapshot, Sid};
use std::sync::Arc;

/// Whether `patterns` read one graph and carry nothing tied to the ledger the
/// query was lowered against but names, so [`Respelling`] moves them whole.
///
/// Not so: a block that reads other graphs or endpoints itself, a search
/// index named by the query, a graph source's scan, and a list view, whose
/// lists are numbered for the query's ledger.
pub(crate) fn can_respell(patterns: &[Pattern]) -> bool {
    let mut can = true;
    for_each_pattern_in(patterns, &mut |pattern| {
        can &= match pattern {
            Pattern::Graph { .. }
            | Pattern::Service(_)
            | Pattern::ListView(_)
            | Pattern::IndexSearch(_)
            | Pattern::VectorSearch(_)
            | Pattern::R2rml(_) => false,
            Pattern::PropertyPath(path) => path.list_view.is_none() && !path.list_walk,
            Pattern::Triple(_)
            | Pattern::Filter(_)
            | Pattern::Optional(_)
            | Pattern::Union(_)
            | Pattern::Bind { .. }
            | Pattern::Unwind { .. }
            | Pattern::Values { .. }
            | Pattern::Minus(_)
            | Pattern::Exists(_)
            | Pattern::NotExists(_)
            | Pattern::TermComponents(_)
            | Pattern::ShortestPath(_)
            | Pattern::Subquery(_)
            | Pattern::MapSearch(_)
            | Pattern::DefaultGraphSource { .. }
            | Pattern::EdgeAnnotation { .. } => true,
        };
    });
    can
}

/// Names of one ledger, spelled as another spells them.
#[derive(Clone, Copy)]
pub(crate) struct Respelling<'a> {
    from: &'a LedgerSnapshot,
    to: &'a LedgerSnapshot,
}

impl<'a> Respelling<'a> {
    pub(crate) fn new(from: &'a LedgerSnapshot, to: &'a LedgerSnapshot) -> Self {
        Self { from, to }
    }

    /// Whether both sides spell every name alike: one ledger's own table.
    fn is_same(&self) -> bool {
        self.from.ledger_id == self.to.ledger_id
    }

    /// `patterns`, which [`can_respell`] holds for, in the target's names.
    pub(crate) fn patterns(&self, patterns: &[Pattern]) -> Vec<Pattern> {
        let mut patterns = patterns.to_vec();
        if !self.is_same() {
            self.patterns_in(&mut patterns);
        }
        patterns
    }

    /// `bindings` of the source's scope, as the target's scans bind the same
    /// terms. A name bound under another ledger's own spelling is read by its
    /// IRI.
    pub(crate) fn bindings(&self, bindings: &mut [Binding]) {
        for binding in bindings {
            self.binding(binding);
        }
    }

    fn patterns_in(&self, patterns: &mut [Pattern]) {
        for_each_pattern_in_mut(patterns, &mut |pattern| self.pattern(pattern));
    }

    /// The names `pattern` holds itself; the walk visits the patterns in it.
    fn pattern(&self, pattern: &mut Pattern) {
        match pattern {
            Pattern::Triple(triple) => self.triple(triple),
            Pattern::Filter(expr)
            | Pattern::Bind { expr, .. }
            | Pattern::Unwind { list: expr, .. } => self.expression(expr),
            Pattern::Values { rows, .. } => {
                for row in rows {
                    self.bindings(row);
                }
            }
            Pattern::PropertyPath(path) => {
                self.reference(&mut path.subject);
                self.reference(&mut path.object);
                let steps = path.sequence_steps.iter_mut();
                for sid in path
                    .predicates
                    .iter_mut()
                    .chain(steps.flat_map(|step| &mut step.predicates))
                {
                    self.sid(sid);
                }
            }
            Pattern::ShortestPath(path) => {
                self.reference(&mut path.start);
                self.reference(&mut path.end);
                path.predicate.iter_mut().for_each(|sid| self.sid(sid));
                if let Some(filter) = &mut path.node_filter {
                    self.unvisited(&mut filter.predicate);
                }
            }
            Pattern::TermComponents(term) => {
                self.component(&mut term.subject);
                self.component(&mut term.predicate);
                self.component(&mut term.object);
            }
            Pattern::MapSearch(search) => {
                self.sid(&mut search.predicate);
                self.unvisited(&mut search.place);
            }
            Pattern::Subquery(sub) => {
                sub.for_each_modifier_mut(&mut |expr| self.expression(expr));
            }
            Pattern::EdgeAnnotation {
                edge, annotation, ..
            } => {
                self.triple(edge);
                self.reference(annotation);
            }
            Pattern::Optional(_)
            | Pattern::Union(_)
            | Pattern::Minus(_)
            | Pattern::Exists(_)
            | Pattern::NotExists(_)
            | Pattern::DefaultGraphSource { .. } => {}
            Pattern::Graph { .. }
            | Pattern::Service(_)
            | Pattern::ListView(_)
            | Pattern::IndexSearch(_)
            | Pattern::VectorSearch(_)
            | Pattern::R2rml(_) => {
                debug_assert!(false, "`can_respell` keeps this pattern where it is");
            }
        }
    }

    fn triple(&self, triple: &mut TriplePattern) {
        self.reference(&mut triple.s);
        self.reference(&mut triple.p);
        match &mut triple.o {
            Term::Sid(sid) => self.sid(sid),
            Term::Iri(iri) => triple.o = self.to.encode_term(iri),
            Term::Value(value) => self.value(value),
            Term::Var(_) => {}
        }
        triple.dtc.iter_mut().for_each(|dtc| self.datatype(dtc));
    }

    fn component(&self, component: &mut Component) {
        match component {
            Component::Node(sid) => self.sid(sid),
            Component::Literal(value, dtc) => {
                self.value(value);
                self.datatype(dtc);
            }
            Component::Any | Component::Var(_) => {}
        }
    }

    fn reference(&self, reference: &mut Ref) {
        match reference {
            Ref::Sid(sid) => self.sid(sid),
            // A name the source's table has no prefix for: the target's may.
            Ref::Iri(iri) => *reference = self.to.encode_ref(iri),
            Ref::Var(_) => {}
        }
    }

    /// An expression whose embedded patterns the walk visits.
    fn expression(&self, expr: &mut Expression) {
        expr.for_each_constant_mut(&mut |constant| match constant {
            Expression::Const(value) => self.value(value),
            Expression::Resolved(binding) => self.binding(binding),
            _ => {}
        });
    }

    /// An expression in a pattern the walk takes for a leaf.
    fn unvisited(&self, expr: &mut Expression) {
        self.expression(expr);
        expr.for_each_embedded_patterns_mut(&mut |inner| self.patterns_in(inner));
    }

    fn binding(&self, binding: &mut Binding) {
        match binding {
            Binding::Sid { sid, .. } => self.sid(sid),
            Binding::IriMatch { iri, .. } | Binding::Iri(iri) => {
                *binding = Binding::sid(self.encode(iri));
            }
            Binding::Lit { val, dtc, p_id, .. } => {
                self.value(val);
                self.datatype(dtc);
                // A predicate's id is its store's own.
                *p_id = None;
            }
            Binding::Path { nodes, edges } => {
                nodes.iter_mut().for_each(|sid| self.sid(sid));
                for (start, predicate, end) in edges {
                    for sid in [start, predicate, end] {
                        self.sid(sid);
                    }
                }
            }
            Binding::Rel(rel) => {
                for sid in [&mut rel.start, &mut rel.predicate, &mut rel.end] {
                    self.sid(sid);
                }
                rel.reifier.iter_mut().for_each(|sid| self.sid(sid));
            }
            Binding::List(items) | Binding::Grouped(items) => self.bindings(items),
            Binding::Map(entries) => {
                entries
                    .iter_mut()
                    .for_each(|(_, binding)| self.binding(binding));
            }
            Binding::Unbound
            | Binding::Poisoned
            | Binding::EncodedLit { .. }
            | Binding::EncodedSid { .. }
            | Binding::EncodedPid { .. } => {}
        }
    }

    fn value(&self, value: &mut FlakeValue) {
        match value {
            FlakeValue::Ref(sid) => self.sid(sid),
            FlakeValue::TripleTerm(term) => {
                let term = Arc::make_mut(term);
                self.sid(&mut term.s);
                self.sid(&mut term.p);
                self.value(&mut term.o);
                self.sid(&mut term.dt);
            }
            _ => {}
        }
    }

    fn datatype(&self, dtc: &mut DatatypeConstraint) {
        if let DatatypeConstraint::Explicit(sid) = dtc {
            self.sid(sid);
        }
    }

    /// A name the source's table cannot read stays as it is.
    fn sid(&self, sid: &mut Sid) {
        if self.is_same() || namespace_code_is_shared(sid.namespace_code) {
            return;
        }
        if let Some(iri) = self.from.decode_sid(sid) {
            *sid = self.encode(&iri);
        }
    }

    fn encode(&self, iri: &str) -> Sid {
        self.to
            .encode_iri(iri)
            .unwrap_or_else(|| Sid::new(fluree_vocab::namespaces::EMPTY, iri))
    }
}
