//! Top-k fulltext search fast path.
//!
//! Serves the canonical search shape —
//!
//! ```sparql
//! SELECT ?s ?o ?score WHERE {
//!   ?s <p> ?o .                               # or ?s ?p ?o . VALUES ?p { <p1> <p2> }
//!   FILTER(LANG(?o) = "de")                   # or LANG(?o) IN ("de-at", "de"), or none
//!   BIND(fulltext(?o, "berlin tok*") AS ?score)
//!   FILTER(?score > 0)
//! } ORDER BY DESC(?score) LIMIT k
//! ```
//!
//! — each predicate's arena in each language searched, or in every one it
//! holds when no filter names them (a row scores in its
//! own language's arena, as row by row) from its postings ([`Postings::top_k`]: Block-Max
//! WAND) rather than scoring every row: the strings that can rank, best first
//! across every arena, and the rows that hold them, by an exact POST range
//! per string, until the page is full. What novelty holds
//! is reconciled as the string-prefix count reconciles it: a base row any
//! novelty op touches is replaced by the op's final state, and each string
//! novelty asserts is scored as row-by-row scoring scores it (indexed from
//! its bag of words, else from its text). Scores are those `fulltext()`
//! gives a row: the same prepared query (its terms, prefixes and IDF
//! weights), summed in the same order. Ties go to the lower subject id, but at
//! the page's end, where which of the rows tied make it is not said.
//!
//! Declines to the generic pipeline (`Ok(None)`) on anything else: no
//! positive threshold (rows scoring 0 would then be answers), a language or
//! predicate the index does not hold while novelty holds something, policy,
//! several ledgers or time travel.
//!
//! [`Postings::top_k`]: fluree_db_binary_index::arena::postings::Postings::top_k

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};
use std::sync::Arc;

use fluree_db_binary_index::arena::postings::QueryTerm;
use fluree_db_binary_index::format::column_block::ColumnId;
use fluree_db_binary_index::format::run_record::{RunSortOrder, LIST_INDEX_NONE};
use fluree_db_binary_index::format::run_record_v2::RunRecordV2;
use fluree_db_binary_index::{BinaryFilter, ColumnProjection, ColumnSet, FulltextArena};
use fluree_db_core::o_type::OType;
use fluree_db_core::subject_id::SubjectId;
use fluree_db_core::{FlakeValue, GraphId, Sid};
use rustc_hash::FxHashSet;

use crate::binding::{Batch, Binding};
use crate::context::ExecutionContext;
use crate::error::{QueryError, Result};
use crate::eval::fulltext::{analyzed, empty_arena, get_or_prepare, PreparedFulltextQuery};
use crate::fast_path_common::{
    allow_cursor_fast_path, bail_if_cancelled, build_range_cursor, cached_overlay_ops, empty_batch,
    normalize_pred_sid, FastPathOperator,
};
use crate::ir::{Expression, Function, Pattern, Query, Ref, Term};
use crate::operator::BoxedOperator;
use crate::sort::SortDirection;
use crate::var_registry::VarId;

// ============================================================================
// Detection
// ============================================================================

/// A detected top-k fulltext search.
pub struct FulltextTopKSpec {
    /// SELECT vars in projection order (a subset of subject, object, score).
    pub projected: Vec<VarId>,
    pub subject_var: VarId,
    pub object_var: VarId,
    pub score_var: VarId,
    /// The predicates searched: the triple's, or its predicate variable's
    /// `VALUES`.
    pub preds: Vec<Ref>,
    /// The languages searched, from `FILTER(LANG(?o) = tag)` or
    /// `FILTER(LANG(?o) IN (tags))`; with no such filter (`None`), every
    /// language each predicate holds.
    pub langs: Option<Vec<String>>,
    pub query: Arc<str>,
    /// `FILTER(?score > K)` (`true`) or `>= K` (`false`), K positive or,
    /// strict, zero: no row scoring 0 is an answer.
    pub threshold: (f64, bool),
    pub limit: usize,
    pub offset: usize,
}

impl FulltextTopKSpec {
    /// Whether a row scoring `score` is an answer.
    fn passes(&self, score: f64) -> bool {
        let (k, strict) = self.threshold;
        if strict {
            score > k
        } else {
            score >= k
        }
    }
}

fn const_to_f64(e: &Expression) -> Option<f64> {
    match e {
        Expression::Const(FlakeValue::Long(n)) => Some(*n as f64),
        Expression::Const(FlakeValue::Double(d)) => Some(*d),
        _ => None,
    }
}

/// The language tags a filter tests the object's against: `LANG(?o) = tag`
/// or `LANG(?o) IN (tags)`, the empty tag a string's without one (a plain
/// string, or an `@fulltext` value).
fn lang_tags(f: &Expression, object_var: VarId) -> Option<Vec<String>> {
    let Expression::Call { func, args } = f else {
        return None;
    };
    let is_lang = |e: &Expression| match e {
        Expression::Call {
            func: Function::Lang { .. },
            args,
        } => matches!(args.as_slice(), [Expression::Var(v)] if *v == object_var),
        _ => false,
    };
    let tag = |e: &Expression| match e {
        Expression::Const(FlakeValue::String(tag)) => Some(tag.to_string()),
        _ => None,
    };
    let mut tags: Vec<String> = match (func, args.as_slice()) {
        (Function::Eq, [a, b]) if is_lang(a) => vec![tag(b)?],
        (Function::Eq, [a, b]) if is_lang(b) => vec![tag(a)?],
        (Function::In, [tested, listed @ ..]) if is_lang(tested) => {
            listed.iter().map(tag).collect::<Option<_>>()?
        }
        _ => return None,
    };
    // A filter's list is a set: a tag twice tests no row twice. (A VALUES
    // row twice is two solutions, so the predicates keep theirs.)
    tags.sort();
    tags.dedup();
    (!tags.is_empty()).then_some(tags)
}

/// Detect the top-k fulltext shape. Shape only; what the index holds is
/// checked as the operator runs.
pub fn detect_fulltext_topk(query: &Query) -> Option<FulltextTopKSpec> {
    if query.grouping.is_some()
        || query.post_values.is_some()
        || !query.order_binds.is_empty()
        || query.output.is_distinct()
    {
        return None;
    }
    let score_var = match query.ordering.as_slice() {
        [ob] if ob.direction == SortDirection::Descending => ob.var,
        _ => return None,
    };
    let limit = query.limit?;

    let mut triple: Option<(VarId, Ref, VarId)> = None;
    let mut bind: Option<(VarId, &Expression)> = None;
    let mut filters: Vec<&Expression> = Vec::new();
    let mut values: Option<(VarId, &[Vec<Binding>])> = None;
    for p in &query.patterns {
        match p {
            Pattern::Triple(tp) => {
                if triple.is_some() || tp.dtc.is_some() {
                    return None;
                }
                let Ref::Var(sv) = &tp.s else { return None };
                let Term::Var(ov) = &tp.o else { return None };
                triple = Some((*sv, tp.p.clone(), *ov));
            }
            Pattern::Values { vars, rows } => {
                if values.is_some() || vars.len() != 1 {
                    return None;
                }
                values = Some((vars[0], rows.as_slice()));
            }
            Pattern::Bind { var, expr } => {
                if bind.is_some() {
                    return None;
                }
                bind = Some((*var, expr));
            }
            Pattern::Filter(f) => filters.push(f),
            _ => return None,
        }
    }
    let (subject_var, pred, object_var) = triple?;
    // The predicates: the triple's constant, or the IRIs its variable's
    // VALUES gives (that variable bound by nothing else, and not answered).
    let preds: Vec<Ref> = match (&pred, values) {
        (Ref::Var(pv), Some((vv, rows))) if *pv == vv => rows
            .iter()
            .map(|row| match row.as_slice() {
                [Binding::Sid { sid, .. }] => Some(Ref::Sid(sid.clone())),
                [Binding::Iri(iri)] => Some(Ref::Iri(Arc::clone(iri))),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()?,
        (Ref::Var(_), _) | (_, Some(_)) => return None,
        (constant, None) => vec![constant.clone()],
    };
    let pred_var = match &pred {
        Ref::Var(v) => Some(*v),
        _ => None,
    };
    if preds.is_empty() || pred_var.is_some_and(|v| v == subject_var || v == object_var) {
        return None;
    }
    let (bound, expr) = bind?;
    if bound != score_var
        || subject_var == object_var
        || score_var == subject_var
        || score_var == object_var
    {
        return None;
    }
    let Expression::Call {
        func: Function::Fulltext,
        args,
    } = expr
    else {
        return None;
    };
    let query_text: Arc<str> = match args.as_slice() {
        [Expression::Var(v), Expression::Const(FlakeValue::String(q))] if *v == object_var => {
            Arc::from(q.as_str())
        }
        _ => return None,
    };

    // Exactly a language filter and a positive threshold, in either order.
    let mut langs: Option<Vec<String>> = None;
    let mut threshold = None;
    for f in filters {
        if let Some(tags) = lang_tags(f, object_var) {
            if langs.replace(tags).is_some() {
                return None;
            }
            continue;
        }
        let Expression::Call { func, args } = f else {
            return None;
        };
        let [a, b] = args.as_slice() else { return None };
        let is_score = |e: &Expression| matches!(e, Expression::Var(v) if *v == score_var);
        let t = match func {
            Function::Gt if is_score(a) => (const_to_f64(b)?, true),
            Function::Ge if is_score(a) => (const_to_f64(b)?, false),
            Function::Lt if is_score(b) => (const_to_f64(a)?, true),
            Function::Le if is_score(b) => (const_to_f64(a)?, false),
            _ => return None,
        };
        if threshold.replace(t).is_some() {
            return None;
        }
    }
    let threshold = threshold.filter(|&(k, strict)| k > 0.0 || (k == 0.0 && strict))?;
    let projected = query.output.projected_vars()?;
    if projected.is_empty()
        || projected
            .iter()
            .any(|v| *v != subject_var && *v != object_var && *v != score_var)
    {
        return None;
    }
    Some(FulltextTopKSpec {
        projected,
        subject_var,
        object_var,
        score_var,
        preds,
        langs,
        query: query_text,
        threshold,
        limit,
        offset: query.offset.unwrap_or(0),
    })
}

// ============================================================================
// Executor
// ============================================================================

/// A row found: its subject, its string and that string's language, and
/// the string's score.
#[derive(Clone)]
struct Found {
    s_id: u64,
    string_id: u64,
    /// The object's type: a tagged string's, a plain string's or an
    /// `@fulltext` value's.
    o_type: u16,
    lang: Arc<str>,
    score: f64,
}

/// Build the top-k fulltext search operator.
pub fn fulltext_topk_operator(
    spec: FulltextTopKSpec,
    fallback: Option<BoxedOperator>,
) -> BoxedOperator {
    let schema: Arc<[VarId]> = Arc::from(spec.projected.clone().into_boxed_slice());
    Box::new(FastPathOperator::with_schema(
        Arc::clone(&schema),
        move |ctx| search(ctx, &spec, &schema),
        fallback,
        "fulltext top-k",
    ))
}

fn search(
    ctx: &ExecutionContext<'_>,
    spec: &FulltextTopKSpec,
    schema: &Arc<[VarId]>,
) -> Result<Option<Batch>> {
    let Some(store) = ctx.binary_store() else {
        return Ok(None);
    };
    if !allow_cursor_fast_path(ctx) || ctx.to_t < store.max_t() {
        return Ok(None);
    }
    let need = spec.offset.saturating_add(spec.limit);
    let g_id: GraphId = ctx.binary_g_id;
    let novelty = crate::fast_path_common::overlay_has_novelty(ctx);
    let mut found = Vec::new();
    let mut arenas = Vec::new();
    for pred in &spec.preds {
        let pred_sid = normalize_pred_sid(store.as_ref(), pred)?;
        // A predicate only novelty holds: the pipeline's.
        let Some(p_id) = store.sid_to_p_id(&pred_sid) else {
            if novelty {
                return Ok(None);
            }
            continue;
        };
        let Some(ops) = cached_overlay_ops(ctx, store, g_id, RunSortOrder::Post, &pred_sid)? else {
            return Ok(None);
        };
        let Some(buckets) = buckets(ctx, store, spec, p_id, &ops, novelty) else {
            return Ok(None);
        };
        for (lang_id, kinds) in &buckets {
            match Searched::open(ctx, store, spec, p_id, *lang_id, kinds, &ops, need)? {
                Some((arena, novel)) => {
                    found.extend(novel);
                    arenas.push(arena);
                }
                None => return Ok(None),
            }
        }
    }
    // The best string of any arena next, its rows read, until the page is
    // full of rows that score no less.
    let mut best = BinaryHeap::with_capacity(need.saturating_add(1).min(1 << 16));
    let keep = |best: &mut BinaryHeap<Reverse<Score>>, score: f64| {
        best.push(Reverse(Score(score)));
        if best.len() > need {
            best.pop();
        }
    };
    for f in &found {
        keep(&mut best, f.score);
    }
    let mut strings = 0;
    loop {
        bail_if_cancelled(&ctx.cancellation)?;
        let mut next: Option<(usize, u32, f64)> = None;
        for (i, arena) in arenas.iter_mut().enumerate() {
            if let Some((string_id, score)) = arena.peek(spec) {
                if next.is_none_or(|(_, _, s)| score > s) {
                    next = Some((i, string_id, score));
                }
            }
        }
        let Some((i, string_id, score)) = next else {
            break;
        };
        if best.len() >= need
            && best
                .peek()
                .is_none_or(|Reverse(Score(least))| *least >= score)
        {
            break;
        }
        strings += 1;
        arenas[i].at += 1;
        for row in arenas[i].rows(ctx, store, g_id, string_id, score)? {
            keep(&mut best, score);
            found.push(row);
        }
    }
    found.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then(a.s_id.cmp(&b.s_id))
            .then(a.string_id.cmp(&b.string_id))
            .then(a.lang.cmp(&b.lang))
    });
    let page: Vec<Found> = found
        .into_iter()
        .skip(spec.offset)
        .take(spec.limit)
        .collect();
    tracing::debug!(
        rows = page.len(),
        arenas = arenas.len(),
        strings,
        "fulltext top-k served"
    );
    if page.is_empty() {
        return Ok(Some(empty_batch(Arc::clone(schema))?));
    }

    let gv = ctx.one_graph_view();
    let mut cols: Vec<Vec<Binding>> = Vec::with_capacity(schema.len());
    for var in schema.iter() {
        let mut col = Vec::with_capacity(page.len());
        for f in &page {
            col.push(if *var == spec.subject_var {
                match &gv {
                    Some(gv) => Binding::sid(
                        gv.resolve_subject_sid(f.s_id)
                            .map_err(|e| QueryError::from_io("resolve_subject_sid", e))?,
                    ),
                    None => Binding::encoded_sid(f.s_id),
                }
            } else if *var == spec.object_var {
                let text = FlakeValue::String(string_text(ctx, store, f.string_id)?);
                if f.o_type == OType::XSD_STRING.as_u16() {
                    Binding::lit(text, Sid::xsd_string())
                } else if f.o_type == OType::FULLTEXT.as_u16() {
                    Binding::lit(
                        text,
                        Sid::new(fluree_vocab::namespaces::FLUREE_DB, "fullText"),
                    )
                } else {
                    Binding::lit_lang(text, Arc::clone(&f.lang))
                }
            } else if *var == spec.score_var {
                Binding::lit(FlakeValue::Double(f.score), Sid::xsd_double())
            } else {
                return Err(QueryError::Internal(
                    "fulltext top-k: a variable it does not bind".into(),
                ));
            });
        }
        cols.push(col);
    }
    Ok(Some(Batch::new(Arc::clone(schema), cols)?))
}

/// The text of string `string_id`, from novelty's dictionary or the index's.
fn string_text(
    ctx: &ExecutionContext<'_>,
    store: &Arc<fluree_db_binary_index::BinaryIndexStore>,
    string_id: u64,
) -> Result<String> {
    let id = u32::try_from(string_id)
        .map_err(|_| QueryError::Internal("fulltext top-k: string id".into()))?;
    match ctx
        .dict_novelty()
        .and_then(|dn| dn.strings.resolve_string(id))
    {
        Some(t) => Ok(t.to_string()),
        None => store
            .resolve_string_value(id)
            .map_err(|e| QueryError::from_io("resolve_string_value", e)),
    }
}

/// An arena searched: its language, and the objects it scores (each type's
/// and that type's language tag, empty for a string without one).
type Bucket = (u16, Vec<(u16, Arc<str>)>);

/// The arenas `p_id` is searched in: each language the filter names (a
/// string without a tag scoring in the English arena, as row by row), or
/// every one `p_id` has an arena in and, of a configured property, every
/// one novelty holds it in (scored from novelty alone, [`empty_arena`]).
/// `ops` are novelty's, every one translated, so novelty holds none in a
/// language the index has no id for. None when the pipeline must answer: a
/// string novelty holds that no arena searched scores.
fn buckets(
    ctx: &ExecutionContext<'_>,
    store: &Arc<fluree_db_binary_index::BinaryIndexStore>,
    spec: &FulltextTopKSpec,
    p_id: u32,
    ops: &[fluree_db_binary_index::read::types::OverlayOp],
    novelty: bool,
) -> Option<Vec<Bucket>> {
    let english = ctx.fulltext_english_lang_id();
    let untagged = || {
        vec![
            (OType::XSD_STRING.as_u16(), Arc::from("")),
            (OType::FULLTEXT.as_u16(), Arc::from("")),
        ]
    };
    let Some(tags) = &spec.langs else {
        let buckets: Vec<Bucket> = ctx
            .fulltext_lang_ids(ctx.binary_g_id, p_id)
            .into_iter()
            .filter_map(|lang_id| {
                let tag: Arc<str> = Arc::from(store.resolve_language_tag(lang_id)?);
                let mut kinds = vec![(OType::lang_string(lang_id).as_u16(), tag)];
                if Some(lang_id) == english {
                    kinds.extend(untagged());
                }
                Some((lang_id, kinds))
            })
            .collect();
        let mut buckets = buckets;
        if ctx.fulltext_configured(p_id) {
            for op in ops {
                let t = OType::from_u16(op.o_type);
                let lang_id = match t.lang_id() {
                    Some(lang_id) if t.is_lang_string() => lang_id,
                    _ if t == OType::XSD_STRING || t == OType::FULLTEXT => english?,
                    _ => continue,
                };
                if buckets.iter().any(|(l, _)| *l == lang_id) {
                    continue;
                }
                let tag: Arc<str> = Arc::from(store.resolve_language_tag(lang_id)?);
                let mut kinds = vec![(OType::lang_string(lang_id).as_u16(), tag)];
                if Some(lang_id) == english {
                    kinds.extend(untagged());
                }
                buckets.push((lang_id, kinds));
            }
        }
        let scored = |o_type: u16| {
            buckets
                .iter()
                .any(|(_, k)| k.iter().any(|(t, _)| *t == o_type))
        };
        let text = |o_type: u16| {
            let t = OType::from_u16(o_type);
            t.is_lang_string() || t == OType::XSD_STRING || t == OType::FULLTEXT
        };
        return (!ops.iter().any(|op| text(op.o_type) && !scored(op.o_type))).then_some(buckets);
    };
    let mut buckets = Vec::with_capacity(tags.len());
    for tag in tags {
        let lang_id = match tag.as_str() {
            "" => english,
            tag => store.resolve_lang_id(tag),
        };
        // A language the index has no id for: novelty holds none of it
        // either (`ops` translated every one), but a string without a tag
        // where the index holds no English one.
        let Some(lang_id) = lang_id else {
            let untagged = |op: &&fluree_db_binary_index::read::types::OverlayOp| {
                op.o_type == OType::XSD_STRING.as_u16() || op.o_type == OType::FULLTEXT.as_u16()
            };
            if tag.is_empty() && novelty && ops.iter().any(|op| untagged(&op)) {
                return None;
            }
            continue;
        };
        let kinds = match tag.as_str() {
            "" => untagged(),
            tag => vec![(OType::lang_string(lang_id).as_u16(), Arc::from(tag))],
        };
        buckets.push((lang_id, kinds));
    }
    Some(buckets)
}

/// A score, ordered.
#[derive(PartialEq)]
struct Score(f64);

impl Eq for Score {}

impl PartialOrd for Score {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Score {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// An arena searched: its best strings, read as far as the page needs.
struct Searched<'a> {
    arena: &'a FulltextArena,
    prepared: Arc<PreparedFulltextQuery>,
    terms: Vec<QueryTerm>,
    p_id: u32,
    kinds: Vec<(u16, Arc<str>)>,
    /// Each fact novelty touched, which its final state replaces.
    touched: FxHashSet<(u64, u64, u64)>,
    /// The best strings of the postings, best first: the `asked` best, all
    /// of them when fewer.
    top: Vec<(u32, f64)>,
    asked: usize,
    /// The next of `top`.
    at: usize,
}

impl<'a> Searched<'a> {
    /// Arena `lang_id` of `p_id`, and the rows novelty holds of it that pass
    /// the query's threshold; none when the pipeline must answer.
    #[allow(clippy::too_many_arguments)]
    fn open(
        ctx: &'a ExecutionContext<'_>,
        store: &Arc<fluree_db_binary_index::BinaryIndexStore>,
        spec: &FulltextTopKSpec,
        p_id: u32,
        lang_id: u16,
        kinds: &[(u16, Arc<str>)],
        ops: &[fluree_db_binary_index::read::types::OverlayOp],
        need: usize,
    ) -> Result<Option<(Self, Vec<Found>)>> {
        let g_id: GraphId = ctx.binary_g_id;
        let lang_of = |o_type: u16| {
            kinds
                .iter()
                .find(|(t, _)| *t == o_type)
                .map(|(_, tag)| Arc::clone(tag))
        };
        let ops: Vec<_> = ops
            .iter()
            .filter(|op| lang_of(op.o_type).is_some())
            .copied()
            .collect();
        // No arena: nothing of it is indexed in this language. A configured
        // property's values novelty holds score from novelty alone, as row by
        // row; another's are the pipeline's.
        let arena = match ctx.fulltext_arena(g_id, p_id, lang_id) {
            Some(arena) => arena.as_ref(),
            None if ctx.fulltext_configured(p_id) => empty_arena(),
            None if ops.is_empty() => empty_arena(),
            None => return Ok(None),
        };
        let prepared = get_or_prepare(ctx, arena, g_id, p_id, lang_id, &spec.query);
        let terms: Vec<QueryTerm> = prepared
            .terms
            .iter()
            .filter_map(|t| {
                Some(QueryTerm {
                    term_id: t.arena_term_id?,
                    idf: t.idf,
                })
            })
            .collect();
        // What novelty holds: each fact it touched, and each string it asserted,
        // scored as a row of it would be.
        let touched: FxHashSet<(u64, u64, u64)> =
            ops.iter().map(|op| (op.s_id, op.o_key, op.o_i)).collect();
        let mut scores: HashMap<u64, f64> = HashMap::new();
        for op in ops.iter().filter(|op| op.op) {
            if scores.contains_key(&op.o_key) {
                continue;
            }
            let Ok(id) = u32::try_from(op.o_key) else {
                return Ok(None);
            };
            let score = match arena.doc_bow(id) {
                Some(bow) => prepared.score_indexed(bow),
                None => {
                    let Ok(text) = string_text(ctx, store, op.o_key) else {
                        return Ok(None);
                    };
                    let doc = analyzed(prepared.language, &text);
                    prepared.score_novelty_doc(&doc.term_freqs, doc.doc_len)
                }
            };
            scores.insert(op.o_key, score);
        }
        let novel: Vec<Found> = ops
            .iter()
            .filter(|op| op.op)
            .map(|op| Found {
                s_id: op.s_id,
                string_id: op.o_key,
                o_type: op.o_type,
                lang: lang_of(op.o_type).unwrap_or_default(),
                score: scores[&op.o_key],
            })
            .filter(|f| spec.passes(f.score))
            .collect();

        let searched = Self {
            arena,
            prepared,
            terms,
            p_id,
            kinds: kinds.to_vec(),
            touched,
            top: Vec::new(),
            asked: 0,
            at: 0,
        };
        Ok(Some((searched.widened(need.max(16)), novel)))
    }

    /// With the `asked` best strings of the postings read.
    fn widened(mut self, asked: usize) -> Self {
        self.widen(asked);
        self
    }

    fn widen(&mut self, asked: usize) {
        self.asked = asked;
        self.top = self
            .arena
            .postings()
            .top_k(&self.terms, self.prepared.avgdl, asked);
    }

    /// The next string and its score, if it passes the query's threshold.
    fn peek(&mut self, spec: &FulltextTopKSpec) -> Option<(u32, f64)> {
        while self.at >= self.top.len() {
            if self.top.len() < self.asked {
                return None;
            }
            self.widen(self.asked.saturating_mul(4));
        }
        Some(self.top[self.at]).filter(|(_, score)| spec.passes(*score))
    }

    /// The indexed rows that hold string `string_id`, but those novelty
    /// touched.
    fn rows(
        &self,
        ctx: &ExecutionContext<'_>,
        store: &Arc<fluree_db_binary_index::BinaryIndexStore>,
        g_id: GraphId,
        string_id: u32,
        score: f64,
    ) -> Result<Vec<Found>> {
        let string_id = u64::from(string_id);
        let mut found = Vec::new();
        for (o_type, lang) in &self.kinds {
            for (s_id, o_i) in rows_of(ctx, store, g_id, self.p_id, *o_type, string_id)? {
                if !self.touched.contains(&(s_id, string_id, o_i)) {
                    found.push(Found {
                        s_id,
                        string_id,
                        o_type: *o_type,
                        lang: Arc::clone(lang),
                        score,
                    });
                }
            }
        }
        Ok(found)
    }
}

/// The indexed rows of `p_id` whose object is string `string_id` in
/// `o_type`: each one's subject and list place, by an exact POST range.
fn rows_of(
    ctx: &ExecutionContext<'_>,
    store: &Arc<fluree_db_binary_index::BinaryIndexStore>,
    g_id: GraphId,
    p_id: u32,
    o_type: u16,
    string_id: u64,
) -> Result<Vec<(u64, u64)>> {
    let min = RunRecordV2 {
        s_id: SubjectId(0),
        o_key: string_id,
        p_id,
        t: 0,
        o_i: 0,
        o_type,
        g_id,
    };
    let max = RunRecordV2 {
        s_id: SubjectId(u64::MAX),
        t: u32::MAX,
        o_i: LIST_INDEX_NONE,
        ..min
    };
    let mut output = ColumnSet::single(ColumnId::SId);
    output.insert(ColumnId::OKey);
    output.insert(ColumnId::OType);
    output.insert(ColumnId::OI);
    let projection = ColumnProjection {
        output,
        internal: ColumnSet::EMPTY,
    };
    let filter = BinaryFilter {
        p_id: Some(p_id),
        o_type: Some(o_type),
        ..Default::default()
    };
    let Some(cursor) = build_range_cursor(
        store,
        g_id,
        RunSortOrder::Post,
        &min,
        &max,
        filter,
        projection,
    ) else {
        return Ok(vec![]);
    };
    let mut cursor = cursor.with_tracker(ctx.tracker.clone());
    cursor.set_to_t(ctx.to_t);
    let mut rows = Vec::new();
    while let Some(batch) = cursor
        .next_batch()
        .map_err(|e| QueryError::from_io("binary cursor", e))?
    {
        for row in 0..batch.row_count {
            if batch.o_key.get_or(row, 0) == string_id && batch.o_type.get_or(row, 0) == o_type {
                rows.push((batch.s_id.get(row), batch.o_i.get_or(row, LIST_INDEX_NONE)));
            }
        }
    }
    Ok(rows)
}
