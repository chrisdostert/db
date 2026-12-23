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
//! its bag of words, else from its text), a predicate or a language only
//! novelty holds too, from novelty alone. Scores are those `fulltext()`
//! gives a row: the same prepared query (its terms, prefixes and IDF
//! weights), summed in the same order. Ties go to the lower subject id, but at
//! the page's end, where which of the rows tied make it is not said.
//!
//! Declines to the generic pipeline (`Ok(None)`) on anything else: no
//! positive threshold (rows scoring 0 would then be answers), policy, several
//! ledgers or time travel, and a string of a datatype only novelty holds.
//!
//! [`Postings::top_k`]: fluree_db_binary_index::arena::postings::Postings::top_k

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::sync::Arc;

use fluree_db_binary_index::arena::postings::QueryTerm;
use fluree_db_binary_index::format::column_block::ColumnId;
use fluree_db_binary_index::format::run_record::{RunSortOrder, LIST_INDEX_NONE};
use fluree_db_binary_index::format::run_record_v2::RunRecordV2;
use fluree_db_binary_index::read::types::{resolve_overlay_ops, sort_overlay_ops, OverlayOp};
use fluree_db_binary_index::{
    BinaryFilter, BinaryIndexStore, ColumnProjection, ColumnSet, FulltextArena,
};
use fluree_db_core::o_type::OType;
use fluree_db_core::subject_id::SubjectId;
use fluree_db_core::{Flake, FlakeValue, GraphId, Sid};
use rustc_hash::FxHashSet;

use crate::binary_scan::{resolve_string_v3, resolve_subject_v3};
use crate::binding::{Batch, Binding};
use crate::context::ExecutionContext;
use crate::error::{QueryError, Result};
use crate::eval::fulltext::{
    analyzed, empty_arena, get_or_prepare, get_or_prepare_novel, score_tf_saturation,
    PreparedFulltextQuery,
};
use crate::fast_path_common::{
    allow_cursor_fast_path, bail_if_cancelled, build_range_cursor, cached_overlay_ops, empty_batch,
    normalize_pred_sid, translate_predicate_overlay, FastPathOperator, SharedOverlayOps,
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
    let mut languages = Languages {
        store,
        novel: Vec::new(),
    };
    let mut found = Vec::new();
    let mut arenas = Vec::new();
    for pred in &spec.preds {
        let pred_sid = normalize_pred_sid(store.as_ref(), pred)?;
        let Some(ops) = novelty_of(ctx, &mut languages, g_id, &pred_sid)? else {
            return Ok(None);
        };
        // None for a predicate only novelty holds.
        let p_id = store.sid_to_p_id(&pred_sid);
        for bucket in buckets(ctx, &mut languages, spec, p_id, &ops) {
            let prepared = bucket.prepare(ctx, &languages, spec, p_id);
            bucket.score_novelty(ctx, store, spec, &ops, prepared.as_ref(), &mut found)?;
            if let (Some(p_id), Some((Some(arena), prepared))) = (p_id, prepared) {
                arenas.push(Searched::open(arena, prepared, p_id, bucket, &ops, need));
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
    store: &Arc<BinaryIndexStore>,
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

/// The languages of the strings searched, by id: the index's, and past them
/// those only novelty holds, each given an id for this search alone.
struct Languages<'a> {
    store: &'a Arc<BinaryIndexStore>,
    novel: Vec<Arc<str>>,
}

impl Languages<'_> {
    fn id(&self, tag: &str) -> Option<u16> {
        self.store.resolve_lang_id(tag).or_else(|| {
            let at = self.novel.iter().position(|t| **t == *tag)?;
            self.novel_id(at)
        })
    }

    fn novel_id(&self, at: usize) -> Option<u16> {
        u16::try_from(at + 1 + usize::from(self.store.language_tag_count()))
            .ok()
            .filter(|id| *id <= OType::MAX_PAYLOAD)
    }

    /// [`Self::id`], given one now if it has none; none when no id is left.
    fn id_or_new(&mut self, tag: &str) -> Option<u16> {
        self.id(tag).or_else(|| {
            let id = self.novel_id(self.novel.len())?;
            self.novel.push(Arc::from(tag));
            Some(id)
        })
    }

    fn novel_tag(&self, lang_id: u16) -> Option<&Arc<str>> {
        let at = usize::from(lang_id).checked_sub(1 + usize::from(self.store.language_tag_count()));
        self.novel.get(at?)
    }

    fn tag(&self, lang_id: u16) -> Option<Arc<str>> {
        match self.novel_tag(lang_id) {
            Some(tag) => Some(Arc::clone(tag)),
            None => self.store.resolve_language_tag(lang_id).map(Arc::from),
        }
    }
}

/// What novelty holds of a predicate, sorted by type, then string: its ops,
/// those of a string in a language only novelty holds under the id
/// `languages` gives it. None when the pipeline must answer.
fn novelty_of(
    ctx: &ExecutionContext<'_>,
    languages: &mut Languages<'_>,
    g_id: GraphId,
    pred_sid: &Sid,
) -> Result<Option<SharedOverlayOps>> {
    const ORDER: RunSortOrder = RunSortOrder::Post;
    let store = languages.store;
    if let Some(ops) = cached_overlay_ops(ctx, store, g_id, ORDER, pred_sid)? {
        return Ok(Some(ops));
    }
    let Some(novelty) = translate_predicate_overlay(ctx, store, g_id, ORDER, pred_sid)? else {
        return Ok(None);
    };
    let mut ops = novelty.ops.to_vec();
    for flake in novelty.untranslated.iter() {
        // Only a string is searched.
        let FlakeValue::String(text) = &flake.o else {
            continue;
        };
        let lang_id = lang_of(flake).and_then(|tag| languages.id_or_new(tag));
        let Some(lang_id) = lang_id else {
            return Ok(None);
        };
        let dicts = ctx.dict_novelty();
        ops.push(OverlayOp {
            s_id: resolve_subject_v3(&flake.s, store, dicts)
                .map_err(|e| QueryError::from_io("resolve_subject_v3", e))?,
            p_id: 0,
            o_type: OType::lang_string(lang_id).as_u16(),
            o_key: resolve_string_v3(text, store, dicts)
                .map_err(|e| QueryError::from_io("resolve_string_v3", e))?
                .into(),
            o_i: flake
                .m
                .as_ref()
                .map_or(LIST_INDEX_NONE, fluree_db_core::FlakeMeta::packed_place),
            t: flake.t,
            op: flake.op,
            g_id,
        });
    }
    // One predicate's ops: its id orders nothing, and each has to be the same.
    let p_id = ops.first().map_or(0, |op| op.p_id);
    ops.iter_mut().for_each(|op| op.p_id = p_id);
    sort_overlay_ops(&mut ops, ORDER);
    resolve_overlay_ops(&mut ops);
    Ok(Some(ops.into()))
}

fn lang_of(flake: &Flake) -> Option<&str> {
    flake.m.as_ref().and_then(|m| m.lang.as_deref())
}

/// The ops of `ops`, sorted by type, on an object of `o_type`.
fn ops_on(ops: &[OverlayOp], o_type: u16) -> &[OverlayOp] {
    let from = ops.partition_point(|op| op.o_type < o_type);
    let to = ops.partition_point(|op| op.o_type <= o_type);
    &ops[from..to]
}

/// One language of a predicate searched: the objects it scores, each type's
/// and that type's language tag (empty for a string without one).
struct Bucket {
    lang_id: u16,
    kinds: Vec<(u16, Arc<str>)>,
}

/// The languages a predicate is searched in: each the filter names (a string
/// without a tag scoring as English, as row by row), or every one the index
/// has an arena of it in and every one novelty holds it in.
fn buckets(
    ctx: &ExecutionContext<'_>,
    languages: &mut Languages<'_>,
    spec: &FulltextTopKSpec,
    p_id: Option<u32>,
    ops: &[OverlayOp],
) -> Vec<Bucket> {
    let untagged = [OType::XSD_STRING.as_u16(), OType::FULLTEXT.as_u16()];
    let untagged_kinds = || untagged.map(|o_type| (o_type, Arc::from("")));
    let english = ctx.fulltext_english_lang_id().or_else(|| {
        let novel = untagged.iter().any(|t| !ops_on(ops, *t).is_empty());
        novel.then(|| languages.id_or_new("en")).flatten()
    });
    let Some(tags) = &spec.langs else {
        let mut ids = p_id.map_or_else(Vec::new, |p| ctx.fulltext_lang_ids(ctx.binary_g_id, p));
        ids.extend(ops.chunk_by(|a, b| a.o_type == b.o_type).filter_map(|run| {
            let o_type = OType::from_u16(run[0].o_type);
            if untagged.contains(&run[0].o_type) {
                english
            } else {
                o_type.lang_id().filter(|_| o_type.is_lang_string())
            }
        }));
        ids.sort_unstable();
        ids.dedup();
        return ids
            .into_iter()
            .filter_map(|lang_id| {
                let tag = languages.tag(lang_id)?;
                let mut kinds = vec![(OType::lang_string(lang_id).as_u16(), tag)];
                if Some(lang_id) == english {
                    kinds.extend(untagged_kinds());
                }
                Some(Bucket { lang_id, kinds })
            })
            .collect();
    };
    // A tag with no id is one neither the index nor novelty holds here. The
    // index finds a tag in any case, so two may be one language.
    let mut buckets: Vec<Bucket> = Vec::with_capacity(tags.len());
    for tag in tags {
        let bucket = match tag.as_str() {
            "" => english.map(|lang_id| Bucket {
                lang_id,
                kinds: untagged_kinds().to_vec(),
            }),
            tag => languages.id(tag).and_then(|lang_id| {
                let kind = (
                    OType::lang_string(lang_id).as_u16(),
                    languages.tag(lang_id)?,
                );
                Some(Bucket {
                    lang_id,
                    kinds: vec![kind],
                })
            }),
        };
        buckets.extend(bucket.filter(|b| buckets.iter().all(|had| had.kinds != b.kinds)));
    }
    buckets
}

/// What scores a bucket's strings: its arena, where the index has one, and
/// the query prepared for it.
type Scorer<'a> = (Option<&'a FulltextArena>, Arc<PreparedFulltextQuery>);

impl Bucket {
    /// As row by row: from the arena, or for a configured property none has
    /// a value of in this language, from novelty alone. None for any other
    /// property: only its `@fulltext` values score, each by itself.
    fn prepare<'a>(
        &self,
        ctx: &'a ExecutionContext<'_>,
        languages: &Languages<'_>,
        spec: &FulltextTopKSpec,
        p_id: Option<u32>,
    ) -> Option<Scorer<'a>> {
        let (g_id, p_id, query) = (ctx.binary_g_id, p_id?, &spec.query);
        if let Some(arena) = ctx.fulltext_arena(g_id, p_id, self.lang_id) {
            let prepared = get_or_prepare(ctx, arena, g_id, p_id, self.lang_id, query);
            return Some((Some(arena), prepared));
        }
        if !ctx.fulltext_configured(p_id) {
            return None;
        }
        let prepared = match languages.novel_tag(self.lang_id) {
            Some(tag) => get_or_prepare_novel(ctx, g_id, p_id, tag, query),
            None => get_or_prepare(ctx, empty_arena(), g_id, p_id, self.lang_id, query),
        };
        Some((None, prepared))
    }

    /// The rows `ops` assert of this bucket that pass the query's threshold,
    /// each scored as a row of it would be.
    fn score_novelty(
        &self,
        ctx: &ExecutionContext<'_>,
        store: &Arc<BinaryIndexStore>,
        spec: &FulltextTopKSpec,
        ops: &[OverlayOp],
        scorer: Option<&Scorer<'_>>,
        found: &mut Vec<Found>,
    ) -> Result<()> {
        for (o_type, lang) in &self.kinds {
            if scorer.is_none() && *o_type != OType::FULLTEXT.as_u16() {
                continue;
            }
            // Sorted by string: each is scored once.
            let of_type = ops_on(ops, *o_type);
            for rows in of_type.chunk_by(|a, b| a.o_key == b.o_key) {
                if !rows.iter().any(|op| op.op) {
                    continue;
                }
                let string_id = rows[0].o_key;
                let indexed = scorer.and_then(|(arena, prepared)| {
                    let bow = arena.as_ref()?.doc_bow(u32::try_from(string_id).ok()?)?;
                    Some(prepared.score_indexed(bow))
                });
                let score = match (indexed, scorer) {
                    (Some(score), _) => score,
                    (None, Some((_, prepared))) => {
                        let text = string_text(ctx, store, string_id)?;
                        let doc = analyzed(prepared.language, &text);
                        prepared.score_novelty_doc(&doc.term_freqs, doc.doc_len)
                    }
                    (None, None) => {
                        score_tf_saturation(&string_text(ctx, store, string_id)?, &spec.query)
                    }
                };
                if spec.passes(score) {
                    found.extend(rows.iter().filter(|op| op.op).map(|op| Found {
                        s_id: op.s_id,
                        string_id,
                        o_type: *o_type,
                        lang: Arc::clone(lang),
                        score,
                    }));
                }
            }
        }
        Ok(())
    }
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
    /// Each fact novelty touched (its object's type and string, its subject
    /// and list place), which its final state replaces.
    touched: FxHashSet<(u16, u64, u64, u64)>,
    /// The best strings of the postings, best first: the `asked` best, all
    /// of them when fewer.
    top: Vec<(u32, f64)>,
    asked: usize,
    /// The next of `top`.
    at: usize,
}

impl<'a> Searched<'a> {
    /// The arena of `bucket`, of whose facts `ops` are novelty's.
    fn open(
        arena: &'a FulltextArena,
        prepared: Arc<PreparedFulltextQuery>,
        p_id: u32,
        bucket: Bucket,
        ops: &[OverlayOp],
        need: usize,
    ) -> Self {
        let terms = prepared
            .terms
            .iter()
            .filter_map(|t| {
                Some(QueryTerm {
                    term_id: t.arena_term_id?,
                    idf: t.idf,
                })
            })
            .collect();
        let touched = bucket
            .kinds
            .iter()
            .flat_map(|(o_type, _)| ops_on(ops, *o_type))
            .map(|op| (op.o_type, op.o_key, op.s_id, op.o_i))
            .collect();
        let mut searched = Self {
            arena,
            prepared,
            terms,
            p_id,
            kinds: bucket.kinds,
            touched,
            top: Vec::new(),
            asked: 0,
            at: 0,
        };
        searched.widen(need.max(16));
        searched
    }

    /// Read the `asked` best strings of the postings.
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
        store: &Arc<BinaryIndexStore>,
        g_id: GraphId,
        string_id: u32,
        score: f64,
    ) -> Result<Vec<Found>> {
        let string_id = u64::from(string_id);
        let mut found = Vec::new();
        for (o_type, lang) in &self.kinds {
            for (s_id, o_i) in rows_of(ctx, store, g_id, self.p_id, *o_type, string_id)? {
                if !self.touched.contains(&(*o_type, string_id, s_id, o_i)) {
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
    store: &Arc<BinaryIndexStore>,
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
