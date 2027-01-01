//! Fulltext scoring function implementation
//!
//! Implements `fulltext(?content, "query")` — a scoring function for
//! `@fulltext`-typed literals. Returns a numeric score (f64) for `@fulltext`
//! values, `0.0` when no terms match, or `None` (unbound) for non-`@fulltext` values.
//!
//! Predicate scoping is implicit: when `?content` is bound from a where-clause
//! pattern, the binding is an `EncodedLit` which carries `p_id` and `dt_id`.
//! The function reads the raw `Binding` to access this metadata rather than
//! going through `eval_to_comparable()` which strips it.
//!
//! **Scoring strategy**:
//! - When a `FulltextArena` is available for `(g_id, p_id)`, uses unified BM25
//!   scoring with **effective corpus stats** = arena stats + novelty delta.
//!   Both indexed docs (from the arena) and novelty docs (analyzed on the fly)
//!   are scored with the same formula, ensuring consistent ranking.
//! - Falls back to per-document TF-saturation when no arena is available
//!   (e.g., novelty-only data not yet indexed, or Binding::Lit without p_id).

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, LazyLock};

use once_cell::sync::Lazy;

// moka's eviction clock reads std::time::Instant at cache construction, which
// aborts on wasm32-unknown-unknown; use core's clock-free LRU stand-in there.
#[cfg(target_arch = "wasm32")]
use fluree_db_core::wasm_cache::Cache as SyncCache;
#[cfg(not(target_arch = "wasm32"))]
use moka::sync::Cache as SyncCache;

use crate::binding::RowAccess;
use crate::context::ExecutionContext;
use crate::error::Result;
use crate::ir::Expression;
use crate::novel_words::{novel_words, Novel, NovelWords, Posting};

use super::helpers::check_arity;
use super::value::ComparableValue;

use fluree_db_binary_index::analyzer::{Analyzer, Language};
use fluree_db_binary_index::arena::fulltext::{tf_norm, Term};
use fluree_db_binary_index::FulltextArena;
use fluree_db_core::ids::DatatypeDictId;
use fluree_db_core::memory::Kept;
use fluree_db_core::value_id::ObjKind;
use fluree_db_core::FlakeValue;
use fluree_vocab::namespaces::FLUREE_DB;

/// BM25 parameters
const K1: f64 = 1.2;
const B: f64 = 0.75;

/// Analyzer version constant — bump when the analyzer changes to invalidate cached deltas.
const ANALYZER_VERSION: u8 = 1;

/// A text analyzed: what scoring reads of a value no arena holds.
pub(crate) struct AnalyzedText {
    /// Analyzed term → frequency for this string.
    pub(crate) term_freqs: HashMap<String, u32>,
    /// Total term count (sum of all TF values).
    pub(crate) doc_len: u32,
}

/// Each text's analysis, by its language and itself.
type Analyzed = Kept<(Language, Arc<str>), Arc<AnalyzedText>>;

static ANALYZED: LazyLock<Arc<Analyzed>> = LazyLock::new(|| {
    Kept::one_in(64, |(_, text), a| {
        let terms: usize = a.term_freqs.keys().map(|t| t.len() + 48).sum();
        text.len() + terms
    })
});

/// `text` as `language` analyzes it, kept across queries: a value novelty
/// holds is scored by every search, and counted again after every commit,
/// until an index holds it.
pub(crate) fn analyzed(language: Language, text: &str) -> Arc<AnalyzedText> {
    let key = (language, Arc::from(text));
    ANALYZED.get(&key).unwrap_or_else(|| {
        let term_freqs = Analyzer::shared(language).analyze_to_term_freqs(text);
        let doc_len = term_freqs.values().sum();
        let analyzed = Arc::new(AnalyzedText {
            term_freqs,
            doc_len,
        });
        ANALYZED.put(key, Arc::clone(&analyzed));
        analyzed
    })
}

/// A bucket's language: its id in the index's language dictionary, or the
/// tag of one only novelty holds (no index has held a value in it yet).
#[derive(Clone, PartialEq, Eq, Hash)]
enum LangKey {
    Id(u16),
    Tag(Arc<str>),
}

/// Drop every text analyzed and word of novelty's kept across queries.
pub(crate) fn clear_novelty_texts() {
    crate::novel_words::clear_novel_words();
    ANALYZED.clear();
}

/// Resolve string text → string_id using persisted dict then novelty dict.
fn resolve_string_id(
    binary_store: &fluree_db_binary_index::BinaryIndexStore,
    dict_novelty: Option<&fluree_db_core::DictNovelty>,
    text: &str,
) -> Option<u32> {
    // Try persisted reverse dict first
    if let Ok(Some(id)) = binary_store.find_string_id(text) {
        return Some(id);
    }
    // Try novelty dict
    if let Some(dn) = dict_novelty {
        if let Some(id) = dn.strings.find_string(text) {
            return Some(id);
        }
    }
    None
}

/// The words of `p_id`'s texts novelty writes.
fn words_of(
    ctx: &ExecutionContext<'_>,
    g_id: fluree_db_core::GraphId,
    p_id: u32,
) -> Result<Option<Arc<NovelWords>>> {
    if !crate::fast_path_common::overlay_has_novelty(ctx) {
        return Ok(None);
    }
    let Some(store) = ctx.binary_store() else {
        return Ok(None);
    };
    let Some(iri) = store.resolve_predicate_iri(p_id) else {
        return Ok(None);
    };
    let pred_sid = store.encode_iri(iri);
    novel_words(ctx, store, g_id, &pred_sid)
}

// =============================================================================
// Unified BM25 scoring
// =============================================================================

/// The corpus an arena and novelty hold together.
struct EffectiveStats {
    n: f64,
    avgdl: f64,
}

fn compute_effective_stats(arena: &FulltextArena, novel: &Novel<'_>) -> EffectiveStats {
    let n = (arena.facts() + novel.n()).max(1) as f64;
    let sum_dl = (arena.words() + novel.sum_dl()).max(1) as f64;
    EffectiveStats {
        n,
        avgdl: sum_dl / n,
    }
}

/// The facts a query term is weighed by, of the `n_prime` there are.
fn effective_df(df: i64, n_prime: f64) -> f64 {
    (df.max(0) as f64).min(n_prime)
}

/// Analyze query text with the caller-provided analyzer and deduplicate stems.
fn analyze_and_dedup_query_with(analyzer: &Analyzer, query_text: &str) -> Vec<String> {
    let mut terms = analyzer.analyze_to_strings(query_text);
    terms.sort();
    terms.dedup();
    terms
}

/// The most terms one prefix stands for: the most frequent of those it
/// begins, as Lucene bounds a prefix query's rewrite.
const PREFIX_TERMS: usize = 128;

/// A query's words and its prefixes: a word ending in `*` (`aus*`) stands
/// for every term that begins with it, tokenized and lowercased (a word
/// being typed is no word to stem; [`query_terms`] also tries it as the
/// language analyzes it, which folds what its stemmer folds, `ö` to `o`).
fn words_and_prefixes(query_text: &str) -> (String, Vec<String>) {
    let mut words = String::new();
    let mut prefixes = Vec::new();
    for token in query_text.split_whitespace() {
        match token.strip_suffix('*').filter(|t| !t.is_empty()) {
            Some(prefix) => {
                let mut parts = Analyzer::shared(Language::Unknown).analyze_to_strings(prefix);
                // Its last part is the one typed so far; any before it are words.
                if let Some(last) = parts.pop() {
                    prefixes.push(last);
                }
                for part in parts {
                    words.push_str(&part);
                    words.push(' ');
                }
            }
            None => {
                words.push_str(token);
                words.push(' ');
            }
        }
    }
    (words, prefixes)
}

/// What `query_text` has looked up in an arena of `language`, as
/// [`query_terms`] does: its words analyzed, and the forms of each prefix.
pub(crate) fn looked_up(language: Language, query_text: &str) -> (Vec<String>, Vec<String>) {
    let analyzer = Analyzer::shared(language);
    let (words, prefixes) = words_and_prefixes(query_text);
    let forms = prefixes.into_iter().flat_map(|p| forms_of(analyzer, p));
    (
        analyze_and_dedup_query_with(analyzer, &words),
        forms.collect(),
    )
}

/// A prefix as typed, and as the language analyzes it.
fn forms_of(analyzer: &Analyzer, prefix: String) -> Vec<String> {
    let mut forms = analyzer.analyze_to_strings(&prefix);
    forms.retain(|f| *f != prefix);
    forms.insert(0, prefix);
    forms
}

/// The query's terms: its words analyzed, and each prefix's terms, those of
/// the arena and those only novelty holds, the most frequent first; in order,
/// each with the arena's postings of it and how many facts it is weighed by:
/// those that hold it, or, of a prefix's, those that hold any the prefix
/// begins. What was typed is one word, as common as all it may be (Lucene
/// blends a fuzzy word's variants alike): else the rarest word a common
/// beginning has ("of*", Offaly) outweighs the word that was meant.
fn query_terms(
    analyzer: &Analyzer,
    arena: &FulltextArena,
    novel: &Novel<'_>,
    query_text: &str,
) -> Result<Vec<(String, Term, i64)>> {
    let (words, prefixes) = words_and_prefixes(query_text);
    let mut all = BTreeMap::new();
    for word in analyze_and_dedup_query_with(analyzer, &words) {
        let indexed = arena.term(&word).map_err(unread)?;
        let df = indexed.df + novel.df(&word);
        all.insert(word, (indexed, df));
    }
    for prefix in prefixes {
        let forms = forms_of(analyzer, prefix);
        let mut terms: HashMap<String, (i64, Term)> = HashMap::new();
        for form in &forms {
            let begun = arena.begun(form, PREFIX_TERMS).map_err(unread)?;
            terms.extend(begun.into_iter().map(|(t, term)| (t, (term.df, term))));
        }
        for form in &forms {
            for (term, df) in novel.with_prefix(form) {
                if df <= 0 || terms.contains_key(term) {
                    continue;
                }
                let indexed = arena.term(term).map_err(unread)?;
                if indexed.df <= 0 {
                    terms.insert(term.to_string(), (df, indexed));
                }
            }
        }
        let mut terms: Vec<(String, (i64, Term))> = terms.into_iter().collect();
        terms.sort_by(|(a, (x, _)), (b, (y, _))| y.cmp(x).then_with(|| a.cmp(b)));
        terms.truncate(PREFIX_TERMS);
        let held = |(term, (_, indexed)): &(String, (i64, Term))| indexed.df + novel.df(term);
        let begun: i64 = terms.iter().map(|t| held(t).max(0)).sum();
        for (term, (_, indexed)) in terms {
            // A word asked too, or begun by another prefix: by the rarer.
            let (_, df) = all.entry(term).or_insert((indexed, begun));
            *df = begun.min(*df);
        }
    }
    let all = all.into_iter();
    Ok(all
        .map(|(term, (indexed, df))| (term, indexed, df))
        .collect())
}

/// A read of an arena that failed.
fn unread(e: std::io::Error) -> crate::error::QueryError {
    crate::error::QueryError::from_io("full-text index", e)
}

// =============================================================================
// Prepared per-query scoring
// =============================================================================

/// One analyzed query stem with its precomputed scoring inputs.
pub(crate) struct PreparedTerm {
    /// The analyzed stem — used to probe novelty-doc term freqs.
    pub(crate) stem: String,
    /// The arena's postings of the stem: none if it is not indexed.
    pub(crate) indexed: Term,
    /// Effective-IDF weight: `ln((N' - df' + 0.5) / (df' + 0.5) + 1)`,
    /// where `N'`/`df'` are arena stats merged with what novelty changes, a
    /// prefix's terms all weighed as one ([`query_terms`]).
    pub(crate) idf: f64,
}

/// Query-invariant scoring state for one `(arena bucket, query string)` pair.
///
/// `eval_fulltext` runs once per bound row; everything here — bucket
/// analyzer choice, query tokenize+stem, per-term arena postings, IDF
/// weights, effective corpus stats — depends only on the bucket and the
/// query string. Computed once and cached (`PREPARED_CACHE`), so scoring a
/// row reduces to a probe of each query term's postings.
pub(crate) struct PreparedFulltextQuery {
    /// Bucket language — needed again only on the fallback path where an
    /// unindexed document's text must be analyzed per row.
    pub(crate) language: Language,
    /// One entry per distinct query stem, in sorted stem order (the order
    /// the analyze+dedup produces, so score accumulation matches the
    /// unprepared reference formula term-for-term).
    pub(crate) terms: Vec<PreparedTerm>,
    /// Effective average document length (arena and novelty).
    pub(crate) avgdl: f64,
}

impl PreparedFulltextQuery {
    /// Compute prepared state for `terms`, as [`query_terms`] gives them.
    ///
    /// Pure function of its inputs — the caching / context plumbing lives in
    /// [`get_or_prepare`].
    fn compute(
        arena: &FulltextArena,
        novel: &Novel<'_>,
        language: Language,
        terms: Vec<(String, Term, i64)>,
    ) -> Self {
        let stats = compute_effective_stats(arena, novel);
        let terms = terms
            .into_iter()
            .map(|(stem, indexed, df)| {
                let df = effective_df(df, stats.n);
                let idf = ((stats.n - df + 0.5) / (df + 0.5) + 1.0).ln();
                PreparedTerm { stem, indexed, idf }
            })
            .collect();
        Self {
            language,
            terms,
            avgdl: stats.avgdl,
        }
    }

    /// BM25 TF-saturation component for one term occurrence count.
    #[inline]
    fn tf_norm(&self, tf: f64, dl: f64) -> f64 {
        tf_norm(tf, dl, self.avgdl)
    }

    /// Score the text `string_id` from the arena's postings, with no text
    /// analysis. None if no index has read it.
    pub(crate) fn score_indexed(
        &self,
        arena: &FulltextArena,
        string_id: u32,
    ) -> Result<Option<f64>> {
        let mut score = None;
        for term in &self.terms {
            if let Some(p) = term.indexed.posting(string_id).map_err(unread)? {
                let part = term.idf * self.tf_norm(p.tf.into(), p.len.into());
                score = Some(score.unwrap_or(0.0) + part);
            }
        }
        if score.is_none() && arena.holds(string_id).map_err(unread)? {
            score = Some(0.0);
        }
        Ok(score)
    }

    /// Score an unindexed text from its words' postings, each with the place
    /// of its term in [`Self::terms`], in order.
    pub(crate) fn score_postings<'p>(
        &self,
        held: impl Iterator<Item = (usize, &'p Posting)>,
    ) -> f64 {
        held.fold(0.0, |score, (at, p)| {
            score + self.terms[at].idf * self.tf_norm(p.tf.into(), p.doc_len.into())
        })
    }

    /// Score an unindexed (novelty/decoded) doc from analyzed term freqs.
    pub(crate) fn score_novelty_doc(
        &self,
        doc_term_freqs: &HashMap<String, u32>,
        doc_len: u32,
    ) -> f64 {
        let dl = doc_len as f64;
        let mut score = 0.0;
        for term in &self.terms {
            let tf = doc_term_freqs.get(term.stem.as_str()).copied().unwrap_or(0) as f64;
            if tf > 0.0 {
                score += term.idf * self.tf_norm(tf, dl);
            }
        }
        score
    }
}

/// Cache key for prepared per-query scoring state: the read state names the
/// arena whose postings it holds and the novelty baked into its IDF weights.
#[derive(Clone, PartialEq, Eq, Hash)]
struct PreparedKey {
    state: fluree_db_core::ReadState,
    p_id: u32,
    lang: LangKey,
    analyzer_version: u8,
    query: Arc<str>,
}

static PREPARED_CACHE: Lazy<SyncCache<PreparedKey, Arc<PreparedFulltextQuery>>> =
    Lazy::new(|| SyncCache::builder().max_capacity(64).build());

/// The state kept under `key`, prepared if there is none.
fn prepared_once(
    key: PreparedKey,
    prepare: impl FnOnce() -> Result<Arc<PreparedFulltextQuery>>,
) -> Result<Arc<PreparedFulltextQuery>> {
    if let Some(kept) = PREPARED_CACHE.get(&key) {
        return Ok(kept);
    }
    let prepared = prepare()?;
    PREPARED_CACHE.insert(key, Arc::clone(&prepared));
    Ok(prepared)
}

/// What the one-slot memo compares on every row. The store's process-unique
/// id and the overlay's content version tell states apart as the read state
/// does, with no digest to compute per row.
#[derive(PartialEq, Eq)]
struct RowProbe {
    store_id: u64,
    content_version: u64,
    to_t: i64,
    g_id: fluree_db_core::GraphId,
    p_id: u32,
    lang_id: u16,
    query: Arc<str>,
}

thread_local! {
    /// One-slot memo in front of `PREPARED_CACHE`: rows arrive in long runs
    /// of the same `(bucket, query)`, so consecutive hits skip the moka
    /// probe (and its key hash of the query string) entirely.
    static LAST_PREPARED: std::cell::RefCell<Option<(RowProbe, Arc<PreparedFulltextQuery>)>> =
        const { std::cell::RefCell::new(None) };
}

/// Get (or compute and cache) the prepared scoring state for one arena
/// bucket and query string, by the property's `words` where they are at hand.
pub(crate) fn get_or_prepare(
    ctx: &ExecutionContext<'_>,
    arena: &FulltextArena,
    g_id: fluree_db_core::GraphId,
    p_id: u32,
    lang_id: u16,
    query_str: &Arc<str>,
    words: Option<&NovelWords>,
) -> Result<Arc<PreparedFulltextQuery>> {
    let prepare = || {
        // Bucket's BCP-47 tag → analyzer; same choice that built the arena.
        // `lang_id == 0` shouldn't appear as a bucket key (buckets are keyed
        // by real dict-assigned IDs); it, or a missing tag, is English, as
        // the arena build has it.
        let bucket_tag: String = ctx
            .binary_store()
            .filter(|_| lang_id != 0)
            .and_then(|s| s.resolve_language_tag(lang_id))
            .unwrap_or_else(|| "en".to_string());
        prepare_bucket(ctx, arena, g_id, p_id, &bucket_tag, query_str, words)
    };
    let overlay = ctx.overlay();
    let Some(content_version) = overlay.content_version() else {
        return prepare();
    };
    let probe = RowProbe {
        store_id: ctx.binary_store().map_or(0, |s| s.store_id()),
        content_version,
        to_t: ctx.to_t,
        g_id,
        p_id,
        lang_id,
        query: Arc::clone(query_str),
    };
    if let Some(hit) = LAST_PREPARED.with(|slot| {
        slot.borrow()
            .as_ref()
            .filter(|(last, _)| *last == probe)
            .map(|(_, v)| Arc::clone(v))
    }) {
        return Ok(hit);
    }

    let db = fluree_db_core::GraphDbRef::new(ctx.active_snapshot, g_id, overlay, ctx.to_t);
    let prepared = match fluree_db_core::ReadState::of(db) {
        Ok(state) => {
            let key = PreparedKey {
                state,
                p_id,
                lang: LangKey::Id(lang_id),
                analyzer_version: ANALYZER_VERSION,
                query: Arc::clone(query_str),
            };
            prepared_once(key, prepare)?
        }
        // Not kept across queries, but the probe is still exact across rows.
        Err(_) => prepare()?,
    };

    LAST_PREPARED.with(|slot| {
        *slot.borrow_mut() = Some((probe, Arc::clone(&prepared)));
    });
    Ok(prepared)
}

/// The prepared scoring state of one bucket: its analyzer, what novelty
/// changes of it, the query's terms and their IDF weights.
fn prepare_bucket(
    ctx: &ExecutionContext<'_>,
    arena: &FulltextArena,
    g_id: fluree_db_core::GraphId,
    p_id: u32,
    bucket_tag: &str,
    query_str: &Arc<str>,
    words: Option<&NovelWords>,
) -> Result<Arc<PreparedFulltextQuery>> {
    let language = Language::from_bcp47(bucket_tag);
    let read = match words {
        Some(_) => None,
        None => words_of(ctx, g_id, p_id)?,
    };
    let novel = words.or(read.as_deref()).map(|w| w.of_arena(bucket_tag));
    let novel = novel.unwrap_or_default();
    let terms = query_terms(Analyzer::shared(language), arena, &novel, query_str)?;
    let prepared = PreparedFulltextQuery::compute(arena, &novel, language, terms);
    Ok(Arc::new(prepared))
}

/// The arena of a configured property no index has held a value of in a
/// language: none of its words, so its values score from novelty's alone.
pub(crate) fn empty_arena() -> &'static FulltextArena {
    static EMPTY: Lazy<FulltextArena> = Lazy::new(FulltextArena::default);
    &EMPTY
}

/// [`get_or_prepare`] for a configured property's values in a language only
/// novelty holds (`tag`, which no index has a language id for): scored from
/// novelty alone, against [`empty_arena`].
pub(crate) fn get_or_prepare_novel(
    ctx: &ExecutionContext<'_>,
    g_id: fluree_db_core::GraphId,
    p_id: u32,
    tag: &str,
    query_str: &Arc<str>,
    words: Option<&NovelWords>,
) -> Result<Arc<PreparedFulltextQuery>> {
    let lang = LangKey::Tag(Arc::from(tag.to_ascii_lowercase()));
    let prepare = || prepare_bucket(ctx, empty_arena(), g_id, p_id, tag, query_str, words);
    let Some(overlay) = ctx.overlay else {
        return prepare();
    };
    let db = fluree_db_core::GraphDbRef::new(ctx.active_snapshot, g_id, overlay, ctx.to_t);
    match fluree_db_core::ReadState::of(db) {
        Ok(state) => prepared_once(
            PreparedKey {
                state,
                p_id,
                lang,
                analyzer_version: ANALYZER_VERSION,
                query: Arc::clone(query_str),
            },
            prepare,
        ),
        Err(_) => prepare(),
    }
}

// =============================================================================
// eval_fulltext
// =============================================================================

/// Evaluate `fulltext(?var, "query")`.
///
/// Return contract:
/// - `Some(Double(score))` for `@fulltext` values (score >= 0.0, including 0.0 for no match)
/// - `None` (unbound) for non-`@fulltext` values or type mismatches
///
/// This lets users sort all `@fulltext` rows by score without needing
/// `(bound ?score)` — non-`@fulltext` rows naturally drop via unbound.
pub fn eval_fulltext<R: RowAccess>(
    args: &[Expression],
    row: &R,
    ctx: Option<&ExecutionContext<'_>>,
) -> Result<Option<ComparableValue>> {
    check_arity(args, 2, "fulltext")?;

    // Extract the query string from args[1]
    // Type mismatch → None (graceful, consistent with vector functions)
    let query_str = match args[1].eval_to_comparable(row, ctx)? {
        Some(ComparableValue::String(s)) => s,
        _ => return Ok(None),
    };

    // Read the raw binding for args[0] — we need p_id and dt_id from EncodedLit
    let var_id = match &args[0] {
        Expression::Var(v) => *v,
        _ => {
            // Non-variable first arg: can't determine predicate context
            return Ok(None);
        }
    };

    let binding = match row.get(var_id) {
        Some(b) => b,
        None => return Ok(None),
    };

    match binding {
        crate::binding::Binding::EncodedLit {
            o_kind,
            o_key,
            p_id,
            dt_id,
            lang_id,
            arena_g_id,
            ..
        } => {
            // Accept either path:
            //   1. `@fulltext`-datatype values (always English bucket), OR
            //   2. Any other string value on a property that has a configured
            //      BM25 arena at the resolved language bucket.
            // Values with no matching arena fall through to the TF-saturation
            // fallback below so we still produce some score for callers.
            let is_fulltext_dt = *dt_id == DatatypeDictId::FULL_TEXT.as_u16();

            // Arena-based unified BM25 scoring.
            // Guard on LEX_ID: the arena is by string_id.
            if ObjKind::from_u8(*o_kind) == ObjKind::LEX_ID {
                if let Some(ctx) = ctx {
                    let g_id = ctx.binary_g_id;
                    // Resolve arena lang_id:
                    //   1. @fulltext datatype → English bucket only.
                    //   2. row lang_id if non-zero (rdf:langString)
                    //   3. the index's English lang id (untagged strings).
                    // Full resolution order with explicit-arg / config-derived
                    // language lands with the 3rd-arg fulltext() form (follow-up).
                    let lookup_lang_id = if !is_fulltext_dt && *lang_id != 0 {
                        *lang_id
                    } else {
                        ctx.fulltext_english_lang_id().unwrap_or(0)
                    };
                    // A configured property no index has held a value of in
                    // this language yet: its values score from novelty alone.
                    let arena = ctx
                        .fulltext_arena(g_id, *p_id, lookup_lang_id)
                        .map(AsRef::as_ref)
                        .or_else(|| ctx.fulltext_configured(*p_id).then(empty_arena));
                    if let Some(arena) = arena {
                        let prepared = get_or_prepare(
                            ctx,
                            arena,
                            g_id,
                            *p_id,
                            lookup_lang_id,
                            &query_str,
                            None,
                        )?;
                        if prepared.terms.is_empty() {
                            return Ok(Some(ComparableValue::Double(0.0)));
                        }

                        if let Some(score) = prepared.score_indexed(arena, *o_key as u32)? {
                            return Ok(Some(ComparableValue::Double(score)));
                        }

                        // Doc not in arena (novelty doc appearing as EncodedLit — rare).
                        // Decode string, analyze, score with unified BM25.
                        if let Some(gv) = ctx.one_graph_view() {
                            if let Ok(FlakeValue::String(text)) = gv.decode_value_from_kind(
                                *o_kind,
                                *o_key,
                                *p_id,
                                *dt_id,
                                *lang_id,
                                *arena_g_id,
                            ) {
                                let doc = analyzed(prepared.language, &text);
                                let score =
                                    prepared.score_novelty_doc(&doc.term_freqs, doc.doc_len);
                                return Ok(Some(ComparableValue::Double(score)));
                            }
                        }
                    }
                }
            }

            // Fallback: decode string and score with TF-saturation.
            // Restricted to `@fulltext`-datatype values to preserve the
            // pre-config behavior that `fulltext(?v, ...)` returns unbound
            // for non-fulltext string values — otherwise every string
            // variable would score against any query, which is surprising.
            // Configured plain-string properties only score when their
            // arena is available (handled by the arena branch above).
            if !is_fulltext_dt {
                return Ok(None);
            }
            let gv = match ctx.and_then(super::super::context::ExecutionContext::one_graph_view) {
                Some(gv) => gv,
                None => return Ok(None),
            };

            let val = gv
                .decode_value_from_kind(*o_kind, *o_key, *p_id, *dt_id, *lang_id, *arena_g_id)
                .map_err(|e| {
                    crate::error::QueryError::Internal(format!("fulltext decode_value: {e}"))
                })?;

            let text = match &val {
                FlakeValue::String(s) => s.as_str(),
                _ => return Ok(None),
            };

            let score = score_tf_saturation(text, &query_str);
            Ok(Some(ComparableValue::Double(score)))
        }
        crate::binding::Binding::Lit {
            val,
            dtc,
            p_id: lit_p_id,
            ..
        } => {
            let text = match val {
                FlakeValue::String(s) => s.as_str(),
                _ => return Ok(None),
            };

            // Check if the datatype matches @fulltext (Sid fields: namespace_code, name)
            let dt = dtc.datatype();
            let is_fulltext_dt = dt.namespace_code == FLUREE_DB && dt.name.as_ref() == "fullText";

            // Arena-based unified BM25 scoring — mirrors the EncodedLit arm.
            //
            // Materialized rows are the NORM whenever the ledger carries
            // novelty: BinaryScanOperator disables late materialization for
            // overlay epochs != 0, so every scanned value arrives here as
            // `Binding::Lit` with `p_id` attached. Configured (non-`@fulltext`)
            // values must score via their arena on this path too, otherwise
            // `fulltext()` goes unbound for EVERY row the moment one
            // unindexed commit exists.
            if let (Some(p_id), Some(ctx)) = (lit_p_id, ctx) {
                let g_id = ctx.binary_g_id;
                // Resolve arena lang_id:
                //   1. `@fulltext` datatype (never lang-tagged) → English bucket.
                //   2. lang-tagged (rdf:langString) → the tag's dict-assigned id.
                //   3. untagged strings → English bucket.
                let tag = dtc.lang_tag();
                let lang_id = match tag {
                    Some(tag) => ctx.binary_store().and_then(|s| s.resolve_lang_id(tag)),
                    None => ctx.fulltext_english_lang_id(),
                };
                let indexed =
                    lang_id.and_then(|l| Some((ctx.fulltext_arena(g_id, *p_id, l)?.as_ref(), l)));
                // A configured property no index has held a value of in this
                // language yet (nor, it may be, the language at all): its
                // values score from novelty alone.
                let bucket = match indexed {
                    Some((arena, l)) => Some((
                        arena,
                        get_or_prepare(ctx, arena, g_id, *p_id, l, &query_str, None)?,
                    )),
                    None if ctx.fulltext_configured(*p_id) => Some((
                        empty_arena(),
                        match lang_id {
                            Some(l) => get_or_prepare(
                                ctx,
                                empty_arena(),
                                g_id,
                                *p_id,
                                l,
                                &query_str,
                                None,
                            )?,
                            None => get_or_prepare_novel(
                                ctx,
                                g_id,
                                *p_id,
                                tag.unwrap_or("en"),
                                &query_str,
                                None,
                            )?,
                        },
                    )),
                    None => None,
                };
                if let Some((arena, prepared)) = bucket {
                    if prepared.terms.is_empty() {
                        return Ok(Some(ComparableValue::Double(0.0)));
                    }

                    // Indexed fast path: a materialized row usually carries a
                    // value that IS in the arena — resolve its string_id and
                    // score from the arena's postings instead of re-analyzing
                    // the document text per row.
                    let string_id = ctx.binary_store().and_then(|store| {
                        resolve_string_id(store, ctx.dict_novelty().map(Arc::as_ref), text)
                    });
                    if let Some(string_id) = string_id {
                        if let Some(score) = prepared.score_indexed(arena, string_id)? {
                            return Ok(Some(ComparableValue::Double(score)));
                        }
                    }

                    // Genuinely unindexed value (novelty doc): analyze and
                    // score with unified BM25.
                    let doc = analyzed(prepared.language, text);
                    let score = prepared.score_novelty_doc(&doc.term_freqs, doc.doc_len);
                    return Ok(Some(ComparableValue::Double(score)));
                }
            }

            // No arena (or no p_id): preserve pre-config semantics —
            // non-`@fulltext` string values stay unbound; `@fulltext` values
            // fall back to TF-saturation.
            if !is_fulltext_dt {
                return Ok(None);
            }
            let score = score_tf_saturation(text, &query_str);
            Ok(Some(ComparableValue::Double(score)))
        }
        _ => Ok(None),
    }
}

/// Score a document against a query using TF-saturation (BM25 TF component).
///
/// Fallback path used when no FulltextArena is available. Uses only per-document
/// term-frequency saturation without corpus-wide IDF or avgdl normalization.
pub(crate) fn score_tf_saturation(doc_text: &str, query_text: &str) -> f64 {
    let analyzer = Analyzer::shared(Language::English);

    let query_terms = analyzer.analyze_to_strings(query_text);
    if query_terms.is_empty() {
        return 0.0;
    }

    let doc_term_freqs = analyzer.analyze_to_term_freqs(doc_text);
    if doc_term_freqs.is_empty() {
        return 0.0;
    }

    // Document length = total term count
    let dl: f64 = doc_term_freqs.values().sum::<u32>() as f64;
    let avgdl = dl; // single-doc; no corpus stats yet

    let mut score = 0.0;
    for qt in &query_terms {
        if let Some(&tf) = doc_term_freqs.get(qt) {
            let tf = tf as f64;
            // TF saturation: tf*(k1+1) / (tf + k1*(1-b+b*dl/avgdl))
            // With dl == avgdl this simplifies to tf*(k1+1) / (tf + k1)
            let tf_component = (tf * (K1 + 1.0)) / (tf + K1 * (1.0 - B + B * dl / avgdl));
            score += tf_component;
        }
    }

    score
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::novel_words::Words;

    #[test]
    fn test_score_basic_match() {
        let score = score_tf_saturation("cargo testing with nextest", "cargo testing");
        assert!(score > 0.0, "Should have positive score for matching terms");
    }

    #[test]
    fn test_score_no_match() {
        let score = score_tf_saturation("hello world", "cargo testing");
        assert_eq!(score, 0.0, "Should have zero score for no matching terms");
    }

    #[test]
    fn test_score_empty_query() {
        let score = score_tf_saturation("cargo testing", "");
        assert_eq!(score, 0.0, "Empty query should produce zero score");
    }

    #[test]
    fn test_score_empty_doc() {
        let score = score_tf_saturation("", "cargo testing");
        assert_eq!(score, 0.0, "Empty document should produce zero score");
    }

    #[test]
    fn test_score_stopwords_only_query() {
        // "the" and "is" are English stopwords; "test" is also a stopword
        // in the Fluree English stopword list
        let score = score_tf_saturation("cargo testing with nextest", "the is");
        assert_eq!(score, 0.0, "Stopwords-only query should produce zero score");
    }

    #[test]
    fn test_score_stemming() {
        // "indexing" and "indexed" should both stem to "index"
        let score1 = score_tf_saturation("indexing documents", "indexed");
        let score2 = score_tf_saturation("indexing documents", "indexing");
        assert!(score1 > 0.0, "Stemmed match should score > 0");
        assert!(score2 > 0.0, "Same-form match should score > 0");
        assert_eq!(score1, score2, "Same stem should produce same score");
    }

    #[test]
    fn test_score_more_matches_higher() {
        let score_one = score_tf_saturation("cargo nextest runner", "cargo");
        let score_two = score_tf_saturation("cargo nextest runner", "cargo nextest");
        assert!(
            score_two > score_one,
            "More matching terms should produce higher score: {score_two} vs {score_one}"
        );
    }

    #[test]
    fn test_score_returns_zero_for_no_overlap() {
        // Verify 0.0 (not None) is returned for analyzed-but-non-matching content
        let score = score_tf_saturation("database query engine", "weather forecast");
        assert_eq!(score, 0.0);
    }

    /// Prepared English-bucket scoring state for `query` against `arena`.
    fn prepare(arena: &FulltextArena, novel: &Novel<'_>, query: &str) -> PreparedFulltextQuery {
        let terms = query_terms(Analyzer::shared(Language::English), arena, novel, query);
        PreparedFulltextQuery::compute(arena, novel, Language::English, terms.unwrap())
    }

    /// An arena of these texts.
    fn build_test_arena(docs: &[(u32, &str)]) -> FulltextArena {
        use fluree_db_binary_index::arena::segment::{Segment, SegmentBuilder};
        let analyzer = Analyzer::shared(Language::English);
        let mut segment = SegmentBuilder::default();
        for (string_id, text) in docs {
            segment.add(*string_id, 1, &analyzer.analyze_to_term_freqs(text));
        }
        let bytes = segment.finish();
        let kind = fluree_db_core::ContentKind::IndexLeaf;
        let cid = fluree_db_core::ContentId::new(kind, &bytes);
        FulltextArena::new(vec![(cid, Arc::new(Segment::held(bytes).unwrap()))])
    }

    fn indexed(prepared: &PreparedFulltextQuery, arena: &FulltextArena, id: u32) -> f64 {
        prepared.score_indexed(arena, id).unwrap().expect("indexed")
    }

    #[test]
    fn test_arena_bm25_scoring() {
        let arena = build_test_arena(&[
            (10, "cargo nextest runner for fast testing"),
            (20, "cargo build optimizations and cargo features"),
            (30, "database query engine performance"),
        ]);

        let prepared = prepare(&arena, &Novel::default(), "cargo");

        // Indexed scoring with no delta
        let score_10 = indexed(&prepared, &arena, 10);
        let score_20 = indexed(&prepared, &arena, 20);
        let score_30 = indexed(&prepared, &arena, 30);
        assert!(prepared.score_indexed(&arena, 40).unwrap().is_none());

        assert!(score_10 > 0.0, "Doc with 'cargo' should score > 0");
        assert!(score_20 > 0.0, "Doc with 'cargo' should score > 0");
        assert_eq!(score_30, 0.0, "Doc without 'cargo' should score 0");

        // Doc 20 mentions "cargo" twice → higher TF
        assert!(
            score_20 > score_10,
            "Doc with higher TF should score higher: {score_20} vs {score_10}"
        );
    }

    #[test]
    fn test_unified_scoring_with_delta() {
        let arena = build_test_arena(&[
            (10, "cargo nextest runner"),
            (20, "database performance tuning"),
        ]);

        // Create a delta simulating one novelty assertion with "cargo" in it
        let delta = Words::of_texts(&[(30, 1, "cargo ship sails")]);

        let score_no_delta = indexed(&prepare(&arena, &Novel::default(), "cargo"), &arena, 10);
        let with_delta = prepare(&arena, &Novel(vec![&delta]), "cargo");
        let score_with_delta = indexed(&with_delta, &arena, 10);

        // With an extra doc containing "cargo", the IDF of "cargo" should decrease
        // (it's now present in more documents), so the score should be lower
        assert!(
            score_with_delta < score_no_delta,
            "Extra doc with 'cargo' should decrease IDF: with_delta={score_with_delta} no_delta={score_no_delta}"
        );
    }

    #[test]
    fn test_novelty_doc_scored_with_unified_bm25() {
        let arena = build_test_arena(&[
            (10, "cargo nextest runner"),
            (20, "database performance tuning"),
        ]);

        let prepared = prepare(&arena, &Novel::default(), "cargo");

        // A novelty doc with the same content as doc 10 should score identically
        let doc_term_freqs =
            Analyzer::shared(Language::English).analyze_to_term_freqs("cargo nextest runner");
        let doc_len = doc_term_freqs.values().sum::<u32>();

        let indexed_score = indexed(&prepared, &arena, 10);
        let novelty_score = prepared.score_novelty_doc(&doc_term_freqs, doc_len);

        assert!(
            (indexed_score - novelty_score).abs() < 1e-10,
            "Same content should produce same score: indexed={indexed_score} novelty={novelty_score}"
        );
    }

    /// What a prefix begins weighs as the one word typed: a rare word with a
    /// common beginning no more than the others, and less than a rarer word.
    #[test]
    fn a_prefixs_words_weigh_as_one() {
        let begun: Vec<String> = (0..20).map(|i| format!("ofa{i}")).collect();
        let mut docs: Vec<(u32, &str)> = (0..).zip(begun.iter().map(String::as_str)).collect();
        docs.push((100, "norway"));
        let arena = build_test_arena(&docs);
        for novel in [
            Novel::default(),
            Novel(vec![&Words::of_texts(&[(200, 1, "ofelia")])]),
        ] {
            let typed = prepare(&arena, &novel, "of* norway*");
            assert!(indexed(&typed, &arena, 100) > indexed(&typed, &arena, 3));
            assert_eq!(indexed(&typed, &arena, 3), indexed(&typed, &arena, 7));
            // Asked as itself too, a word is as rare as it is.
            let asked = prepare(&arena, &novel, "ofa3 of*");
            assert!(indexed(&asked, &arena, 3) > indexed(&asked, &arena, 7));
            // A prefix of one word is that word.
            let (one, word) = (
                prepare(&arena, &novel, "nor*"),
                prepare(&arena, &novel, "norway"),
            );
            assert_eq!(indexed(&one, &arena, 100), indexed(&word, &arena, 100));
        }
    }

    #[test]
    fn test_effective_df_clamped() {
        let arena = build_test_arena(&[(10, "cargo nextest runner")]);

        // Create delta with large negative df (shouldn't happen, but test clamping)
        let delta = Words::of_texts(&[(10, -100, "cargo")]);

        let stats = compute_effective_stats(&arena, &Novel(vec![&delta]));
        let df = effective_df(1 + Novel(vec![&delta]).df("cargo"), stats.n);

        // df should be clamped to [0, N']
        assert!(df >= 0.0, "df should be >= 0, got {df}");
        assert!(
            df <= stats.n,
            "df should be <= N', got {} (N'={})",
            df,
            stats.n
        );
    }

    #[test]
    fn test_analyze_and_dedup_query() {
        // Duplicate terms should be deduplicated
        let terms =
            analyze_and_dedup_query_with(Analyzer::shared(Language::English), "cargo cargo cargo");
        // After stemming, "cargo" stays "cargo", should appear once
        let cargo_count = terms.iter().filter(|t| t.as_str() == "cargo").count();
        assert_eq!(
            cargo_count, 1,
            "Duplicate query terms should be deduplicated"
        );
    }
}
