//! Narrowing a search index's incremental sync to the subjects that changed.

use serde_json::Value as JsonValue;
use std::collections::HashSet;
use std::sync::Arc;
use tracing::debug;

/// How many affected subjects an incremental sync reads and applies at a
/// time, when its indexing query narrows to them: what bounds its memory.
const SYNC_SLICE: usize = 1_000;

/// An incremental sync's reads: its indexing `query` over the `affected`
/// subjects, with the subjects each read answers for.
///
/// Narrowed where it can be ([`scope_indexing_query_to_subjects`]), a
/// [`SYNC_SLICE`] of the subjects at a time, each to be applied before the
/// next is read: a window may touch tens of thousands of subjects (a source
/// ingested whole), and their documents, held at once, are the sync's memory.
/// Applying a slice upserts what it returned and removes, of that slice, what
/// no longer matches: the same index as one apply. Otherwise the whole query
/// once, for every affected subject: the same index, more of it computed.
///
/// A decline is correct, not an error, but it is also invisible: the sync
/// stays O(corpus) and nothing says why. Both outcomes log, a decline with its
/// reason.
pub(crate) fn scoped_to_subjects<'a>(
    query: &'a JsonValue,
    affected: &HashSet<Arc<str>>,
    graph_source_id: &'a str,
) -> Box<dyn Iterator<Item = (JsonValue, HashSet<Arc<str>>)> + Send + 'a> {
    if let Err(reason) = narrows(query) {
        debug!(
            graph_source_id,
            affected_count = affected.len(),
            reason,
            "Indexing query not narrowed; falling back to the full scan"
        );
        return Box::new(std::iter::once((query.clone(), affected.clone())));
    }
    let mut sorted: Vec<Arc<str>> = affected.iter().cloned().collect();
    sorted.sort_unstable();
    let slices = sorted.len().div_ceil(SYNC_SLICE);
    Box::new((0..slices).filter_map(move |n| {
        let slice = sorted.iter().skip(n * SYNC_SLICE).take(SYNC_SLICE);
        let slice: HashSet<Arc<str>> = slice.cloned().collect();
        let scoped = scope_indexing_query_to_subjects(query, &slice).ok()?;
        debug!(
            graph_source_id,
            affected_count = slice.len(),
            "Scoped indexing query to affected subjects"
        );
        Some((scoped, slice))
    }))
}

/// Whether an indexing `query` narrows to subjects, whichever they are.
fn narrows(query: &JsonValue) -> std::result::Result<(), &'static str> {
    let any = HashSet::from([Arc::from("urn:any")]);
    scope_indexing_query_to_subjects(query, &any).map(drop)
}

/// The query for the documents alone, each its IRI, of an indexing `query`
/// that narrows to them; none of one that does not.
#[cfg(feature = "vector")]
pub(crate) fn subjects_query(query: &JsonValue) -> Option<JsonValue> {
    narrows(query).ok()?;
    let subject_var = query.get("select")?.as_object()?.keys().next()?;
    let mut subjects = query.clone();
    subjects
        .as_object_mut()?
        .insert("select".to_string(), serde_json::json!(subject_var));
    Some(subjects)
}

/// Outcome of narrowing an indexing query: the narrowed query, or the reason it
/// could not be narrowed.
///
/// Spelled with `std::result::Result` because `Result` in this crate is an
/// alias over `ApiError`, and a decline is not an API error — it is the
/// ordinary, correct fallback to the unscoped query.
type ScopeOutcome = std::result::Result<JsonValue, &'static str>;

/// Clauses that shape the result set rather than the scan, paired with why each
/// one refuses narrowing, in **both** spellings the query parser accepts
/// (`parse/options.rs` reads `groupBy` or `group-by`; `parse/mod.rs` reads
/// `selectOne` or `select-one`). Any of them present means the query cannot be
/// narrowed safely — see [`scope_indexing_query_to_subjects`].
///
/// Reason and clause live together so adding a spelling cannot silently inherit
/// the wrong explanation.
const RESULT_SHAPING_CLAUSES: &[(&str, &str)] = &[
    (
        "limit",
        "the query carries `limit`, which truncates the result set",
    ),
    (
        "offset",
        "the query carries `offset`, which truncates the result set",
    ),
    (
        "groupBy",
        "the query carries `groupBy`, which reshapes the result set",
    ),
    (
        "group-by",
        "the query carries `groupBy`, which reshapes the result set",
    ),
    (
        "having",
        "the query carries `having`, which filters the result set",
    ),
    (
        "selectOne",
        "the query uses `selectOne`, which returns a single row",
    ),
    (
        "select-one",
        "the query uses `selectOne`, which returns a single row",
    ),
];

/// Narrow an indexing query to a known set of subject IRIs by binding its
/// subject variable with a `values` clause.
///
/// An incremental sync already knows, from the commit log, exactly which
/// subjects changed — but the indexing query it then runs is the *whole* query
/// over the *whole* ledger, and the affected set is only applied afterwards as
/// a filter. That makes every incremental sync O(corpus) rather than O(delta),
/// which is the dominant cost once an index is maintained continuously.
///
/// Returns `None` whenever the query cannot be narrowed **safely**, in which
/// case the caller runs the original query and filters as before. Falling back
/// is always correct — just slower — so every uncertain case returns `None`
/// rather than guessing:
///
/// - the subject variable cannot be identified (see below);
/// - the query already carries a top-level `values` clause, which this would
///   have to merge with rather than replace;
/// - the query shapes its own result set with `limit`, `offset`, `groupBy` or
///   `having`, or asks for a single row with `selectOne` (see below);
/// - the affected set is empty (the caller treats that as a full resync).
///
/// The subject variable is the single key of an object-form `select` —
/// `{"select": {"?x": ["@id", "ex:title"]}}` — which is the shape
/// `PropertyDeps::from_indexing_query` already assumes and the shape the BM25
/// documentation specifies. A list-form select (`["?x", "?title"]`) does not
/// identify which variable is the document, so it is left alone.
///
/// **Why result-shaping clauses must decline rather than narrow.** Scoping is
/// only sound while it changes how rows are *found* and not which rows come
/// back. Anything that truncates the result set breaks that, because scoping
/// changes what the truncation is applied to. `apply_update` splits the
/// affected set two ways: a subject the query returned is upserted, and a
/// subject in `affected` but not in `seen` is passed to `remove_document`. So
/// for a query carrying `limit`, the two paths take *opposite* actions on the
/// same input. With `"limit": 2` over a four-document corpus, the initial build
/// indexes `doc1, doc2`; a commit then touches `doc4`. Unscoped, the sync runs
/// the full query, gets `doc1, doc2`, finds `doc4` unseen and removes it — a
/// no-op here. Scoped, `doc4` is the only row the query can return, so it is
/// upserted, leaving a three-document index where `resync_bm25_index` would
/// produce two. `offset`, `groupBy` and `having` truncate or reshape for the
/// same reason. `selectOne` is the same class and is stricter, not looser: it
/// returns one row, so scoping changes *which* row rather than merely how it
/// was found. Declining costs nothing but the optimisation on shapes we cannot
/// reason about, which is the trade this function already commits to above.
///
/// The kebab-case spellings matter: `parse/options.rs` reads `groupBy` **or**
/// `group-by`, and `parse/mod.rs` reads `selectOne` **or** `select-one`, so a
/// guard naming only the camelCase form would let the other spelling through
/// into exactly the divergence above. `limit`, `offset` and `having` have no
/// alias. `orderBy` is deliberately absent: ordering alone does not change
/// which rows come back, and every clause that turns an order into a
/// truncation is already declined here.
///
/// The saving comes from the *indexed* portion of the ledger, where a bound
/// subject seeks into the leaflets instead of scanning them: fuel is flat in
/// corpus size when scoped against linear when not, ~270x at 400 documents
/// (`scoped_indexing_query_narrows_the_indexed_scan`). Novelty is a linear
/// structure with no subject index, so rows committed since the last index
/// build are still walked and the win over that portion is only ~1.5x. That
/// makes this complementary to the reindex thresholds rather than a
/// substitute — `reindex_min_bytes` is what bounds how much novelty a sync
/// has to walk.
fn scope_indexing_query_to_subjects(
    query: &JsonValue,
    affected_iris: &HashSet<Arc<str>>,
) -> ScopeOutcome {
    // The error carries WHY, so the caller can say which condition declined
    // instead of leaving an operator to guess why a sync is still slow.
    if affected_iris.is_empty() {
        return Err("the affected set is empty (the caller treats this as a full resync)");
    }
    if query.get("values").is_some() {
        return Err("the query already carries a top-level `values` clause");
    }
    if let Some(&(_, reason)) = RESULT_SHAPING_CLAUSES
        .iter()
        .find(|(clause, _)| query.get(clause).is_some())
    {
        return Err(reason);
    }

    // Object-form select only, with exactly one key: that key is the document
    // variable. `selectOne` is declined above, not accepted here.
    let Some(select) = query.get("select") else {
        return Err("the query has no `select` clause");
    };
    let Some(obj) = select.as_object() else {
        return Err("the `select` is not object-form, so it names no document variable");
    };
    let mut keys = obj.keys();
    let Some(subject_var) = keys.next() else {
        return Err("the `select` object is empty");
    };
    if keys.next().is_some() {
        return Err("the `select` binds more than one variable, so the document is ambiguous");
    }
    if !subject_var.starts_with('?') {
        return Err("the `select` key is not a variable");
    }

    // Bind the document variable to the affected IRIs. Full IRIs, not the
    // prefixed forms: `values` cells resolve against stored IRIs, whereas the
    // prefix expansion the caller builds exists to match formatted JSON-LD
    // output. Sorted so the generated query is deterministic — it shows up in
    // logs and in the differential test.
    let mut iris: Vec<&str> = affected_iris
        .iter()
        .map(std::convert::AsRef::as_ref)
        .collect();
    iris.sort_unstable();
    let rows: Vec<JsonValue> = iris
        .into_iter()
        .map(|iri| serde_json::json!({ "@id": iri }))
        .collect();

    let mut scoped = query.clone();
    let Some(scoped_obj) = scoped.as_object_mut() else {
        return Err("the query is not a JSON object");
    };
    scoped_obj.insert("values".to_string(), serde_json::json!([subject_var, rows]));
    Ok(scoped)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn iris(v: &[&str]) -> HashSet<Arc<str>> {
        v.iter().map(|s| Arc::from(*s)).collect()
    }

    fn doc_query() -> JsonValue {
        serde_json::json!({
            "@context": { "ex": "http://example.org/" },
            "where": [{ "@id": "?x", "@type": "ex:Doc", "ex:title": "?title" }],
            "select": { "?x": ["@id", "ex:title"] }
        })
    }

    #[test]
    fn binds_the_select_variable_to_the_affected_iris() {
        let scoped = scope_indexing_query_to_subjects(
            &doc_query(),
            &iris(&["http://example.org/doc2", "http://example.org/doc1"]),
        )
        .expect("the documented indexing-query shape should be scopable");

        // Sorted, so the generated query is deterministic across runs.
        assert_eq!(
            scoped["values"],
            serde_json::json!([
                "?x",
                [
                    { "@id": "http://example.org/doc1" },
                    { "@id": "http://example.org/doc2" }
                ]
            ])
        );
        // Everything else is carried through untouched.
        assert_eq!(scoped["where"], doc_query()["where"]);
        assert_eq!(scoped["select"], doc_query()["select"]);
    }

    /// Decline, and say which condition fired. Asserting the reason rather than
    /// just `is_err()` is what stops one guard silently covering for another —
    /// delete the `limit` check and the `limit` case must fail, not fall through
    /// to some other decline and still pass.
    fn assert_declines(q: &JsonValue, expect_reason_contains: &str) {
        let err = scope_indexing_query_to_subjects(q, &iris(&["http://example.org/doc1"]))
            .expect_err("this query shape must not be narrowed");
        assert!(
            err.contains(expect_reason_contains),
            "declined for the wrong reason: wanted something containing \
             {expect_reason_contains:?}, got {err:?}"
        );
    }

    #[test]
    fn declines_a_list_form_select() {
        // A list select does not say which variable is the document, so there is
        // nothing safe to bind.
        let q = serde_json::json!({
            "where": [{ "@id": "?x", "ex:title": "?title" }],
            "select": ["?x", "?title"]
        });
        assert_declines(&q, "not object-form");
    }

    #[test]
    fn declines_a_multi_variable_select() {
        let q = serde_json::json!({
            "select": { "?x": ["@id"], "?y": ["@id"] }
        });
        assert_declines(&q, "more than one variable");
    }

    #[test]
    fn declines_a_query_that_already_has_values() {
        // Injecting here would have to merge with the caller's own bindings.
        let mut q = doc_query();
        q["values"] = serde_json::json!(["?x", [{ "@id": "http://example.org/doc9" }]]);
        assert_declines(&q, "`values`");
    }

    #[test]
    fn declines_an_empty_affected_set() {
        // The caller treats "nothing affected" as a full resync; binding an empty
        // values list would instead silently index nothing.
        let err = scope_indexing_query_to_subjects(&doc_query(), &iris(&[]))
            .expect_err("an empty affected set must not be narrowed");
        assert!(err.contains("affected set is empty"), "got {err:?}");
    }

    #[test]
    fn declines_every_result_shaping_clause_in_both_spellings() {
        // These do not change how rows are FOUND, they change which rows come
        // BACK — and `apply_update` upserts what the query returned while
        // removing what it did not, so a narrowed truncation makes the two paths
        // disagree about the same subject. Concretely for `limit`: unscoped, an
        // affected subject outside the top-N is unseen and gets removed; scoped,
        // it is the only row and gets upserted, leaving one more document indexed
        // than a full resync would produce.
        //
        // Both spellings are checked because the parser accepts both: missing
        // `group-by` or `select-one` would leave exactly that divergence reachable
        // through the alias.
        for (clause, reason) in [
            ("limit", "`limit`"),
            ("offset", "`offset`"),
            ("groupBy", "`groupBy`"),
            ("group-by", "`groupBy`"),
            ("having", "`having`"),
        ] {
            let mut q = doc_query();
            q[clause] = serde_json::json!(2);
            assert_declines(&q, reason);
        }
    }

    #[test]
    fn declines_select_one_in_both_spellings() {
        // `selectOne` returns a single row, so scoping changes WHICH row rather
        // than how it was found. Accepting it "for symmetry with the parser" was
        // the original justification, and symmetry is not a safety argument.
        for clause in ["selectOne", "select-one"] {
            let mut q = serde_json::json!({
                "@context": { "ex": "http://example.org/" },
                "where": [{ "@id": "?x", "@type": "ex:Doc", "ex:title": "?title" }]
            });
            q[clause] = serde_json::json!({ "?x": ["@id", "ex:title"] });
            assert_declines(&q, "`selectOne`");
        }
    }
}
