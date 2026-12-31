//! Fulltext arena building: the words of each property's texts.
//!
//! Groups fulltext entries by `(g_id, p_id, lang_id)`, and writes each
//! group's words, by its language's analyzer, as segments of that arena.
//!
//! Text analysis uses the shared pipeline from `fluree_db_binary_index::analyzer`
//! to ensure scoring consistency between index-time and query-time.

use fluree_db_binary_index::analyzer::{Analyzer, Language};
use fluree_db_binary_index::arena::segment::{self, Segment, SegmentBuilder};
use fluree_db_binary_index::format::column_block::ColumnId;
use fluree_db_binary_index::format::run_record::{RunSortOrder, LIST_INDEX_NONE};
use fluree_db_binary_index::format::run_record_v2::RunRecordV2;
use fluree_db_binary_index::read::binary_index_store::BinaryIndexStore;
use fluree_db_binary_index::{
    BinaryCursor, BinaryFilter, ColumnProjection, ColumnSet, FulltextArenaRef, IndexRoot,
};
use fluree_db_core::o_type::OType;
use fluree_db_core::subject_id::SubjectId;
use fluree_db_core::{ContentId, ContentKind, ContentStore, GraphId};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use crate::error::{IndexerError, Result};
use crate::fulltext_hook::{FulltextEntry, FulltextHookConfig, FulltextSource};
use crate::run_index::resolve::global_dict::LanguageTagDict;

// ============================================================================
// Build + upload pipeline
// ============================================================================

/// The texts of each arena, by graph, property and language: how many more
/// facts hold each, or fewer.
type Texts = BTreeMap<(GraphId, u32, u16), BTreeMap<u32, i64>>;

/// The arenas `entries` go to. A configured property's text goes to its own
/// language's; an untagged one to English (`en`, its id), until a config's
/// `default_language` reaches the indexer, as does every `@fulltext` value.
fn texts_of(entries: &[FulltextEntry], en: u16) -> Texts {
    let mut texts = Texts::new();
    for entry in entries.iter().filter(|e| e.string_id != u32::MAX) {
        let lang_id = match entry.source {
            FulltextSource::Configured if entry.lang_id != 0 => entry.lang_id,
            _ => en,
        };
        *texts
            .entry((entry.g_id, entry.p_id, lang_id))
            .or_default()
            .entry(entry.string_id)
            .or_default() += if entry.is_assert { 1 } else { -1 };
    }
    texts
}

/// The analyzer of a language, by its BCP-47 tag; a missing one is English,
/// as the query side has it for untagged values.
fn analyzer_of(languages: &LanguageTagDict, lang_id: u16) -> Analyzer {
    let tag = languages.resolve(lang_id).unwrap_or("en");
    Analyzer::for_language(Language::from_bcp47(tag))
}

/// Build fulltext arenas from collected entries and upload to CAS: one per
/// graph, property and language ([`texts_of`]).
///
/// Returns per-graph fulltext arena refs for inclusion in `IndexRoot`.
pub(crate) async fn build_and_upload_fulltext_arenas<C: ContentStore + ?Sized>(
    entries: &[FulltextEntry],
    string_dict: &dyn StringLookup,
    languages: &mut LanguageTagDict,
    content_store: &C,
) -> Result<BTreeMap<GraphId, Vec<FulltextArenaRef>>> {
    let mut per_graph: BTreeMap<GraphId, Vec<FulltextArenaRef>> = BTreeMap::new();
    if entries.is_empty() {
        return Ok(per_graph);
    }
    let en = languages.get_or_insert(Some("en"));
    for ((g_id, p_id, lang_id), texts) in texts_of(entries, en) {
        let analyzer = analyzer_of(languages, lang_id);
        let (none, merged) = (Vec::new(), &mut Vec::new());
        let built = add_texts(content_store, none, &texts, string_dict, &analyzer, merged).await?;
        tracing::info!(
            g_id,
            p_id,
            lang_id,
            segments = built.len(),
            "fulltext arena built for (graph, predicate, language)"
        );
        if !built.is_empty() {
            let refs = per_graph.entry(g_id).or_default();
            refs.extend(built.into_iter().map(|segment_cid| FulltextArenaRef {
                p_id,
                lang_id,
                segment_cid,
            }));
        }
    }
    Ok(per_graph)
}

/// What a build makes of the arenas ([`update_fulltext_arenas`]).
pub(crate) struct Arenas {
    pub of_graph: BTreeMap<GraphId, Vec<FulltextArenaRef>>,
    /// The segments, written before or on the way, that none holds now.
    pub gone: Vec<ContentId>,
}

/// The arenas of each graph, brought from `base` to what `entries` (a
/// window's) and the config make of them.
///
/// A property the config names and `base` does not cover
/// (`IndexRoot.fulltext_properties`) has its texts read from the rows of the
/// index at `base`, so that what search reads can change without the index
/// being built again from every commit.
pub(crate) async fn update_fulltext_arenas(
    content_store: &Arc<dyn ContentStore>,
    base: &IndexRoot,
    config: &FulltextHookConfig,
    entries: &[FulltextEntry],
    strings: &dyn StringLookup,
    languages: &mut LanguageTagDict,
) -> Result<Arenas> {
    let mut merged = Vec::new();
    let mut arenas: BTreeMap<(GraphId, u32, u16), Vec<ContentId>> = BTreeMap::new();
    for graph in &base.graph_arenas {
        for f in &graph.fulltext {
            let arena = arenas.entry((graph.g_id, f.p_id, f.lang_id)).or_default();
            arena.push(f.segment_cid.clone());
        }
    }
    let covered = FulltextHookConfig::of(&base.fulltext_properties);
    let beyond = config.beyond(&covered);
    if !(beyond.is_empty() && entries.is_empty()) {
        // The language of what names none, by its id.
        let en = languages.get_or_insert(Some("en"));
        if !beyond.is_empty() {
            let started = std::time::Instant::now();
            let read = |e| IndexerError::StorageRead(format!("fulltext: the base index: {e}"));
            let store = BinaryIndexStore::load_from_root_v6(content_store.clone(), base, None);
            let store = Arc::new(store.await.map_err(read)?);
            for &p_id in &beyond {
                for g_id in store.graph_ids() {
                    if !config.contains(g_id, p_id) || covered.contains(g_id, p_id) {
                        continue;
                    }
                    arenas.retain(|(g, p, _), _| (*g, *p) != (g_id, p_id));
                    let held = held_texts(&store, g_id, p_id, en).await.map_err(read)?;
                    for (lang_id, texts) in held {
                        let analyzer = analyzer_of(languages, lang_id);
                        let to = content_store.as_ref();
                        let built =
                            add_texts(to, Vec::new(), &texts, &*store, &analyzer, &mut merged);
                        let built = built.await?;
                        arenas.insert((g_id, p_id, lang_id), built);
                    }
                }
            }
            tracing::info!(
                properties = beyond.len(),
                ms = started.elapsed().as_millis() as u64,
                "fulltext: newly configured properties read from the index"
            );
        }
        for (arena, texts) in texts_of(entries, en) {
            let analyzer = analyzer_of(languages, arena.2);
            let segments = arenas.remove(&arena).unwrap_or_default();
            // A segment that cannot be read fails the build, which falls back
            // to a full one: going on without it would lose its texts.
            let added = add_texts(
                content_store.as_ref(),
                segments,
                &texts,
                strings,
                &analyzer,
                &mut merged,
            );
            arenas.insert(arena, added.await?);
        }
    }
    let now: BTreeSet<ContentId> = arenas.values().flatten().cloned().collect();
    let before = base.graph_arenas.iter().flat_map(|graph| &graph.fulltext);
    let gone: BTreeSet<ContentId> = before
        .map(|f| f.segment_cid.clone())
        .chain(merged)
        .collect();
    let mut of_graph: BTreeMap<GraphId, Vec<FulltextArenaRef>> = BTreeMap::new();
    for ((g_id, p_id, lang_id), segments) in arenas.into_iter().filter(|(_, s)| !s.is_empty()) {
        let refs = of_graph.entry(g_id).or_default();
        refs.extend(segments.into_iter().map(|segment_cid| FulltextArenaRef {
            p_id,
            lang_id,
            segment_cid,
        }));
    }
    Ok(Arenas {
        of_graph,
        gone: gone.difference(&now).cloned().collect(),
    })
}

/// The texts `store` holds of `p_id` in `g_id`, by language: those a commit
/// that writes them collects (`FulltextHook::on_op`), every one a string of
/// some datatype.
async fn held_texts(
    store: &Arc<BinaryIndexStore>,
    g_id: GraphId,
    p_id: u32,
    en: u16,
) -> std::io::Result<BTreeMap<u16, BTreeMap<u32, i64>>> {
    let mut texts: BTreeMap<u16, BTreeMap<u32, i64>> = BTreeMap::new();
    let Some(tree) = store.graph_tree(g_id, RunSortOrder::Post) else {
        return Ok(texts);
    };
    let bound = |low: bool| RunRecordV2 {
        s_id: SubjectId(if low { 0 } else { u64::MAX }),
        o_key: if low { 0 } else { u64::MAX },
        p_id,
        t: if low { 0 } else { u32::MAX },
        o_i: if low { 0 } else { LIST_INDEX_NONE },
        o_type: if low { 0 } else { u16::MAX },
        g_id,
    };
    let (least, most) = (bound(true), bound(false));
    let at_once = Arc::new(tokio::sync::Semaphore::new(LEAVES_AT_ONCE));
    store
        .prefetch_leaves_for_range(g_id, RunSortOrder::Post, &least, &most, &at_once)
        .await;
    let mut columns = ColumnSet::EMPTY;
    columns.insert(ColumnId::OType);
    columns.insert(ColumnId::OKey);
    let mut cursor = BinaryCursor::new(
        store.clone(),
        tree.order,
        tree.branch,
        &least,
        &most,
        BinaryFilter {
            g_id: tree.g_filter,
            p_id: Some(p_id),
            ..Default::default()
        },
        ColumnProjection {
            output: columns,
            internal: ColumnSet::EMPTY,
        },
    );
    while let Some(batch) = cursor.next_batch()? {
        for row in 0..batch.row_count {
            let o_type = OType::from_u16(batch.o_type.get_or(row, 0));
            if o_type.is_string_keyed() && o_type != OType::RDF_JSON {
                let lang_id = o_type.lang_id().filter(|id| *id != 0).unwrap_or(en);
                let texts = texts.entry(lang_id).or_default();
                *texts.entry(batch.o_key.get(row) as u32).or_default() += 1;
            }
        }
    }
    Ok(texts)
}

/// Leaves of the base index read side by side.
const LEAVES_AT_ONCE: usize = 16;

/// Trait for looking up string text by string dictionary ID.
///
/// Abstracts over the string dict implementation (disk-backed or in-memory)
/// so the fulltext builder doesn't depend on specific dict internals.
pub(crate) trait StringLookup: Sync {
    fn lookup_string(&self, string_id: u32) -> std::io::Result<Option<String>>;
}

/// Adapter for `StringMergeResult` (full rebuild path).
impl StringLookup for crate::run_index::dict_merge::StringMergeResult {
    fn lookup_string(&self, string_id: u32) -> std::io::Result<Option<String>> {
        let bytes = self.forward_entries.get(string_id as usize);
        Ok(bytes.and_then(|b| String::from_utf8(b.clone()).ok()))
    }
}

/// Adapter for `HashMap<u32, Vec<u8>>` (incremental path — string bytes captured during reconciliation).
impl StringLookup for HashMap<u32, Vec<u8>> {
    fn lookup_string(&self, string_id: u32) -> std::io::Result<Option<String>> {
        let bytes = self.get(&string_id);
        Ok(bytes.and_then(|b| String::from_utf8(b.clone()).ok()))
    }
}

/// The strings of an index already built.
impl StringLookup for BinaryIndexStore {
    fn lookup_string(&self, string_id: u32) -> std::io::Result<Option<String>> {
        self.resolve_string_value(string_id).map(Some)
    }
}

/// Postings held in memory before they are written as a segment.
const SEGMENT_POSTINGS: usize = 4_000_000;

/// The arena of these segments, oldest first, with `texts` added to it: as
/// one segment more, the newest merged ([`segment::merged_from`]) and left in
/// `merged`. All are of one graph, property and language, `analyzer` that
/// language's.
pub(crate) async fn add_texts<C: ContentStore + ?Sized>(
    content_store: &C,
    mut segments: Vec<ContentId>,
    texts: &BTreeMap<u32, i64>,
    string_lookup: &dyn StringLookup,
    analyzer: &Analyzer,
    merged: &mut Vec<ContentId>,
) -> Result<Vec<ContentId>> {
    let mut adding = SegmentBuilder::default();
    for (&string_id, &count) in texts.iter().filter(|(_, count)| **count != 0) {
        let text = string_lookup
            .lookup_string(string_id)
            .map_err(|e| IndexerError::StorageRead(format!("fulltext: string {string_id}: {e}")))?;
        let Some(text) = text else {
            tracing::warn!(string_id, "fulltext: string not found, skipping");
            continue;
        };
        adding.add(string_id, count, &analyzer.analyze_to_term_freqs(&text));
        if adding.postings() >= SEGMENT_POSTINGS {
            let full = std::mem::take(&mut adding).finish();
            push(content_store, &mut segments, full, merged).await?;
        }
    }
    if !adding.is_empty() {
        push(content_store, &mut segments, adding.finish(), merged).await?;
    }
    Ok(segments)
}

/// Write `bytes` as the newest of `segments`, with those it is due to be
/// merged with.
async fn push<C: ContentStore + ?Sized>(
    store: &C,
    segments: &mut Vec<ContentId>,
    bytes: Vec<u8>,
    merged: &mut Vec<ContentId>,
) -> Result<()> {
    let unread = |e: String| IndexerError::StorageRead(format!("fulltext segment: {e}"));
    let mut sizes = Vec::with_capacity(segments.len() + 1);
    for cid in segments.iter() {
        let head = store.get_range(cid, 0..segment::HEADER as u64).await;
        let head = head.map_err(|e| unread(e.to_string()))?;
        sizes.push(segment::stored_len(&head).map_err(|e| unread(e.to_string()))?);
    }
    sizes.push(bytes.len() as u64);
    let due = segments.split_off(segment::merged_from(&sizes));
    let bytes = if due.is_empty() {
        Some(bytes)
    } else {
        let mut merging = Vec::with_capacity(due.len() + 1);
        for cid in &due {
            let held = store.get(cid).await.map_err(|e| unread(e.to_string()))?;
            merging.push(held.into_vec());
        }
        merging.push(bytes);
        let merging = merging.into_iter().map(Segment::held);
        let merging = merging.collect::<std::io::Result<Vec<_>>>();
        merging
            .and_then(|merging| segment::merge(&merging))
            .map_err(|e| unread(e.to_string()))?
    };
    merged.extend(due);
    if let Some(bytes) = bytes {
        let cid = store
            .put(ContentKind::IndexLeaf, &bytes)
            .await
            .map_err(|e| IndexerError::StorageWrite(format!("fulltext CAS write: {e}")))?;
        store.keep_local(&cid, &bytes);
        segments.push(cid);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use fluree_db_binary_index::{FulltextArena, LeafletCache};

    fn english() -> Analyzer {
        Analyzer::english_default()
    }

    #[test]
    fn test_analyze_basic() {
        let freqs = english().analyze_to_term_freqs("The quick brown fox jumps over the lazy dog");
        // "the" and "over" are stopwords
        assert!(!freqs.contains_key("the"));
        assert!(!freqs.contains_key("over"));
        // "quick", "brown", "fox", "jump" (stemmed), "lazi" (stemmed), "dog"
        assert!(freqs.contains_key("quick"));
        assert!(freqs.contains_key("fox"));
        // "jumps" stems to "jump"
        assert!(freqs.contains_key("jump"));
    }

    #[test]
    fn test_analyze_stemming() {
        let freqs = english().analyze_to_term_freqs("indexing indexed indexes");
        // All should stem to "index"
        assert_eq!(freqs.len(), 1);
        assert_eq!(freqs["index"], 3);
    }

    #[test]
    fn test_analyze_empty() {
        let freqs = english().analyze_to_term_freqs("");
        assert!(freqs.is_empty());

        // All stopwords
        let freqs = english().analyze_to_term_freqs("the a an is are was");
        assert!(freqs.is_empty());
    }

    // ========================================================================
    // Incremental arena builder tests
    // ========================================================================

    fn make_string_map(entries: &[(u32, &str)]) -> HashMap<u32, Vec<u8>> {
        entries
            .iter()
            .map(|&(id, s)| (id, s.as_bytes().to_vec()))
            .collect()
    }

    fn make_entry(
        g_id: fluree_db_core::GraphId,
        p_id: u32,
        string_id: u32,
        t: i64,
        is_assert: bool,
    ) -> FulltextEntry {
        FulltextEntry {
            g_id,
            p_id,
            string_id,
            lang_id: 0,
            source: crate::fulltext_hook::FulltextSource::DatatypeFulltext,
            t,
            is_assert,
        }
    }

    /// The texts of these entries, all of one arena.
    fn counted(entries: &[FulltextEntry]) -> BTreeMap<u32, i64> {
        texts_of(entries, 1).into_values().next().unwrap()
    }

    /// The arena of these segments, read back.
    async fn arena(store: &Arc<dyn ContentStore>, segments: &[ContentId]) -> FulltextArena {
        let cache = Arc::new(LeafletCache::with_max_mb(8));
        let mut open = Vec::new();
        for cid in segments {
            let segment = Segment::open(store.clone(), cid, cache.clone()).await;
            open.push((cid.clone(), Arc::new(segment.unwrap())));
        }
        FulltextArena::new(open)
    }

    /// An arena added to, build by build, reads as the one built at once:
    /// texts new, held by more facts, by fewer, and by none.
    #[tokio::test]
    async fn an_arena_added_to_is_the_one_built_at_once() {
        let store: Arc<dyn ContentStore> = Arc::new(fluree_db_core::MemoryContentStore::new());
        let texts: Vec<(u32, String)> = (0..600u32)
            .map(|n| (n, format!("place{} harbor{} town", n % 7, n % 100)))
            .collect();
        let texts: Vec<(u32, &str)> = texts.iter().map(|(n, t)| (*n, t.as_str())).collect();
        let strings = make_string_map(&texts);
        let (mut added, mut all) = (Vec::new(), Vec::new());
        for build in 0..30u32 {
            let mut entries: Vec<_> = (0..20)
                .map(|n| make_entry(0, 1, build * 20 + n, 1, true))
                .collect();
            if build > 0 {
                entries.push(make_entry(0, 1, (build - 1) * 20, 2, false));
                entries.push(make_entry(0, 1, (build - 1) * 20 + 1, 2, true));
            }
            let of = counted(&entries);
            let built = add_texts(
                store.as_ref(),
                added,
                &of,
                &strings,
                &english(),
                &mut Vec::new(),
            )
            .await;
            added = built.unwrap();
            all.extend(entries);
        }
        assert!(added.len() > 1 && added.len() < 8, "{}", added.len());
        let of = counted(&all);
        let once = add_texts(
            store.as_ref(),
            Vec::new(),
            &of,
            &strings,
            &english(),
            &mut Vec::new(),
        )
        .await;
        let (added, once) = (
            arena(&store, &added).await,
            arena(&store, &once.unwrap()).await,
        );
        assert_eq!((added.facts(), added.words()), (once.facts(), once.words()));
        assert_eq!(added.facts(), 600);
        let words = |arena: &fluree_db_binary_index::FulltextArena| -> Vec<(String, i64)> {
            let all = arena.begun("", usize::MAX).unwrap();
            all.into_iter()
                .map(|(word, term)| (word, term.df))
                .collect()
        };
        assert_eq!(words(&added), words(&once));
        for text in ["place3", "harbor41", "town"] {
            let (a, b) = (added.term(text).unwrap(), once.term(text).unwrap());
            assert_eq!(a.df, b.df, "{text}");
            for id in (0..600).filter(|id| id % 20 != 0) {
                assert_eq!(
                    a.posting(id).unwrap(),
                    b.posting(id).unwrap(),
                    "{text} {id}"
                );
            }
        }
    }

    /// What a build adds to an arena costs what it adds: the segments before
    /// it stay as they are.
    #[tokio::test]
    async fn a_large_segment_stays_as_a_small_one_is_added() {
        let store: Arc<dyn ContentStore> = Arc::new(fluree_db_core::MemoryContentStore::new());
        let texts: Vec<(u32, String)> = (0..200).map(|n| (n, format!("harbor{n}"))).collect();
        let mut texts: Vec<(u32, &str)> = texts.iter().map(|(n, t)| (*n, t.as_str())).collect();
        texts.push((900, "ferry"));
        let strings = make_string_map(&texts);
        let entries: Vec<_> = (0..200).map(|n| make_entry(0, 1, n, 1, true)).collect();
        let of = counted(&entries);
        let first = add_texts(
            store.as_ref(),
            Vec::new(),
            &of,
            &strings,
            &english(),
            &mut Vec::new(),
        )
        .await;
        let first = first.unwrap();
        let mut merged = Vec::new();
        let entry = make_entry(0, 1, 900, 2, true);
        let second = add_texts(
            store.as_ref(),
            first.clone(),
            &counted(&[entry]),
            &strings,
            &english(),
            &mut merged,
        )
        .await;
        let second = second.unwrap();
        assert_eq!((second.len(), merged.len()), (2, 0));
        assert_eq!(second[0], first[0]);
        // A text taken away again, merged with where it was added, leaves nothing.
        let gone = make_entry(0, 1, 900, 3, false);
        let third = add_texts(
            store.as_ref(),
            second,
            &counted(&[gone]),
            &strings,
            &english(),
            &mut merged,
        )
        .await;
        let third = third.unwrap();
        assert_eq!((third, merged.len()), (first, 1));
    }
}
