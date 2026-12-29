//! Fulltext arena building: the words of each property's texts.
//!
//! Groups fulltext entries by `(g_id, p_id, lang_id)`, and writes each
//! group's words, by its language's analyzer, as segments of that arena.
//!
//! Text analysis uses the shared pipeline from `fluree_db_binary_index::analyzer`
//! to ensure scoring consistency between index-time and query-time.

use fluree_db_binary_index::analyzer::{Analyzer, Language};
use fluree_db_binary_index::arena::segment::{self, Segment, SegmentBuilder};
use fluree_db_binary_index::FulltextArenaRef;
use fluree_db_core::{ContentId, ContentKind, ContentStore, GraphId};
use std::collections::{BTreeMap, HashMap};

use crate::error::{IndexerError, Result};
use crate::fulltext_hook::{FulltextEntry, FulltextSource};
use crate::run_index::resolve::global_dict::LanguageTagDict;

// ============================================================================
// Build + upload pipeline
// ============================================================================

/// Build fulltext arenas from collected entries and upload to CAS.
///
/// Groups entries by `(g_id, p_id, bucket_lang_id)`, and builds one arena per
/// group by its language's analyzer.
///
/// Bucket assignment:
/// - `FulltextSource::DatatypeFulltext` → English bucket, keyed by the
///   dict-assigned `lang_id` for `"en"` (inserted on demand).
/// - `FulltextSource::Configured` with `entry.lang_id != 0` → the row's tag.
/// - `FulltextSource::Configured` with `entry.lang_id == 0` (untagged) →
///   English bucket (fallback until per-config `default_language` is wired
///   through to the indexing pipeline).
///
/// Returns per-graph fulltext arena refs for inclusion in `IndexRoot`.
pub(crate) async fn build_and_upload_fulltext_arenas<C: ContentStore + ?Sized>(
    entries: &[FulltextEntry],
    string_dict: &dyn StringLookup,
    languages: &mut LanguageTagDict,
    _ledger_id: &str,
    content_store: &C,
) -> Result<Vec<(GraphId, Vec<FulltextArenaRef>)>> {
    if entries.is_empty() {
        return Ok(Vec::new());
    }

    // Resolve/insert `"en"` to get the English bucket's stable lang_id.
    let en_lang_id = languages.get_or_insert(Some("en"));

    // Group entries by (g_id, p_id, bucket_lang_id), mirroring the incremental
    // path's routing rules.
    let mut grouped: BTreeMap<(GraphId, u32, u16), Vec<&FulltextEntry>> = BTreeMap::new();
    for entry in entries {
        let bucket_lang_id = match entry.source {
            FulltextSource::DatatypeFulltext => en_lang_id,
            FulltextSource::Configured => {
                if entry.lang_id != 0 {
                    entry.lang_id
                } else {
                    en_lang_id
                }
            }
        };
        grouped
            .entry((entry.g_id, entry.p_id, bucket_lang_id))
            .or_default()
            .push(entry);
    }

    let mut per_graph: BTreeMap<GraphId, Vec<FulltextArenaRef>> = BTreeMap::new();

    for ((g_id, p_id, lang_id), group_entries) in grouped {
        // The bucket's analyzer, by its BCP-47 tag; a missing one is English,
        // as the query side has it for untagged values.
        let tag = languages.resolve(lang_id).unwrap_or("en");
        let analyzer = Analyzer::for_language(Language::from_bcp47(tag));
        let built = add_texts(
            content_store,
            Vec::new(),
            &group_entries,
            string_dict,
            &analyzer,
        )
        .await?;
        tracing::info!(
            g_id,
            p_id,
            lang_id,
            segments = built.segments.len(),
            "fulltext arena built for (graph, predicate, language)"
        );
        let refs = built
            .segments
            .into_iter()
            .map(|segment_cid| FulltextArenaRef {
                p_id,
                lang_id,
                segment_cid,
            });
        let held = per_graph.entry(g_id).or_default();
        held.extend(refs);
        if held.is_empty() {
            per_graph.remove(&g_id);
        }
    }

    Ok(per_graph.into_iter().collect())
}

/// Trait for looking up string text by string dictionary ID.
///
/// Abstracts over the string dict implementation (disk-backed or in-memory)
/// so the fulltext builder doesn't depend on specific dict internals.
pub(crate) trait StringLookup: Sync {
    fn lookup_string(&self, string_id: u32) -> Option<String>;
}

/// Adapter for `StringMergeResult` (full rebuild path).
impl StringLookup for crate::run_index::dict_merge::StringMergeResult {
    fn lookup_string(&self, string_id: u32) -> Option<String> {
        self.forward_entries
            .get(string_id as usize)
            .and_then(|bytes| std::str::from_utf8(bytes).ok())
            .map(std::string::ToString::to_string)
    }
}

/// Adapter for `HashMap<u32, Vec<u8>>` (incremental path — string bytes captured during reconciliation).
impl StringLookup for HashMap<u32, Vec<u8>> {
    fn lookup_string(&self, string_id: u32) -> Option<String> {
        self.get(&string_id)
            .and_then(|bytes| std::str::from_utf8(bytes).ok())
            .map(std::string::ToString::to_string)
    }
}

/// Postings held in memory before they are written as a segment.
const SEGMENT_POSTINGS: usize = 4_000_000;

/// An arena's segments once texts are added to it.
pub(crate) struct Added {
    /// Oldest first.
    pub segments: Vec<ContentId>,
    /// Those held before that were merged into others.
    pub merged: Vec<ContentId>,
}

/// Add what `entries` assert and retract to the arena of these segments: as
/// one of its own, the newest merged ([`segment::merged_from`]). All are of
/// one graph, property and language, `analyzer` that language's.
pub(crate) async fn add_texts<C: ContentStore + ?Sized>(
    content_store: &C,
    segments: Vec<ContentId>,
    entries: &[&FulltextEntry],
    string_lookup: &dyn StringLookup,
    analyzer: &Analyzer,
) -> Result<Added> {
    // How many more facts hold each text, or fewer.
    let mut counts: BTreeMap<u32, i64> = BTreeMap::new();
    for entry in entries.iter().filter(|e| e.string_id != u32::MAX) {
        *counts.entry(entry.string_id).or_default() += if entry.is_assert { 1 } else { -1 };
    }
    let mut arena = Added {
        segments,
        merged: Vec::new(),
    };
    let mut texts = SegmentBuilder::default();
    for (string_id, count) in counts.into_iter().filter(|(_, count)| *count != 0) {
        let Some(text) = string_lookup.lookup_string(string_id) else {
            tracing::warn!(string_id, "fulltext: string not found, skipping");
            continue;
        };
        texts.add(string_id, count, &analyzer.analyze_to_term_freqs(&text));
        if texts.postings() >= SEGMENT_POSTINGS {
            arena
                .push(content_store, std::mem::take(&mut texts).finish())
                .await?;
        }
    }
    if !texts.is_empty() {
        arena.push(content_store, texts.finish()).await?;
    }
    Ok(arena)
}

impl Added {
    /// Write `bytes` as the newest segment, with those it is due to be merged
    /// with.
    async fn push<C: ContentStore + ?Sized>(&mut self, store: &C, bytes: Vec<u8>) -> Result<()> {
        let unread = |e: String| IndexerError::StorageRead(format!("fulltext segment: {e}"));
        let mut sizes = Vec::with_capacity(self.segments.len() + 1);
        for cid in &self.segments {
            let head = store.get_range(cid, 0..segment::HEADER as u64).await;
            let head = head.map_err(|e| unread(e.to_string()))?;
            sizes.push(segment::stored_len(&head).map_err(|e| unread(e.to_string()))?);
        }
        sizes.push(bytes.len() as u64);
        let due = self.segments.split_off(segment::merged_from(&sizes));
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
        self.merged.extend(due);
        if let Some(bytes) = bytes {
            let cid = store
                .put(ContentKind::IndexLeaf, &bytes)
                .await
                .map_err(|e| IndexerError::StorageWrite(format!("fulltext CAS write: {e}")))?;
            store.keep_local(&cid, &bytes);
            self.segments.push(cid);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fluree_db_binary_index::{FulltextArena, LeafletCache};
    use std::sync::Arc;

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
            let of: Vec<&FulltextEntry> = entries.iter().collect();
            let built = add_texts(store.as_ref(), added, &of, &strings, &english()).await;
            added = built.unwrap().segments;
            all.extend(entries);
        }
        assert!(added.len() > 1 && added.len() < 8, "{}", added.len());
        let of: Vec<&FulltextEntry> = all.iter().collect();
        let once = add_texts(store.as_ref(), Vec::new(), &of, &strings, &english()).await;
        let (added, once) = (
            arena(&store, &added).await,
            arena(&store, &once.unwrap().segments).await,
        );
        assert_eq!((added.facts(), added.words()), (once.facts(), once.words()));
        assert_eq!(added.facts(), 600);
        assert_eq!(
            added.with_prefix("").unwrap(),
            once.with_prefix("").unwrap()
        );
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
        let of: Vec<&FulltextEntry> = entries.iter().collect();
        let first = add_texts(store.as_ref(), Vec::new(), &of, &strings, &english()).await;
        let first = first.unwrap().segments;
        let entry = make_entry(0, 1, 900, 2, true);
        let second = add_texts(
            store.as_ref(),
            first.clone(),
            &[&entry],
            &strings,
            &english(),
        )
        .await;
        let second = second.unwrap();
        assert_eq!((second.segments.len(), second.merged.len()), (2, 0));
        assert_eq!(second.segments[0], first[0]);
        // A text taken away again, merged with where it was added, leaves nothing.
        let gone = make_entry(0, 1, 900, 3, false);
        let third = add_texts(
            store.as_ref(),
            second.segments,
            &[&gone],
            &strings,
            &english(),
        )
        .await;
        let third = third.unwrap();
        assert_eq!((third.segments.len(), third.merged.len()), (1, 1));
        assert_eq!(third.segments, first);
    }
}
