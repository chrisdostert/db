//! The words of what novelty holds: an inverted index of each predicate's
//! texts no index build has read yet, so that a full-text search reads the
//! texts its words are in and not every one written since the last build.
//!
//! Built as Lucene builds one, from immutable [`Segment`]s: a commit's texts
//! make one, and segments of a size merge, so a commit costs what it wrote
//! and a search looks a word up in a few. What a predicate's texts changed is
//! read off its resolved ops ([`novelty_of`]), which a commit that wrote none
//! of the predicate leaves as they are.
//!
//! Each kind of text ([`Of`]) has words of its own, as an arena has: its
//! language's tag, whatever analyzes it, so what a text weighs is the same
//! before an index build and after.

use std::collections::HashMap;
use std::hash::{BuildHasher, Hash};
use std::sync::{Arc, LazyLock, Mutex};

use fluree_db_binary_index::analyzer::Language;
use fluree_db_binary_index::format::column_block::ColumnId;
use fluree_db_binary_index::format::run_record::{RunSortOrder, LIST_INDEX_NONE};
use fluree_db_binary_index::format::run_record_v2::RunRecordV2;
use fluree_db_binary_index::read::types::{resolve_overlay_ops, sort_overlay_ops, OverlayOp};
use fluree_db_binary_index::{BinaryFilter, BinaryIndexStore, ColumnProjection, ColumnSet};
use fluree_db_core::memory;
use fluree_db_core::o_type::OType;
use fluree_db_core::subject_id::SubjectId;
use fluree_db_core::{Flake, FlakeValue, GraphId, Sid};
use indexmap::IndexSet;
use rustc_hash::FxHashMap;

use crate::binary_scan::{resolve_string_v3, resolve_subject_v3, sort_order_to_index_type};
use crate::context::ExecutionContext;
use crate::error::{QueryError, Result};
use crate::eval::fulltext::analyzed;
use crate::fast_path_common::{
    build_range_cursor, predicate_walk_bounds, translate_predicate_overlay, SharedOverlayOps,
    TranslatedOverlay,
};

/// A kind of text: one that names its language (by its tag), a
/// plain string or an `@fulltext` value.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Of {
    Tagged(Arc<str>),
    Plain,
    FullText,
}

impl Of {
    fn language(&self) -> Language {
        match self {
            Of::Tagged(tag) => Language::from_bcp47(tag),
            Of::Plain | Of::FullText => Language::English,
        }
    }
}

/// A text a word is in: its string, how often, and of how many words.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Posting {
    pub(crate) string_id: u32,
    pub(crate) tf: u32,
    pub(crate) doc_len: u32,
}

/// A word: how many more facts hold it than the index counts, and its texts.
#[derive(Clone, Debug, Default)]
struct Word {
    df: i64,
    texts: Vec<Posting>,
}

/// Words of some texts, sorted.
#[derive(Debug, Default)]
struct Segment {
    words: Vec<(Arc<str>, Word)>,
    postings: usize,
}

impl Segment {
    fn of(words: Vec<(Arc<str>, Word)>) -> Self {
        let postings = words.iter().map(|(_, w)| w.texts.len()).sum();
        Self { words, postings }
    }

    /// The words of both, a text either holds held once.
    fn merged(&self, other: &Self) -> Self {
        let mut words = Vec::with_capacity(self.words.len() + other.words.len());
        let (mut a, mut b) = (self.words.iter().peekable(), other.words.iter().peekable());
        loop {
            let order = match (a.peek(), b.peek()) {
                (Some((x, _)), Some((y, _))) => x.cmp(y),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => break,
            };
            let first = if order.is_le() { a.next() } else { b.next() };
            let Some((term, word)) = first else { break };
            let mut word = word.clone();
            if order.is_eq() {
                if let Some((_, more)) = b.next() {
                    word.df += more.df;
                    word.texts.extend_from_slice(&more.texts);
                    word.texts.sort_unstable();
                    word.texts.dedup();
                }
            }
            words.push((Arc::clone(term), word));
        }
        Self::of(words)
    }

    fn word(&self, term: &str) -> Option<&Word> {
        let at = self.words.binary_search_by(|(t, _)| (**t).cmp(term)).ok()?;
        Some(&self.words[at].1)
    }
}

/// A string novelty writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Written {
    string_id: u32,
    /// The facts written of it, and when the last was: another write of it
    /// changes one or the other.
    facts: u32,
    t: u32,
    /// How many more facts hold it than the index counts.
    change: i64,
}

/// The words of one kind of a predicate's texts, and what novelty changes of
/// the counts an arena of it keeps.
#[derive(Clone, Debug, Default)]
pub(crate) struct Words {
    /// Each string novelty writes, sorted.
    strings: Arc<[Written]>,
    /// Largest first.
    segments: Vec<Arc<Segment>>,
    /// The change in the number of facts.
    n: i64,
    /// The change in the sum of their texts' lengths.
    sum_dl: i64,
}

impl Words {
    /// These words once novelty writes `strings`, of which `change` says
    /// what the one at a place changes ([`Written::change`]), asked of those
    /// written since, and `text` what one is.
    fn with(
        &self,
        mut strings: Vec<Written>,
        language: Language,
        mut change: impl FnMut(usize) -> Result<i64>,
        mut text: impl FnMut(u32) -> Result<String>,
    ) -> Result<Self> {
        let mut changed: Vec<(u32, i64)> = Vec::new();
        let gone = |had: &Written| (had.string_id, -had.change);
        let mut had = self.strings.iter().peekable();
        for (at, new) in strings.iter_mut().enumerate() {
            while let Some(had) = had.next_if(|h| h.string_id < new.string_id) {
                changed.push(gone(had));
            }
            let had = had.next_if(|h| h.string_id == new.string_id);
            if let Some(had) = had.filter(|h| (h.facts, h.t) == (new.facts, new.t)) {
                new.change = had.change;
                continue;
            }
            new.change = change(at)?;
            changed.push((new.string_id, new.change - had.map_or(0, |h| h.change)));
        }
        changed.extend(had.map(gone));

        let mut next = Self {
            strings: strings.into(),
            ..self.clone()
        };
        let mut words: HashMap<Arc<str>, Word> = HashMap::new();
        for (string_id, change) in changed {
            let doc = analyzed(language, &text(string_id)?);
            next.n += change;
            next.sum_dl += change * i64::from(doc.doc_len);
            for (term, tf) in &doc.term_freqs {
                let posting = Posting {
                    string_id,
                    tf: *tf,
                    doc_len: doc.doc_len,
                };
                if !words.contains_key(term.as_str()) {
                    words.insert(Arc::from(term.as_str()), Word::default());
                }
                if let Some(word) = words.get_mut(term.as_str()) {
                    word.df += change;
                    word.texts.push(posting);
                }
            }
        }
        if words.is_empty() {
            return Ok(next);
        }
        let mut words: Vec<_> = words.into_iter().collect();
        words.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let mut last = Arc::new(Segment::of(words));
        // Each is more than twice the next: a posting is merged as often as
        // the whole has doubled, and a word is looked up in as few.
        while let Some(before) = next.segments.pop_if(|s| s.postings <= 2 * last.postings) {
            last = Arc::new(before.merged(&last));
        }
        next.segments.push(last);
        Ok(next)
    }

    /// Whether what novelty writes of `new`'s string was read already.
    fn holds(&self, new: &Written) -> bool {
        let at = self
            .strings
            .binary_search_by_key(&new.string_id, |w| w.string_id);
        at.is_ok_and(|at| (self.strings[at].facts, self.strings[at].t) == (new.facts, new.t))
    }

    /// The texts that hold `term`; one may be given twice.
    pub(crate) fn texts<'a>(&'a self, term: &'a str) -> impl Iterator<Item = &'a Posting> + 'a {
        self.segments
            .iter()
            .filter_map(move |s| s.word(term))
            .flat_map(|w| &w.texts)
    }

    fn bytes(&self) -> usize {
        let words = |s: &Arc<Segment>| {
            let of_words: usize = s.words.iter().map(|(t, _)| t.len() + 72).sum();
            of_words + s.postings * std::mem::size_of::<Posting>()
        };
        std::mem::size_of_val(&*self.strings) + self.segments.iter().map(words).sum::<usize>()
    }
}

/// What novelty changes of a search's corpus: the words of each kind of text
/// one arena scores.
#[derive(Default)]
pub(crate) struct Novel<'a>(pub(crate) Vec<&'a Words>);

impl Novel<'_> {
    pub(crate) fn n(&self) -> i64 {
        self.0.iter().map(|w| w.n).sum()
    }

    pub(crate) fn sum_dl(&self) -> i64 {
        self.0.iter().map(|w| w.sum_dl).sum()
    }

    pub(crate) fn df(&self, term: &str) -> i64 {
        let segments = self.0.iter().flat_map(|w| &w.segments);
        segments.filter_map(|s| s.word(term)).map(|w| w.df).sum()
    }

    /// The words that begin with `prefix`, each with its [`Self::df`].
    pub(crate) fn with_prefix(&self, prefix: &str) -> HashMap<&str, i64> {
        let mut found = HashMap::new();
        for segment in self.0.iter().flat_map(|w| &w.segments) {
            let from = segment.words.partition_point(|(t, _)| **t < *prefix);
            let words = segment.words[from..].iter();
            for (term, word) in words.take_while(|(t, _)| t.starts_with(prefix)) {
                *found.entry(&**term).or_insert(0) += word.df;
            }
        }
        found
    }
}

/// What novelty holds of a predicate: its ops, and the words of its texts.
#[derive(Default)]
pub(crate) struct NovelWords {
    of: FxHashMap<Of, Words>,
    novelty: Novelty,
    to_t: i64,
    /// How far on the dictionary was they were read through.
    dictionary: [usize; 3],
}

impl NovelWords {
    /// The predicate's ops, sorted by type, then string.
    pub(crate) fn ops(&self) -> &SharedOverlayOps {
        &self.novelty.ops
    }

    /// The languages those are in, by the ids they give them.
    pub(crate) fn languages<'a>(&self, store: &'a Arc<BinaryIndexStore>) -> Languages<'a> {
        Languages {
            store,
            novel: self.novelty.languages.clone(),
        }
    }

    /// What novelty changes of the arena of `tag`'s texts: a string without
    /// a tag, and an `@fulltext` value, is in English's.
    pub(crate) fn of_arena(&self, tag: &str) -> Novel<'_> {
        let english = tag.eq_ignore_ascii_case("en");
        let scored = |of: &Of| match of {
            Of::Tagged(t) => t.eq_ignore_ascii_case(tag),
            Of::Plain | Of::FullText => english,
        };
        let of = self.of.iter().filter(|(of, _)| scored(of));
        Novel(of.map(|(_, words)| words).collect())
    }

    /// The words of the texts of `o_type`, `tag` their language's.
    pub(crate) fn of_type(&self, o_type: u16, tag: &str) -> Option<&Words> {
        self.of.get(&kind(o_type, || Some(Arc::from(tag)))?)
    }
}

/// The kind of text an object of `o_type` is, `tag` its language's; none for
/// what is no text.
fn kind(o_type: u16, tag: impl FnOnce() -> Option<Arc<str>>) -> Option<Of> {
    let typed = OType::from_u16(o_type);
    if typed.is_lang_string() {
        Some(Of::Tagged(tag()?))
    } else if typed == OType::XSD_STRING {
        Some(Of::Plain)
    } else if typed == OType::FULLTEXT {
        Some(Of::FullText)
    } else {
        None
    }
}

/// A predicate's words, by the store its string ids are of.
type Key = (u64, GraphId, Sid);

/// Words read, and the novelty they were last asked of: its content's
/// version, up to a commit.
#[derive(Clone)]
struct Kept {
    at: Option<(u64, i64)>,
    words: Arc<NovelWords>,
}

/// What it drops is read again from every text by the next search, so it may
/// hold more than novelty is let grow.
static WORDS: LazyLock<Arc<memory::Kept<Key, Kept>>> = LazyLock::new(|| {
    memory::Kept::one_in(16, |_, Kept { words, .. }| {
        let ops = std::mem::size_of_val(&**words.ops());
        ops + words.of.values().map(Words::bytes).sum::<usize>()
    })
});

/// Searches at once read what a commit wrote once: each holds its
/// predicate's lock as it does.
static READING: [Mutex<()>; 64] = [const { Mutex::new(()) }; 64];

/// Drop every word kept across queries.
pub(crate) fn clear_novel_words() {
    WORDS.clear();
}

/// What novelty holds of `pred_sid`, and the words of it. None when the
/// pipeline must answer.
///
/// Read once for what novelty holds: a search asks for each predicate, and a
/// row by row one for each language of each.
pub(crate) fn novel_words(
    ctx: &ExecutionContext<'_>,
    store: &Arc<BinaryIndexStore>,
    g_id: GraphId,
    pred_sid: &Sid,
) -> Result<Option<Arc<NovelWords>>> {
    let dicts = ctx.dict_novelty();
    // A layered dictionary's own ids are its view's.
    if dicts.is_some_and(|d| d.parent().is_some()) {
        let novelty = novelty_of(ctx, store, g_id, pred_sid, None)?;
        let words = novelty.map(|n| read(ctx, store, pred_sid, g_id, &NovelWords::default(), n));
        return Ok(words.transpose()?.map(Arc::new));
    }
    let version = ctx.overlay().content_version();
    let at = version.map(|version| (version, ctx.to_t));
    let key = (store.store_id(), g_id, pred_sid.clone());
    let asked = |kept: &Kept| at.is_some() && kept.at == at;
    if let Some(kept) = WORDS.get(&key).filter(asked) {
        return Ok(Some(kept.words));
    }
    let slot = rustc_hash::FxBuildHasher.hash_one(&key) as usize % READING.len();
    let _reading = READING[slot]
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let kept = WORDS.get(&key);
    if let Some(kept) = kept.as_ref().filter(|k| asked(k)) {
        return Ok(Some(Arc::clone(&kept.words)));
    }
    let frontier = dicts.map_or([0; 3], |d| d.frontier());
    let base = kept
        .map(|k| k.words)
        .filter(|k| k.dictionary.iter().zip(frontier).all(|(&k, d)| k <= d));
    let had = base.as_ref().map(|base| &base.novelty);
    let Some(novelty) = novelty_of(ctx, store, g_id, pred_sid, had)? else {
        return Ok(None);
    };
    let newest = base.as_ref().is_none_or(|base| base.to_t <= ctx.to_t);
    let words = match &base {
        Some(base) if Arc::ptr_eq(&base.novelty.ops, &novelty.ops) => Arc::clone(base),
        _ => {
            let none = NovelWords::default();
            let base = base.as_deref().unwrap_or(&none);
            let mut words = read(ctx, store, pred_sid, g_id, base, novelty)?;
            words.dictionary = frontier;
            Arc::new(words)
        }
    };
    if newest {
        let words = Arc::clone(&words);
        WORDS.put(key, Kept { at, words });
    }
    Ok(Some(words))
}

/// `base` once `novelty` is what novelty holds of `pred_sid`.
fn read(
    ctx: &ExecutionContext<'_>,
    store: &Arc<BinaryIndexStore>,
    pred_sid: &Sid,
    g_id: GraphId,
    base: &NovelWords,
    novelty: Novelty,
) -> Result<NovelWords> {
    let languages = Languages {
        store,
        novel: novelty.languages.clone(),
    };
    let ops = Arc::clone(&novelty.ops);
    let p_id = store.sid_to_p_id(pred_sid);
    // Sorted by type, then string.
    let mut written: FxHashMap<Of, Vec<(Written, &[OverlayOp])>> =
        base.of.keys().map(|of| (of.clone(), Vec::new())).collect();
    for of_type in ops.chunk_by(|a, b| a.o_type == b.o_type) {
        let o_type = of_type[0].o_type;
        let tag = || languages.tag(OType::from_u16(o_type).lang_id()?);
        let Some(of) = kind(o_type, tag) else {
            continue;
        };
        let of_kind = written.entry(of).or_default();
        for facts in of_type.chunk_by(|a, b| a.o_key == b.o_key) {
            let written = Written {
                string_id: u32::try_from(facts[0].o_key)
                    .map_err(|_| QueryError::Internal("fulltext: string id".into()))?,
                facts: facts.len() as u32,
                t: facts.iter().map(|op| op.t as u32).max().unwrap_or(0),
                change: 0,
            };
            of_kind.push((written, facts));
        }
    }
    let none = Words::default();
    // Of an indexed string not read before, the text is what novelty wrote,
    // and the index is asked which of those facts it holds.
    let unread: Vec<&[OverlayOp]> = written
        .iter()
        .flat_map(|(of, written)| {
            let had = base.of.get(of).unwrap_or(&none);
            written
                .iter()
                .filter(|(new, facts)| !had.holds(new) && !novel(ctx, facts[0].o_key))
        })
        .map(|(_, facts)| *facts)
        .collect();
    let since = if base.to_t <= ctx.to_t { base.to_t } else { 0 };
    let texts = written_texts(ctx, store, g_id, pred_sid, &unread, since)?;
    if let Some(p_id) = p_id {
        let ranges = unread
            .iter()
            .filter_map(|facts| indexable(ctx, g_id, p_id, facts));
        store.fetch_ahead(g_id, RunSortOrder::Post, ranges);
    }
    let of = written
        .into_iter()
        .map(|(of, written)| {
            let had = base.of.get(&of).unwrap_or(&none);
            let (strings, facts): (Vec<_>, Vec<_>) = written.into_iter().unzip();
            // What novelty holds of them now, less what the index did: none,
            // of a string novelty was the first to write.
            let change = |at: usize| {
                let facts: &[OverlayOp] = facts[at];
                let asserted = facts.iter().filter(|op| op.op).count();
                let indexed = match p_id {
                    Some(p_id) if !novel(ctx, facts[0].o_key) => {
                        match indexable(ctx, g_id, p_id, facts) {
                            Some((least, most)) => facts_between(ctx, store, &least, &most)?
                                .into_iter()
                                .filter(|&(s_id, o_i)| writes(facts, s_id, o_i))
                                .count(),
                            None => 0,
                        }
                    }
                    _ => 0,
                };
                Ok(asserted as i64 - indexed as i64)
            };
            let text = |id: u32| match texts.get(&id) {
                Some(text) => Ok(text.clone()),
                None => string_text(ctx, store, id.into()),
            };
            let words = had.with(strings, of.language(), change, text)?;
            Ok((of, words))
        })
        .collect::<Result<_>>()?;
    Ok(NovelWords {
        of,
        novelty,
        to_t: ctx.to_t,
        dictionary: [0; 3],
    })
}

/// The texts of the indexed strings `facts` are of, by id, out of what
/// novelty wrote of `pred_sid` after `since`: in memory, where the index's
/// dictionary keeps each in one of many files.
fn written_texts(
    ctx: &ExecutionContext<'_>,
    store: &Arc<BinaryIndexStore>,
    g_id: GraphId,
    pred_sid: &Sid,
    facts: &[&[OverlayOp]],
    since: i64,
) -> Result<FxHashMap<u32, String>> {
    if facts.is_empty() {
        return Ok(FxHashMap::default());
    }
    let dicts = ctx.dict_novelty();
    let (first, last) = predicate_walk_bounds(pred_sid);
    let mut texts: Vec<String> = Vec::new();
    let mut written = |flake: &Flake| {
        let FlakeValue::String(text) = &flake.o else {
            return;
        };
        if flake.t > since
            && flake.t <= ctx.to_t
            && flake.p == *pred_sid
            && texts.last() != Some(text)
            && dicts.is_none_or(|d| d.strings.find_string(text).is_none())
        {
            texts.push(text.clone());
        }
    };
    let index = sort_order_to_index_type(RunSortOrder::Post);
    let segments = ctx.overlay().overlay_segments(g_id);
    for (at, segment) in segments.iter().enumerate() {
        if segment.max_t > since {
            ctx.overlay().for_each_overlay_segment_range_flake(
                g_id,
                segment.seg_id,
                at,
                index,
                &first,
                &last,
                &mut written,
            );
        }
    }
    let asked: Vec<&str> = texts.iter().map(String::as_str).collect();
    let ids = store
        .find_string_ids(&asked)
        .map_err(|e| QueryError::from_io("find_string_ids", e))?;
    let texts = ids.into_iter().zip(texts);
    Ok(texts.filter_map(|(id, text)| Some((id?, text))).collect())
}

/// The text of string `string_id`, from novelty's dictionary or the index's.
pub(crate) fn string_text(
    ctx: &ExecutionContext<'_>,
    store: &Arc<BinaryIndexStore>,
    string_id: u64,
) -> Result<String> {
    let id =
        u32::try_from(string_id).map_err(|_| QueryError::Internal("fulltext: string id".into()))?;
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

/// The languages of a predicate's strings, by id: the index's, and past them
/// those only novelty holds, each given an id for its words alone.
pub(crate) struct Languages<'a> {
    store: &'a Arc<BinaryIndexStore>,
    novel: IndexSet<Arc<str>>,
}

impl Languages<'_> {
    pub(crate) fn id(&self, tag: &str) -> Option<u16> {
        self.store.resolve_lang_id(tag).or_else(|| {
            let at = self.novel.get_index_of(tag)?;
            self.novel_id(at)
        })
    }

    fn novel_id(&self, at: usize) -> Option<u16> {
        u16::try_from(at + 1 + usize::from(self.store.language_tag_count()))
            .ok()
            .filter(|id| *id <= OType::MAX_PAYLOAD)
    }

    /// [`Self::id`], given one now if it has none; none when no id is left.
    pub(crate) fn id_or_new(&mut self, tag: &str) -> Option<u16> {
        self.id(tag).or_else(|| {
            let id = self.novel_id(self.novel.len())?;
            self.novel.insert(Arc::from(tag));
            Some(id)
        })
    }

    pub(crate) fn novel_tag(&self, lang_id: u16) -> Option<&Arc<str>> {
        let at = usize::from(lang_id).checked_sub(1 + usize::from(self.store.language_tag_count()));
        self.novel.get_index(at?)
    }

    pub(crate) fn tag(&self, lang_id: u16) -> Option<Arc<str>> {
        match self.novel_tag(lang_id) {
            Some(tag) => Some(Arc::clone(tag)),
            None => self.store.resolve_language_tag(lang_id).map(Arc::from),
        }
    }
}

/// What novelty holds of a predicate: its ops, sorted by type, then string,
/// those of a string in a language only novelty holds under the id
/// `languages`, past the index's, give it.
#[derive(Clone, Default)]
struct Novelty {
    ops: SharedOverlayOps,
    languages: IndexSet<Arc<str>>,
    /// What they were made of.
    of: Option<TranslatedOverlay>,
}

/// What novelty holds of `pred_sid`: `had`, if it still is. None when the
/// pipeline must answer.
fn novelty_of(
    ctx: &ExecutionContext<'_>,
    store: &Arc<BinaryIndexStore>,
    g_id: GraphId,
    pred_sid: &Sid,
    had: Option<&Novelty>,
) -> Result<Option<Novelty>> {
    const ORDER: RunSortOrder = RunSortOrder::Post;
    let Some(of) = translate_predicate_overlay(ctx, store, g_id, ORDER, pred_sid)? else {
        return Ok(None);
    };
    let same = |had: &&Novelty| {
        had.of.as_ref().is_some_and(|had| {
            Arc::ptr_eq(&had.ops, &of.ops) && Arc::ptr_eq(&had.untranslated, &of.untranslated)
        })
    };
    if let Some(had) = had.filter(same) {
        return Ok(Some(had.clone()));
    }
    if of.untranslated.is_empty() {
        return Ok(Some(Novelty {
            ops: Arc::clone(&of.ops),
            languages: IndexSet::new(),
            of: Some(of),
        }));
    }
    let mut languages = Languages {
        store,
        novel: IndexSet::new(),
    };
    let dicts = ctx.dict_novelty();
    let mut ops = of.ops.to_vec();
    for flake in of.untranslated.iter() {
        // Only a string is searched.
        let FlakeValue::String(text) = &flake.o else {
            continue;
        };
        let lang_id = lang_of(flake).and_then(|tag| languages.id_or_new(tag));
        let Some(lang_id) = lang_id else {
            return Ok(None);
        };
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
    tracing::debug!(
        languages = languages.novel.len(),
        texts = of.untranslated.len(),
        "novelty: languages no index holds read"
    );
    // One predicate's ops: its id orders nothing, and each has to be the same.
    let p_id = ops.first().map_or(0, |op| op.p_id);
    ops.iter_mut().for_each(|op| op.p_id = p_id);
    sort_overlay_ops(&mut ops, ORDER);
    resolve_overlay_ops(&mut ops);
    Ok(Some(Novelty {
        ops: ops.into(),
        languages: languages.novel,
        of: Some(of),
    }))
}

fn lang_of(flake: &Flake) -> Option<&str> {
    flake.m.as_ref().and_then(|m| m.lang.as_deref())
}

/// The POST range of the facts of `p_id` whose object is string `string_id`
/// in `o_type`.
pub(crate) fn range_of(
    g_id: GraphId,
    p_id: u32,
    o_type: u16,
    string_id: u64,
) -> (RunRecordV2, RunRecordV2) {
    let least = RunRecordV2 {
        s_id: SubjectId(0),
        o_key: string_id,
        p_id,
        t: 0,
        o_i: 0,
        o_type,
        g_id,
    };
    let most = RunRecordV2 {
        s_id: SubjectId(u64::MAX),
        t: u32::MAX,
        o_i: LIST_INDEX_NONE,
        ..least
    };
    (least, most)
}

/// The indexed facts of `p_id` whose object is string `string_id` in
/// `o_type`: each one's subject and list place, by an exact POST range.
pub(crate) fn facts_of(
    ctx: &ExecutionContext<'_>,
    store: &Arc<BinaryIndexStore>,
    g_id: GraphId,
    p_id: u32,
    o_type: u16,
    string_id: u64,
) -> Result<Vec<(u64, u64)>> {
    let (least, most) = range_of(g_id, p_id, o_type, string_id);
    facts_between(ctx, store, &least, &most)
}

/// [`facts_of`], from `least` to `most`: two of one string.
fn facts_between(
    ctx: &ExecutionContext<'_>,
    store: &Arc<BinaryIndexStore>,
    least: &RunRecordV2,
    most: &RunRecordV2,
) -> Result<Vec<(u64, u64)>> {
    let (o_type, string_id) = (least.o_type, least.o_key);
    let mut output = ColumnSet::single(ColumnId::SId);
    output.insert(ColumnId::OI);
    let projection = ColumnProjection {
        output,
        internal: ColumnSet::EMPTY,
    };
    let filter = BinaryFilter {
        p_id: Some(least.p_id),
        o_type: Some(o_type),
        // The rows of one string lie together: found, not looked for.
        o_key: Some(string_id),
        ..Default::default()
    };
    let Some(cursor) = build_range_cursor(
        store,
        least.g_id,
        RunSortOrder::Post,
        least,
        most,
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
        rows.extend(
            (0..batch.row_count)
                .map(|row| (batch.s_id.get(row), batch.o_i.get_or(row, LIST_INDEX_NONE))),
        );
    }
    Ok(rows)
}

/// The POST range of those of `facts`, novelty's of one string, that the
/// index can hold: none of a subject novelty was the first to write.
fn indexable(
    ctx: &ExecutionContext<'_>,
    g_id: GraphId,
    p_id: u32,
    facts: &[OverlayOp],
) -> Option<(RunRecordV2, RunRecordV2)> {
    let at = |op: &OverlayOp, t: u32| RunRecordV2 {
        s_id: SubjectId(op.s_id),
        o_key: op.o_key,
        p_id,
        t,
        o_i: op.o_i,
        o_type: op.o_type,
        g_id,
    };
    let novel = |op: &&OverlayOp| {
        (ctx.dict_novelty()).is_some_and(|d| d.subjects.resolve_subject(op.s_id).is_some())
    };
    // Sorted by list place, then subject, as the index is.
    let first = facts.iter().find(|op| !novel(op))?;
    let last = facts.iter().rfind(|op| !novel(op))?;
    Some((at(first, 0), at(last, u32::MAX)))
}

/// Whether novelty writes the fact at `s_id` and `o_i`, of `facts`, its of
/// one string.
pub(crate) fn writes(facts: &[OverlayOp], s_id: u64, o_i: u64) -> bool {
    facts
        .binary_search_by_key(&(o_i, s_id), |op| (op.o_i, op.s_id))
        .is_ok()
}

/// Whether novelty was the first to write string `string_id`.
fn novel(ctx: &ExecutionContext<'_>, string_id: u64) -> bool {
    let id = u32::try_from(string_id).ok();
    let dicts = ctx.dict_novelty();
    id.is_some_and(|id| dicts.is_some_and(|d| d.strings.resolve_string(id).is_some()))
}

#[cfg(test)]
impl Written {
    fn test(string_id: u32, t: u32) -> Self {
        let (facts, change) = (1, 0);
        Self {
            string_id,
            facts,
            t,
            change,
        }
    }
}

#[cfg(test)]
impl Words {
    /// The words of `texts`: each a string's id, how many more facts hold
    /// it than the index counts, and its text.
    pub(crate) fn of_texts(texts: &[(u32, i32, &str)]) -> Self {
        let strings = texts.iter().map(|(id, ..)| Written::test(*id, 0)).collect();
        let text = |id| Ok(texts.iter().find(|t| t.0 == id).unwrap().2.to_string());
        let change = |at: usize| Ok(texts[at].1.into());
        Self::default()
            .with(strings, Language::English, change, text)
            .unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Words kept up commit by commit are those read from the texts at once,
    /// in few segments, whatever was added, retracted and put back.
    #[test]
    fn words_kept_up_are_words_read_anew() {
        let vocabulary = [
            "harbour", "tour", "office", "view", "vienna", "austria", "austin",
        ];
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = |below: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % below
        };
        let texts: Vec<String> = (0..400)
            .map(|_| {
                let words = (0..=next(5)).map(|_| vocabulary[next(7) as usize]);
                words.collect::<Vec<_>>().join(" ")
            })
            .collect();
        let text = |id: u32| Ok(texts[id as usize].clone());
        let mut held = std::collections::BTreeMap::new();
        let mut kept = Words::default();
        for commit in 0..300_u32 {
            for _ in 0..=next(4) {
                let id = next(400) as u32;
                match next(4) {
                    0 => drop(held.remove(&id)),
                    change => drop(held.insert(id, (commit, change as i64 - 2))),
                }
            }
            let strings: Vec<_> = held
                .iter()
                .map(|(id, (t, _))| Written::test(*id, *t))
                .collect();
            let changes: Vec<i64> = held.values().map(|(_, change)| *change).collect();
            let change = |at: usize| Ok(changes[at]);
            kept = kept
                .with(strings.clone(), Language::English, change, text)
                .unwrap();
            if commit % 20 != 0 {
                continue;
            }
            assert!(kept.segments.len() <= 12, "{}", kept.segments.len());
            let anew = Words::default()
                .with(strings, Language::English, change, text)
                .unwrap();
            let (kept, anew) = (Novel(vec![&kept]), Novel(vec![&anew]));
            assert_eq!((kept.n(), kept.sum_dl()), (anew.n(), anew.sum_dl()));
            let mut counted = kept.with_prefix("");
            counted.retain(|_, df| *df != 0);
            let mut fresh = anew.with_prefix("");
            fresh.retain(|_, df| *df != 0);
            assert_eq!(counted, fresh);
            for (term, df) in kept.with_prefix("au") {
                assert_eq!(kept.df(term), df);
                let of = |w: &Words| {
                    let mut t: Vec<_> = w.texts(term).copied().collect();
                    t.retain(|p| held.contains_key(&p.string_id));
                    t.sort_unstable();
                    t.dedup();
                    t
                };
                assert_eq!(of(kept.0[0]), of(anew.0[0]), "{term}");
            }
        }
    }
}
