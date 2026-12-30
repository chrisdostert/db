//! A forward pack on remote storage, read by range.
//!
//! A pack holds megabytes of names in id order, and what a query names is
//! scattered across the packs, a few to each. So a lookup reads the pack's
//! header and page directory once, then of its id's page the two offsets and
//! the value, in units kept in the leaflet cache. A pack whose reads have
//! cost as much as all of it is fetched whole, into the store's local tier.

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use fluree_db_core::{ContentBytes, ContentId, ContentStore};
use futures::stream::{StreamExt, TryStreamExt};
use once_cell::sync::OnceCell;

use super::forward_pack::{
    find_page_in_dir, page_dir_range, PackHeader, PageDirEntry, ParsedPackMeta, PAGE_DIR_ENTRY_SIZE,
};
use super::pack_reader::{exact, lookup_whole, value_range, UnitRead};
use crate::read::binary_index_store::{cas_sync_timeout, in_blocking_region, run_sync_on_runtime};
use crate::read::leaflet_cache::{LeafletCache, SourceUnitKey};

/// Bytes read and kept as one.
const UNIT: u64 = 16 * 1024;
/// Reads under way at once: each holds no more than a few units.
const AT_ONCE: usize = 32;
/// What waiting for storage once costs, in the bytes it sends in that time.
const WAIT: u64 = 1024 * 1024;

/// A pack's first bytes, and what they say of the rest.
pub(super) enum Opened {
    /// All of it.
    Whole(Vec<u8>),
    Head {
        first: Vec<u8>,
        header: PackHeader,
        directory: Vec<u8>,
        len: u64,
    },
}

/// Read the header and page directory of pack `cid`.
pub(super) async fn open(cs: Arc<dyn ContentStore>, cid: ContentId) -> io::Result<Opened> {
    let first = read(&cs, &cid, 0..UNIT).await?;
    let header = PackHeader::decode(&first)?;
    // The directory is the pack's end.
    let len = u64::from(header.page_count) * PAGE_DIR_ENTRY_SIZE as u64;
    let len = len.saturating_add(header.page_dir_offset);
    if first.len() as u64 >= len {
        return Ok(Opened::Whole(first));
    }
    let directory = read(&cs, &cid, page_dir_range(&header, len)?).await?;
    Ok(Opened::Head {
        first,
        header,
        directory,
        len,
    })
}

async fn read(
    cs: &Arc<dyn ContentStore>,
    cid: &ContentId,
    range: Range<u64>,
) -> io::Result<Vec<u8>> {
    let read = async {
        cs.get_range(cid, range)
            .await
            .map_err(|e| io::Error::other(format!("forward pack {cid}: {e}")))
    };
    match cas_sync_timeout() {
        Some(most) => tokio::time::timeout(most, read).await.map_err(|_| {
            io::Error::other(format!("forward pack {cid}: no answer within {most:?}"))
        })?,
        None => read.await,
    }
}

pub(super) struct RemotePack {
    cs: Arc<dyn ContentStore>,
    cid: ContentId,
    cache: Arc<LeafletCache>,
    /// The pack's units' in the cache.
    identity: u128,
    len: u64,
    /// Per page: whether its own entry count and final offset have been
    /// checked against its directory entry.
    checked: Box<[AtomicBool]>,
    /// What reading it by range has cost, in bytes.
    spent: AtomicU64,
    whole: OnceCell<ContentBytes>,
}

/// Units of packs, by the pack's identity and their place.
type OfPacks = BTreeMap<(u128, u64), Arc<[u8]>>;

/// Units of one pack.
#[derive(Default)]
struct Units(BTreeMap<u64, Arc<[u8]>>);

impl UnitRead for Units {
    fn extend_into(&self, range: Range<u64>, out: &mut Vec<u8>) -> io::Result<()> {
        let (want, mark) = ((range.end - range.start) as usize, out.len());
        for at in units_of(&range) {
            let base = at * UNIT;
            let unit = self.0.get(&at).map_or(&[][..], |unit| unit);
            let from = (range.start.max(base) - base) as usize;
            let to = ((range.end.min(base + UNIT) - base) as usize).min(unit.len());
            out.extend_from_slice(unit.get(from..to).unwrap_or_default());
        }
        exact(out, mark, want)
    }
}

fn units_of(range: &Range<u64>) -> Range<u64> {
    if range.is_empty() {
        return 0..0;
    }
    range.start / UNIT..(range.end - 1) / UNIT + 1
}

impl RemotePack {
    pub(super) fn new(
        cs: Arc<dyn ContentStore>,
        cid: ContentId,
        cache: Arc<LeafletCache>,
        meta: &ParsedPackMeta,
        first: Vec<u8>,
        len: u64,
    ) -> io::Result<Self> {
        let pack = Self {
            identity: xxhash_rust::xxh3::xxh3_128(cid.to_bytes().as_ref()),
            cs,
            cid,
            cache,
            len,
            checked: meta
                .directory
                .iter()
                .map(|_| AtomicBool::new(false))
                .collect(),
            spent: AtomicU64::new(0),
            whole: OnceCell::new(),
        };
        pack.keep(0, first)?;
        Ok(pack)
    }

    pub(super) fn lookup_into(
        &self,
        meta: &ParsedPackMeta,
        id: u64,
        out: &mut Vec<u8>,
    ) -> io::Result<bool> {
        if let Some(whole) = self.whole.get() {
            return Ok(lookup_whole(whole, meta, id, out));
        }
        let Some((page, checked)) = self.page(meta, id) else {
            return Ok(false);
        };
        if self.spent.load(Ordering::Relaxed) >= self.len {
            return Ok(lookup_whole(self.fetch_whole()?, meta, id, out));
        }
        let units = self.units(&head_ranges(page, id))?;
        let value = value_range(&units, checked, page, id, out)?;
        let units = self.units(std::slice::from_ref(&value))?;
        units.extend_into(value, out)?;
        Ok(true)
    }

    /// The page that holds `id`, and whether it was checked.
    fn page<'m>(
        &self,
        meta: &'m ParsedPackMeta,
        id: u64,
    ) -> Option<(&'m PageDirEntry, &AtomicBool)> {
        if id < meta.first_id || id > meta.last_id {
            return None;
        }
        let at = find_page_in_dir(&meta.directory, id)?;
        Some((&meta.directory[at], &self.checked[at]))
    }

    fn fetch_whole(&self) -> io::Result<&ContentBytes> {
        in_blocking_region(|| {
            self.whole.get_or_try_init(|| {
                let (cs, cid) = (Arc::clone(&self.cs), self.cid.clone());
                run_sync_on_runtime(async move {
                    cs.get(&cid)
                        .await
                        .map_err(|e| io::Error::other(format!("forward pack {cid}: {e}")))
                })
            })
        })
    }

    /// The units `ranges` lie in, those not kept read side by side.
    fn units(&self, ranges: &[Range<u64>]) -> io::Result<Units> {
        let mut units = Units::default();
        let mut missing = BTreeSet::new();
        for at in ranges.iter().flat_map(units_of) {
            match self.kept(at) {
                Some(unit) => {
                    units.0.insert(at, unit);
                }
                None => {
                    missing.insert(at);
                }
            }
        }
        if !missing.is_empty() {
            self.spent.fetch_add(WAIT, Ordering::Relaxed);
            for (_, at, bytes) in fetch(vec![(self, missing)])? {
                units.0.extend(self.keep(at, bytes)?);
            }
        }
        Ok(units)
    }

    fn key(&self, unit: u64) -> SourceUnitKey {
        SourceUnitKey {
            source: self.identity,
            unit,
        }
    }

    fn kept(&self, unit: u64) -> Option<Arc<[u8]>> {
        self.cache.peek_source_unit(self.key(unit))
    }

    /// Keep `bytes`, the pack's from unit `at` on.
    fn keep(&self, at: u64, bytes: Vec<u8>) -> io::Result<Vec<(u64, Arc<[u8]>)>> {
        self.spent.fetch_add(bytes.len() as u64, Ordering::Relaxed);
        (at..)
            .zip(bytes.chunks(UNIT as usize))
            .map(|(at, unit)| {
                let expected = UNIT.min(self.len.saturating_sub(at * UNIT));
                if unit.len() as u64 != expected {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!("forward pack {}: shorter than it says", self.cid),
                    ));
                }
                let unit = Arc::from(unit);
                let kept = self
                    .cache
                    .try_get_or_load_source_unit(self.key(at), || Ok(unit))?;
                Ok((at, kept))
            })
            .collect()
    }
}

/// What finding `id`'s value reads of its `page`: the page's entry count and
/// final offset, and the id's two offsets.
fn head_ranges(page: &PageDirEntry, id: u64) -> [Range<u64>; 3] {
    let base = u64::from(page.page_offset);
    let offset = |at: u64| base + 4 + at * 4;
    let last = u64::from(page.entry_count);
    let local = id - page.page_first_id;
    [
        base..base + 4,
        offset(local)..offset(local + 2),
        offset(last)..offset(last + 1),
    ]
}

/// Read `wanted`, units of packs, side by side, neighbors as one: which of
/// the packs, from which unit on, and the bytes.
fn fetch(wanted: Vec<(&RemotePack, BTreeSet<u64>)>) -> io::Result<Vec<(usize, u64, Vec<u8>)>> {
    let mut reads = Vec::new();
    for (of, (pack, units)) in wanted.iter().enumerate() {
        let mut runs: Vec<Range<u64>> = Vec::new();
        for &unit in units {
            match runs.last_mut() {
                Some(run) if run.end == unit => run.end += 1,
                _ => runs.push(unit..unit + 1),
            }
        }
        reads.extend(runs.into_iter().map(|run| {
            let (cs, cid) = (Arc::clone(&pack.cs), pack.cid.clone());
            let range = run.start * UNIT..(run.end * UNIT).min(pack.len);
            async move { Ok::<_, io::Error>((of, run.start, read(&cs, &cid, range).await?)) }
        }));
    }
    run_sync_on_runtime(async move {
        futures::stream::iter(reads)
            .buffer_unordered(AT_ONCE)
            .try_collect()
            .await
    })
}

/// Read what looking up each of `asked` reads, side by side: first where
/// their values are, then the values.
pub(super) fn fetch_ahead(asked: &[(&RemotePack, &ParsedPackMeta, u64)]) -> io::Result<()> {
    let of_range = |pack: &RemotePack| {
        pack.whole.get().is_none() && pack.spent.load(Ordering::Relaxed) < pack.len
    };
    let asked: Vec<_> = asked
        .iter()
        .filter(|(pack, ..)| of_range(pack))
        .filter_map(|&(pack, meta, id)| Some((pack, pack.page(meta, id)?, id)))
        .collect();
    let heads = asked
        .iter()
        .flat_map(|&(pack, (page, _), id)| head_ranges(page, id).map(|range| (pack, range)));
    let heads = keep_missing(heads)?;
    let mut scratch = Vec::new();
    let mut values = Vec::with_capacity(asked.len());
    for &(pack, (page, checked), id) in &asked {
        let mut units = Units::default();
        for at in head_ranges(page, id).iter().flat_map(units_of) {
            let fetched = heads.get(&(pack.identity, at)).cloned();
            units
                .0
                .extend(fetched.or_else(|| pack.kept(at)).map(|unit| (at, unit)));
        }
        values.push((pack, value_range(&units, checked, page, id, &mut scratch)?));
    }
    keep_missing(values)?;
    Ok(())
}

/// Read the units `ranges` lie in that are not kept, and keep them.
fn keep_missing<'p>(
    ranges: impl IntoIterator<Item = (&'p RemotePack, Range<u64>)>,
) -> io::Result<OfPacks> {
    let mut wanted: BTreeMap<u128, (&RemotePack, BTreeSet<u64>)> = BTreeMap::new();
    for (pack, range) in ranges {
        let of_pack = wanted
            .entry(pack.identity)
            .or_insert_with(|| (pack, BTreeSet::new()));
        of_pack
            .1
            .extend(units_of(&range).filter(|&at| pack.kept(at).is_none()));
    }
    let wanted: Vec<_> = wanted
        .into_values()
        .filter(|(_, units)| !units.is_empty())
        .collect();
    if wanted.is_empty() {
        return Ok(BTreeMap::new());
    }
    let packs: Vec<&RemotePack> = wanted.iter().map(|(pack, _)| *pack).collect();
    let mut kept = BTreeMap::new();
    for (of, at, bytes) in fetch(wanted)? {
        let units = packs[of].keep(at, bytes)?;
        kept.extend(
            units
                .into_iter()
                .map(|(at, unit)| ((packs[of].identity, at), unit)),
        );
    }
    Ok(kept)
}

/// Open each of `packs` side by side; what one that failed gives, its own
/// lookup meets again.
pub(super) fn open_side_by_side(
    packs: Vec<(Arc<dyn ContentStore>, ContentId)>,
) -> io::Result<Vec<io::Result<Opened>>> {
    let opens: Vec<_> = packs.into_iter().map(|(cs, cid)| open(cs, cid)).collect();
    run_sync_on_runtime(async move {
        Ok(futures::stream::iter(opens)
            .buffered(AT_ONCE)
            .collect()
            .await)
    })
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::dict::forward_pack::{encode_forward_pack, KIND_STRING_FWD};
    use crate::dict::pack_reader::ForwardPackReader;
    use crate::format::wire_helpers::PackBranchEntry;
    use fluree_db_core::content_kind::DictKind;
    use fluree_db_core::{ContentKind, MemoryContentStore, Result};
    use std::sync::atomic::AtomicUsize;
    use std::time::{Duration, Instant};

    const WAITED: Duration = Duration::from_millis(20);
    const NAMES: u64 = 40_000;

    /// Storage that is not on this machine, and what was read of it.
    #[derive(Debug)]
    struct Remote {
        inner: MemoryContentStore,
        bytes: AtomicU64,
        whole: AtomicUsize,
        /// Reads give this many bytes at most.
        most: AtomicU64,
    }

    #[async_trait::async_trait]
    impl ContentStore for Remote {
        async fn has(&self, id: &ContentId) -> Result<bool> {
            self.inner.has(id).await
        }
        async fn get(&self, id: &ContentId) -> Result<ContentBytes> {
            self.whole.fetch_add(1, Ordering::Relaxed);
            tokio::time::sleep(WAITED).await;
            self.inner.get(id).await
        }
        async fn get_range(&self, id: &ContentId, range: Range<u64>) -> Result<Vec<u8>> {
            tokio::time::sleep(WAITED).await;
            let mut bytes = self.inner.get_range(id, range).await?;
            bytes.truncate(self.most.load(Ordering::Relaxed) as usize);
            self.bytes.fetch_add(bytes.len() as u64, Ordering::Relaxed);
            Ok(bytes)
        }
        fn supports_ranged_reads(&self) -> bool {
            true
        }
        async fn put(&self, kind: ContentKind, bytes: &[u8]) -> Result<ContentId> {
            self.inner.put(kind, bytes).await
        }
        async fn put_with_id(&self, id: &ContentId, bytes: &[u8]) -> Result<()> {
            self.inner.put_with_id(id, bytes).await
        }
        async fn release(&self, id: &ContentId) -> Result<()> {
            self.inner.release(id).await
        }
    }

    /// Of any length: one spans units, another is empty.
    fn name(id: u64) -> String {
        match id % 1000 {
            7 => String::new(),
            8 => format!("{id} ").repeat(6000),
            _ => format!("the name of {id}"),
        }
    }

    /// `packs` files of names, each of its own ids.
    async fn stored(packs: u64) -> (Arc<Remote>, ForwardPackReader, u64) {
        let store = Arc::new(Remote {
            inner: MemoryContentStore::new(),
            bytes: AtomicU64::new(0),
            whole: AtomicUsize::new(0),
            most: AtomicU64::new(u64::MAX),
        });
        let (mut refs, mut len) = (Vec::new(), 0);
        for pack in 0..packs {
            let (first_id, last_id) = (pack * NAMES, (pack + 1) * NAMES - 1);
            let names: Vec<(u64, String)> = (first_id..=last_id).map(|i| (i, name(i))).collect();
            let entries: Vec<(u64, &[u8])> =
                names.iter().map(|(i, n)| (*i, n.as_bytes())).collect();
            let bytes = encode_forward_pack(&entries, KIND_STRING_FWD, 0, 512 * 1024).unwrap();
            len = bytes.len() as u64;
            let kind = ContentKind::DictBlob {
                dict: DictKind::StringForward,
            };
            refs.push(PackBranchEntry {
                first_id,
                last_id,
                pack_cid: store.put(kind, &bytes).await.unwrap(),
            });
        }
        let cs = Arc::clone(&store) as Arc<dyn ContentStore>;
        let cache = Arc::new(LeafletCache::with_max_mb(64));
        let reader = ForwardPackReader::from_pack_refs(cs, &refs, KIND_STRING_FWD, 0);
        let reader = reader.await.unwrap().with_page_cache(Some(cache));
        (store, reader, len)
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn every_name_reads_as_it_was_written() {
        let (store, reader, len) = stored(1).await;
        let asked = (0..NAMES).step_by(331).chain([0, 7, 8, 1008, NAMES - 1]);
        ForwardPackReader::fetch_ahead(asked.clone().map(|id| (&reader, id)));
        assert!(store.bytes.load(Ordering::Relaxed) <= 2 * len);
        for id in asked {
            let read = reader.forward_lookup_str(id).unwrap();
            assert_eq!(read.as_deref(), Some(&*name(id)));
        }
        assert_eq!(reader.forward_lookup_str(NAMES).unwrap(), None);
    }

    /// A page of results: their names are all over the packs.
    #[tokio::test(flavor = "multi_thread")]
    async fn scattered_names_cost_a_few_waits_and_little_of_each_pack() {
        const PACKS: u64 = 24;
        let (store, reader, len) = stored(PACKS).await;
        let asked: Vec<u64> = (0..PACKS).map(|p| p * NAMES + 31 * (p + 1)).collect();
        let began = Instant::now();
        ForwardPackReader::fetch_ahead(asked.iter().map(|&id| (&reader, id)));
        // The header, the directory, where the value is, and the value.
        assert!(began.elapsed() < WAITED * 12, "{:?}", began.elapsed());
        let read = store.bytes.load(Ordering::Relaxed);
        assert!(read < PACKS * len / 4, "{read} of {}", PACKS * len);
        for &id in &asked {
            let read = reader.forward_lookup_str(id).unwrap();
            assert_eq!(read.as_deref(), Some(&*name(id)));
        }
        assert_eq!(store.bytes.load(Ordering::Relaxed), read, "read ahead");
        assert_eq!(store.whole.load(Ordering::Relaxed), 0);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_pack_read_again_and_again_is_fetched_whole_once() {
        let (store, reader, len) = stored(1).await;
        for id in (0..NAMES).step_by(17) {
            let read = reader.forward_lookup_str(id).unwrap();
            assert_eq!(read.as_deref(), Some(&*name(id)));
        }
        assert_eq!(store.whole.load(Ordering::Relaxed), 1);
        assert!(store.bytes.load(Ordering::Relaxed) <= len);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_read_that_comes_back_short_is_an_error() {
        let (store, reader, _) = stored(1).await;
        assert!(reader.forward_lookup_str(1).unwrap().is_some());
        store.most.store(100, Ordering::Relaxed);
        ForwardPackReader::fetch_ahead([(&reader, NAMES / 2)]);
        assert!(reader.forward_lookup_str(NAMES / 2).is_err());
        store.most.store(u64::MAX, Ordering::Relaxed);
        let read = reader.forward_lookup_str(NAMES / 2).unwrap();
        assert_eq!(read.as_deref(), Some(&*name(NAMES / 2)));
    }
}
