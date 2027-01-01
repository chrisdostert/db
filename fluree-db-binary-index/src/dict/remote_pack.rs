//! A forward pack on remote storage, read by range until it is on this machine.
//!
//! A pack holds megabytes of names in id order, and what a query names is
//! scattered across the packs, a few to each. So a lookup reads the pack's
//! header and page directory once, then the id's page, or of a page too long
//! to read for one name, the id's two offsets and then its value, in units
//! kept in the leaflet cache. A pack read that way so often that
//! fetching all of it had cost no more is fetched into the store's local tier,
//! behind the reads, which go on by range meanwhile: nobody waits for it.

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use fluree_db_core::{ContentBytes, ContentId, ContentStore};
use futures::stream::StreamExt;

use super::forward_pack::{
    find_page_in_dir, page_dir_range, PackHeader, PageDirEntry, ParsedPackMeta, PAGE_DIR_ENTRY_SIZE,
};
use super::pack_reader::{exact, lookup_whole, offsets_at, value_range, UnitRead};
use crate::read::binary_index_store::{cas_sync_timeout, run_sync_on_runtime, spawn_on_runtime};
use crate::read::leaflet_cache::{LeafletCache, SourceUnitKey};

/// Bytes read and kept as one.
const UNIT: u64 = 16 * 1024;
/// The longest page read whole for one name: waiting for storage once more
/// costs more than its bytes.
const PAGE: u32 = 4 * UNIT as u32;
/// Reads under way at once: each holds no more than a few units.
const AT_ONCE: usize = 64;
/// What waiting for storage once costs: the bytes it sends in that time.
const WAIT: u64 = 4 * 1024 * 1024;
/// Packs fetched whole at once, behind what people wait for.
static WHOLE: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(2);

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
    /// What reading it by range has cost, in bytes.
    spent: AtomicU64,
    /// All of it, once it is on this machine.
    whole: Arc<OnceLock<ContentBytes>>,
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
        first: Vec<u8>,
        len: u64,
    ) -> io::Result<Self> {
        let pack = Self {
            identity: xxhash_rust::xxh3::xxh3_128(cid.to_bytes().as_ref()),
            cs,
            cid,
            cache,
            len,
            spent: AtomicU64::new(0),
            whole: Arc::default(),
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
        let Some(page) = page_of(meta, id) else {
            return Ok(false);
        };
        let units = self.units(first_of(page, id))?;
        let value = value_range(&units, page, id, out)?;
        if page.page_len > PAGE {
            self.units(value.clone())?.extend_into(value, out)?;
        } else {
            units.extend_into(value, out)?;
        }
        Ok(true)
    }

    /// All of it, once it is on this machine.
    pub(super) fn whole(&self) -> Option<&ContentBytes> {
        self.whole.get()
    }

    /// Read it from this machine from here on, if it is here.
    pub(super) fn settle(&self) {
        if self.whole.get().is_none() {
            if let Ok(Some(bytes)) = self.cs.get_local(&self.cid) {
                let _ = self.whole.set(bytes);
            }
        }
    }

    /// Count a read of `bytes`. The one that makes reading the pack by range
    /// cost what all of it does fetches it, once, behind the reads.
    fn count(&self, bytes: usize) {
        let cost = WAIT + bytes as u64;
        let before = self.spent.fetch_add(cost, Ordering::Relaxed);
        if before >= self.len || before + cost < self.len {
            return;
        }
        let (cs, cid, whole) = (
            Arc::clone(&self.cs),
            self.cid.clone(),
            Arc::clone(&self.whole),
        );
        spawn_on_runtime(async move {
            let Ok(_turn) = WHOLE.acquire().await else {
                return;
            };
            match cs.prefetch(&cid).await.and_then(|()| cs.get_local(&cid)) {
                Ok(Some(bytes)) => drop(whole.set(bytes)),
                Ok(None) => tracing::debug!(%cid, "no room for a forward pack on this machine"),
                Err(error) => tracing::debug!(%cid, %error, "forward pack not fetched whole"),
            }
        });
    }

    /// The units `range` lies in.
    fn units(&self, range: Range<u64>) -> io::Result<Units> {
        let mut units = Units::default();
        let mut missing = BTreeSet::new();
        for at in units_of(&range) {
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
            for read in fetch(vec![(self, missing)])? {
                let (_, at, bytes) = read?;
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
        self.count(bytes.len());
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

/// The page that holds `id`.
pub(super) fn page_of(meta: &ParsedPackMeta, id: u64) -> Option<&PageDirEntry> {
    let held = (meta.first_id..=meta.last_id).contains(&id);
    let at = held.then(|| find_page_in_dir(&meta.directory, id))??;
    Some(&meta.directory[at])
}

/// What a lookup of `id` reads first: all of its `page`, or of a long one
/// the id's two offsets.
pub(super) fn first_of(page: &PageDirEntry, id: u64) -> Range<u64> {
    if page.page_len <= PAGE {
        let at = u64::from(page.page_offset);
        return at..at + u64::from(page.page_len);
    }
    let at = offsets_at(page, id);
    at..at + 8
}

/// A read of units side by side: which of the packs asked of, from which unit
/// on, and the bytes.
type Fetched = io::Result<(usize, u64, Vec<u8>)>;

/// Read `wanted`, units of packs, side by side, neighbors as one.
fn fetch(wanted: Vec<(&RemotePack, BTreeSet<u64>)>) -> io::Result<Vec<Fetched>> {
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
        Ok(futures::stream::iter(reads)
            .buffer_unordered(AT_ONCE)
            .collect()
            .await)
    })
}

/// Read what looking up each of `asked` reads, side by side: their pages, or
/// of long ones first where their values are, then the values. One that could
/// not be read is left to its own lookup, and holds up no other.
pub(super) fn fetch_ahead(asked: &[(&RemotePack, &ParsedPackMeta, u64)]) -> io::Result<()> {
    let asked: Vec<_> = asked
        .iter()
        .filter(|(pack, ..)| pack.whole.get().is_none())
        .filter_map(|&(pack, meta, id)| Some((pack, page_of(meta, id)?, id)))
        .collect();
    let offsets = asked
        .iter()
        .map(|&(pack, page, id)| (pack, first_of(page, id)));
    let offsets = keep_missing(offsets)?;
    let mut scratch = Vec::new();
    let mut values = Vec::with_capacity(asked.len());
    for &(pack, page, id) in &asked {
        let units = units_of(&first_of(page, id)).filter_map(|at| {
            let fetched = offsets.get(&(pack.identity, at)).cloned();
            Some((at, fetched.or_else(|| pack.kept(at))?))
        });
        let units = Units(units.collect());
        if let Ok(value) = value_range(&units, page, id, &mut scratch) {
            values.push((pack, value));
        }
    }
    keep_missing(values)?;
    Ok(())
}

/// Read the units `ranges` lie in that are not kept, and keep those that
/// could be read.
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
    for read in fetch(wanted)? {
        let units = read.and_then(|(of, at, bytes)| Ok((of, packs[of].keep(at, bytes)?)));
        let (of, units) = match units {
            Ok(units) => units,
            Err(error) => {
                tracing::debug!(%error, "names not read ahead");
                continue;
            }
        };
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
    use crate::dict::pack_builder::DEFAULT_TARGET_PAGE_BYTES;
    use crate::dict::pack_reader::ForwardPackReader;
    use crate::format::wire_helpers::PackBranchEntry;
    use fluree_db_core::content_kind::DictKind;
    use fluree_db_core::{ContentKind, MemoryContentStore, Result};
    use std::sync::atomic::AtomicUsize;
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    const WAITED: Duration = Duration::from_millis(20);
    const NAMES: u64 = 40_000;

    /// Storage that is not on this machine, and what was read of it.
    #[derive(Debug)]
    struct Remote {
        inner: MemoryContentStore,
        bytes: AtomicU64,
        reads: AtomicUsize,
        /// Files fetched whole, and those on this machine since.
        whole: AtomicUsize,
        local: Mutex<BTreeMap<String, ContentBytes>>,
        /// Reads give this many bytes at most.
        most: AtomicU64,
        /// A file no read of answers.
        silent: Mutex<Option<ContentId>>,
    }

    #[async_trait::async_trait]
    impl ContentStore for Remote {
        async fn has(&self, id: &ContentId) -> Result<bool> {
            self.inner.has(id).await
        }
        async fn get(&self, id: &ContentId) -> Result<ContentBytes> {
            self.whole.fetch_add(1, Ordering::Relaxed);
            tokio::time::sleep(WAITED * 10).await;
            self.inner.get(id).await
        }
        async fn prefetch(&self, id: &ContentId) -> Result<()> {
            let bytes = self.get(id).await?;
            self.local.lock().unwrap().insert(id.to_string(), bytes);
            Ok(())
        }
        fn get_local(&self, id: &ContentId) -> Result<Option<ContentBytes>> {
            Ok(self.local.lock().unwrap().get(&id.to_string()).cloned())
        }
        async fn get_range(&self, id: &ContentId, range: Range<u64>) -> Result<Vec<u8>> {
            tokio::time::sleep(WAITED).await;
            if self.silent.lock().unwrap().as_ref() == Some(id) {
                return Err(fluree_db_core::Error::storage("no answer"));
            }
            let mut bytes = self.inner.get_range(id, range).await?;
            bytes.truncate(self.most.load(Ordering::Relaxed) as usize);
            self.bytes.fetch_add(bytes.len() as u64, Ordering::Relaxed);
            self.reads.fetch_add(1, Ordering::Relaxed);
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
            reads: AtomicUsize::new(0),
            whole: AtomicUsize::new(0),
            local: Mutex::default(),
            most: AtomicU64::new(u64::MAX),
            silent: Mutex::default(),
        });
        let (mut refs, mut len) = (Vec::new(), 0);
        for pack in 0..packs {
            let (first_id, last_id) = (pack * NAMES, (pack + 1) * NAMES - 1);
            let names: Vec<(u64, String)> = (first_id..=last_id).map(|i| (i, name(i))).collect();
            let entries: Vec<(u64, &[u8])> =
                names.iter().map(|(i, n)| (*i, n.as_bytes())).collect();
            let bytes =
                encode_forward_pack(&entries, KIND_STRING_FWD, 0, DEFAULT_TARGET_PAGE_BYTES)
                    .unwrap();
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
        // The header, the directory, and the page.
        assert!(began.elapsed() < WAITED * 12, "{:?}", began.elapsed());
        let read = store.bytes.load(Ordering::Relaxed);
        assert!(read < PACKS * len / 4, "{read} of {}", PACKS * len);
        let reads = store.reads.load(Ordering::Relaxed);
        assert!(reads <= 3 * PACKS as usize, "{reads} reads");
        for &id in &asked {
            let read = reader.forward_lookup_str(id).unwrap();
            assert_eq!(read.as_deref(), Some(&*name(id)));
        }
        assert_eq!(store.reads.load(Ordering::Relaxed), reads, "read ahead");
    }

    /// The pages of `of` in memory, by place. Asking brings none there.
    #[cfg(unix)]
    fn in_memory(of: &[u8]) -> Vec<bool> {
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        let mut pages = vec![0; of.len().div_ceil(page)];
        // SAFETY: a mapping's start, its length, and a byte for each page.
        let told = unsafe {
            libc::mincore(
                of.as_ptr().cast_mut().cast(),
                of.len(),
                pages.as_mut_ptr().cast(),
            )
        };
        assert_eq!(told, 0, "{}", io::Error::last_os_error());
        pages.into_iter().map(|p: u8| p & 1 == 1).collect()
    }

    /// Names in packs on this machine's disk and not in memory: what each
    /// reads is on its way, and little else, before the first is looked up.
    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread")]
    async fn names_on_disk_are_begun_together() {
        use std::os::fd::AsRawFd;
        const PACKS: u64 = 24;
        let (store, reader, len) = stored(PACKS).await;
        let dir = tempfile::tempdir().unwrap();
        let mut mapped = Vec::new();
        for (n, cid) in reader.cids().enumerate() {
            let path = dir.path().join(n.to_string());
            std::fs::write(&path, &*store.inner.get(cid).await.unwrap()).unwrap();
            let file = std::fs::File::open(&path).unwrap();
            file.sync_all().unwrap();
            let fd = file.as_raw_fd();
            // SAFETY: nothing writes the file again.
            let bytes = unsafe { ContentBytes::from_file(file.try_clone().unwrap(), len) }.unwrap();
            // SAFETY: drops clean pages of a file this test wrote.
            unsafe {
                #[cfg(target_os = "linux")]
                libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_DONTNEED);
                #[cfg(not(target_os = "linux"))]
                {
                    let _ = fd;
                    let at = bytes.as_ptr().cast_mut().cast();
                    libc::msync(at, bytes.len(), libc::MS_INVALIDATE | libc::MS_SYNC);
                }
            }
            let local = (cid.to_string(), bytes.clone());
            store.local.lock().unwrap().insert(local.0, local.1);
            mapped.push(bytes);
        }
        if mapped.iter().any(|m| in_memory(m).contains(&true)) {
            return; // A file system that is memory: nothing to wait for.
        }
        let asked: Vec<u64> = (0..PACKS).map(|p| p * NAMES + 731 * (p + 1)).collect();
        ForwardPackReader::fetch_ahead(asked.iter().map(|&id| (&reader, id)));
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as u64;
        for (pack, &id) in mapped.iter().zip(&asked) {
            let meta = crate::dict::forward_pack::parse_pack_meta(pack).unwrap();
            let reads = first_of(page_of(&meta, id).unwrap(), id);
            let reads = (reads.start / page) as usize..reads.end.div_ceil(page) as usize;
            let began = Instant::now();
            while !in_memory(pack)[reads.clone()].iter().all(|here| *here) {
                assert!(began.elapsed() < WAITED * 250, "{id} was not begun");
                tokio::time::sleep(WAITED / 10).await;
            }
        }
        let here: usize = mapped
            .iter()
            .map(|m| in_memory(m).iter().filter(|here| **here).count())
            .sum();
        let all = (PACKS * len / page) as usize;
        assert!(here < all / 2, "{here} of {all} pages");
        for id in asked {
            let read = reader.forward_lookup_str(id).unwrap();
            assert_eq!(read.as_deref(), Some(&*name(id)));
        }
        assert_eq!(store.reads.load(Ordering::Relaxed), 0, "all from disk");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_pack_that_cannot_be_read_holds_up_no_other() {
        const PACKS: u64 = 12;
        let (store, reader, _) = stored(PACKS).await;
        let asked = |of: u64| (1..PACKS).map(move |p| p * NAMES + of);
        // Its opening fails, then a read of its names once it is open.
        for of in [31, 20_000] {
            *store.silent.lock().unwrap() = reader.cids().next().cloned();
            ForwardPackReader::fetch_ahead(
                std::iter::once(of).chain(asked(of)).map(|id| (&reader, id)),
            );
            let reads = store.reads.load(Ordering::Relaxed);
            for id in asked(of) {
                let read = reader.forward_lookup_str(id).unwrap();
                assert_eq!(read.as_deref(), Some(&*name(id)));
            }
            assert_eq!(store.reads.load(Ordering::Relaxed), reads, "read ahead");
            assert!(reader.forward_lookup_str(of).is_err());
            *store.silent.lock().unwrap() = None;
            let read = reader.forward_lookup_str(of).unwrap();
            assert_eq!(read.as_deref(), Some(&*name(of)));
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_pack_read_enough_comes_to_this_machine_behind_the_reads() {
        let (store, reader, _) = stored(1).await;
        let read = |id| {
            let read = reader.forward_lookup_str(id).unwrap();
            assert_eq!(read.as_deref(), Some(&*name(id)));
        };
        // None waits for the whole file, which takes ten times as long.
        for id in [100, 20_000, 39_000] {
            let began = Instant::now();
            read(id);
            assert!(began.elapsed() < WAITED * 8, "{:?}", began.elapsed());
        }
        while store.local.lock().unwrap().is_empty() {
            tokio::time::sleep(WAITED).await;
        }
        tokio::time::sleep(WAITED).await;
        let reads = store.reads.load(Ordering::Relaxed);
        (0..NAMES).step_by(17).for_each(read);
        assert_eq!(store.reads.load(Ordering::Relaxed), reads);
        assert_eq!(store.whole.load(Ordering::Relaxed), 1);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_pack_brought_here_is_read_from_here() {
        let (store, reader, _) = stored(1).await;
        reader.forward_lookup_str(100).unwrap();
        for cid in reader.cids() {
            store.prefetch(cid).await.unwrap();
        }
        reader.settle();
        let reads = store.reads.load(Ordering::Relaxed);
        for id in (0..NAMES).step_by(997) {
            let read = reader.forward_lookup_str(id).unwrap();
            assert_eq!(read.as_deref(), Some(&*name(id)));
        }
        assert_eq!(store.reads.load(Ordering::Relaxed), reads);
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
