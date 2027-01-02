//! Vector indexes in memory: read once, then kept as their heads move.
//!
//! A search needs a whole index, so one is held where the searches are, and
//! takes up what a newer head has rather than being read again
//! ([`VectorIndex::newer`]). What is held fits a budget: beyond it, those
//! searched longest ago go, though never the one being searched.
//!
//! An index is held once it can be searched, by its vectors' codes. Its
//! vectors in full are read behind that, and a search reads the few it needs
//! before they come: it finds the same.

use std::collections::HashMap;
use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use fluree_db_core::memory::GiveBack;
use fluree_db_core::{ContentId, ContentStore};
use tokio::sync::{Mutex as AsyncMutex, MutexGuard, RwLock, RwLockReadGuard};

use super::error::{Result, VectorError};
use super::exact::{Fetched, Row, Vectors};
use super::index::{VectorChanges, VectorIndex, VectorSearchResult};
use super::stored::{rows, Stored};

/// One index, searched under a read lock.
#[derive(Default)]
pub struct HeldVectors {
    index: RwLock<Option<VectorIndex>>,
    /// Held by whoever is moving it to another head, so that it is read once
    /// however many searches wait for it.
    moving: AsyncMutex<()>,
    /// Held by whoever reads its vectors in full.
    filling: AsyncMutex<()>,
    /// A vector in full could not be read where it was: its file may be
    /// gone, so the index is to be read again.
    lost: AtomicBool,
    /// Where it was read from, if it was.
    store: OnceLock<Arc<dyn ContentStore>>,
}

impl HeldVectors {
    /// Search the index.
    pub async fn search(&self, query: &[f32], limit: usize) -> Result<Vec<VectorSearchResult>> {
        let mut fetched = Fetched::new();
        loop {
            // Not held while storage is read: a writer would wait for it.
            let needed = match self.read().await.search_with(query, limit, &fetched)? {
                Ok(found) => return Ok(found),
                Err(needed) => needed,
            };
            let read = self.rows(&needed, query.len()).await?;
            let read = read.chunks_exact(query.len()).map(<[f32]>::to_vec);
            fetched.extend(needed.into_iter().zip(read));
        }
    }

    async fn rows(&self, away: &[Row], dimensions: usize) -> Result<Vec<f32>> {
        let store = self
            .store
            .get()
            .expect("only what was read from one is away");
        let read = rows(&**store, away, dimensions).await;
        if read.is_err() {
            self.lost.store(true, Relaxed);
        }
        read
    }

    /// Read the vectors in full that are not here, a block at a time, while
    /// anyone holds the index.
    async fn fill(held: Weak<Self>) {
        let mut from = 0;
        while let Some(held) = held.upgrade() {
            let Ok(_filling) = held.filling.try_lock() else {
                return;
            };
            let (wanted, dimensions) = {
                let index = held.index.read().await;
                let Some(index) = &*index else { return };
                // Some may have moved to a block already read.
                let wanted = index.wanted(from).or_else(|| index.wanted(0));
                (wanted, index.dimensions())
            };
            let Some(wanted) = wanted else { return };
            match held.rows(&wanted.rows, dimensions).await {
                Ok(read) => {
                    let read = Vectors::of(read, dimensions);
                    if let Some(index) = held.index.write().await.as_mut() {
                        from = index.read(&wanted, read);
                    }
                }
                Err(e) => {
                    tracing::warn!(error = %e, "A vector index's vectors in full are not read");
                    return;
                }
            }
        }
    }

    /// The index, if it is as of `head`.
    async fn at(&self, head: &ContentId) -> Option<RwLockReadGuard<'_, VectorIndex>> {
        RwLockReadGuard::try_map(self.index.read().await, Option::as_ref)
            .ok()
            .filter(|index| index.head() == Some(head) && !self.lost.load(Relaxed))
    }

    /// The index [`HeldVectorIndexes::at`] gave. A writer waits for it, and
    /// later readers for the writer: not to be kept over a query or a write
    /// to storage that may take long.
    pub async fn read(&self) -> RwLockReadGuard<'_, VectorIndex> {
        RwLockReadGuard::map(self.index.read().await, |index| {
            index.as_ref().expect("held once given")
        })
    }

    /// Keep every search that wants another head waiting: what a sync is
    /// about to publish, it makes here too.
    pub async fn moving(&self) -> MutexGuard<'_, ()> {
        self.moving.lock().await
    }

    /// Make the index what was published over `loaded`, if it is still that.
    pub async fn published(&self, loaded: &ContentId, stored: Stored, changes: VectorChanges) {
        if let Some(index) = self.index.write().await.as_mut() {
            if index.head() == Some(loaded) {
                index.saved(stored, changes);
            }
        }
    }
}

struct Slot {
    held: Arc<HeldVectors>,
    bytes: usize,
    used: u64,
}

#[derive(Default)]
struct Slots {
    of: HashMap<String, Slot>,
    uses: u64,
}

/// The indexes an instance holds.
pub struct HeldVectorIndexes {
    /// Where vectors in full are read: where this was made, as an
    /// instance's index builds run.
    fills: Option<tokio::runtime::Handle>,
    budget: usize,
    slots: Mutex<Slots>,
}

impl std::fmt::Debug for HeldVectorIndexes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HeldVectorIndexes")
            .field("budget", &self.budget)
            .field("held", &self.slots().of.len())
            .finish()
    }
}

/// It gives back whole indexes, those searched longest ago first, and never
/// the last one searched: it would be read again at once.
impl GiveBack for HeldVectorIndexes {
    fn held(&self) -> usize {
        self.slots().of.values().map(|s| s.bytes).sum()
    }

    fn give_back(&self, bytes: usize) {
        let mut slots = self.slots();
        let mut by_use: Vec<_> = slots
            .of
            .iter()
            .map(|(id, s)| (s.used, id.clone()))
            .collect();
        by_use.sort_unstable();
        by_use.pop();
        let mut left = bytes;
        for (_, id) in by_use {
            if left == 0 {
                break;
            }
            left = left.saturating_sub(slots.of.remove(&id).map_or(0, |s| s.bytes));
        }
    }
}

impl HeldVectorIndexes {
    /// Hold up to `mb` of them, or one that is larger.
    pub fn with_max_mb(mb: usize) -> Self {
        Self {
            fills: tokio::runtime::Handle::try_current().ok(),
            budget: mb.saturating_mul(1 << 20),
            slots: Mutex::default(),
        }
    }

    fn slots(&self) -> std::sync::MutexGuard<'_, Slots> {
        self.slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// `graph_source_id`'s place, whatever is in it.
    #[doc(hidden)]
    pub fn held(&self, graph_source_id: &str) -> Arc<HeldVectors> {
        let mut slots = self.slots();
        slots.uses += 1;
        let used = slots.uses;
        if let Some(slot) = slots.of.get_mut(graph_source_id) {
            slot.used = used;
            return Arc::clone(&slot.held);
        }
        let held = Arc::<HeldVectors>::default();
        let slot = Slot {
            held: Arc::clone(&held),
            bytes: 0,
            used,
        };
        slots.of.insert(graph_source_id.to_string(), slot);
        held
    }

    /// Count what `graph_source_id`'s index takes, and let go of others
    /// until all fit.
    fn fit(&self, graph_source_id: &str, bytes: usize) {
        let mut slots = self.slots();
        if let Some(slot) = slots.of.get_mut(graph_source_id) {
            slot.bytes = bytes;
        }
        while slots.of.values().map(|s| s.bytes).sum::<usize>() > self.budget {
            let Some(oldest) = slots
                .of
                .iter()
                .filter(|(id, slot)| *id != graph_source_id && slot.bytes > 0)
                .min_by_key(|(_, slot)| slot.used)
                .map(|(id, _)| id.clone())
            else {
                return;
            };
            slots.of.remove(&oldest);
        }
    }

    /// `graph_source_id`'s index as of `head`, or as of the head `newest`
    /// gives, asked only when it is held as of another.
    pub async fn at<E: From<VectorError>>(
        &self,
        graph_source_id: &str,
        head: &ContentId,
        newest: impl Future<Output = std::result::Result<ContentId, E>>,
        store: &Arc<dyn ContentStore>,
    ) -> std::result::Result<Arc<HeldVectors>, E> {
        let held = self.held(graph_source_id);
        if held.at(head).await.is_some() {
            return Ok(held);
        }
        let moving = held.moving().await;
        // The head may have moved on while this waited, or before.
        let head = newest.await?;
        if held.at(&head).await.is_none() {
            let newer = match &*held.index.read().await {
                Some(index) if !held.lost.load(Relaxed) => index.newer(&**store, &head).await?,
                _ => None,
            };
            let bytes = match newer {
                Some(newer) => {
                    let mut index = held.index.write().await;
                    let index = index
                        .as_mut()
                        .expect("it was there, and only its mover moves it");
                    index.catch_up(newer);
                    index.bytes()
                }
                None => {
                    let index = VectorIndex::open(&**store, &head).await?;
                    let bytes = index.bytes();
                    let away = index.wanted(0).is_some();
                    held.store.get_or_init(|| store.clone());
                    *held.index.write().await = Some(index);
                    held.lost.store(false, Relaxed);
                    if let Some(fills) = self.fills.as_ref().filter(|_| away) {
                        fills.spawn(HeldVectors::fill(Arc::downgrade(&held)));
                    }
                    bytes
                }
            };
            self.fit(graph_source_id, bytes);
        }
        drop(moving);
        Ok(held)
    }

    /// Hold `index`, just built and published.
    pub async fn hold(&self, graph_source_id: &str, index: VectorIndex) {
        let held = self.held(graph_source_id);
        let _moving = held.moving().await;
        let bytes = index.bytes();
        *held.index.write().await = Some(index);
        held.lost.store(false, Relaxed);
        self.fit(graph_source_id, bytes);
    }

    /// Let go of `graph_source_id`'s index.
    pub fn forget(&self, graph_source_id: &str) {
        self.slots().of.remove(graph_source_id);
    }

    /// Let go of them all.
    pub fn clear(&self) {
        self.slots().of.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vector::DistanceMetric;

    #[tokio::test]
    async fn those_searched_longest_ago_go_and_never_the_one_in_use() {
        let index = || {
            let mut index = VectorIndex::new(1_024, DistanceMetric::Dot).unwrap();
            for i in 0..120 {
                index
                    .add("l:main", &format!("d{i}"), &[1.0; 1_024])
                    .unwrap();
            }
            index
        };
        let mb = 1 << 20;
        assert!((mb / 2..mb).contains(&index().bytes()));
        let held = HeldVectorIndexes::with_max_mb(2);
        let ids = |h: &HeldVectorIndexes| {
            let mut ids: Vec<_> = h.slots().of.keys().cloned().collect();
            ids.sort();
            ids.join("")
        };
        for id in ["a", "b", "c"] {
            held.hold(id, index()).await;
        }
        assert_eq!(ids(&held), "abc");
        held.held("a");
        held.hold("d", index()).await;
        assert_eq!(ids(&held), "acd");
        let small = HeldVectorIndexes::with_max_mb(0);
        small.hold("a", index()).await;
        assert_eq!(ids(&small), "a");
        small.hold("b", index()).await;
        assert_eq!(ids(&small), "b");
        // Asked for memory, it lets the longest unused go, and keeps the last.
        held.held("a");
        held.give_back(1);
        assert_eq!(ids(&held), "ad");
        held.give_back(usize::MAX);
        assert_eq!(ids(&held), "a");
    }
}
