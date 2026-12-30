//! Indexer CAS-write fuel charging.
//!
//! Centralises the rule for billing indexer work to a fuel `Tracker`:
//!
//! - 1 [`INDEX_CAS_WRITE_MICRO_FUEL`] per successful indexer CAS write
//!   (`ContentStore::put` or `put_with_id`). The lower-level
//!   `Storage::content_write_bytes` path is not wrapped — it has no active
//!   indexer call site today.
//! - **Additionally**, for FLI3 leaf writes, 1 [`INDEX_CAS_WRITE_MICRO_FUEL`]
//!   per *re-encoded* leaflet in the leaf. Passthrough leaflets (byte-copied
//!   from a prior leaf in an incremental update) are not charged because no
//!   zstd encoding work was performed.
//!
//! ## Wiring
//!
//! The build entry points wrap the caller-supplied [`ContentStore`] in
//! [`MeteredContentStore`] once at the boundary. From that point on the entire
//! build pipeline writes through the wrapper, and every `put` /
//! `put_with_id` is automatically billed at the base per-write rate — so new
//! upload sites need no changes to be billed correctly. Only the **two** FLI3
//! leaf upload sites (`upload_indexes_to_cas` for full rebuild and
//! `upload_leaf_blobs` for incremental) need an explicit extra call to
//! [`charge_extra_leaflets`] for the per-leaflet portion, because the wrapper
//! has no way to know how many leaflets in the blob were freshly encoded.
//!
//! ## Limits
//!
//! Indexer trackers are expected to be **no-limit** (measurement, not
//! enforcement). A partial index is worse than a slow one, so we never want a
//! mid-build abort. The wrappers still propagate [`FuelExceededError`] via
//! [`crate::IndexerError::FuelExceeded`] for type safety.

use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use fluree_db_binary_index::read::written::WrittenObjects;
use fluree_db_core::error::{Error, Result as StorageResult};
use fluree_db_core::tracking::{schedule::INDEX_CAS_WRITE_MICRO_FUEL, Tracker};
use fluree_db_core::{ContentId, ContentKind, ContentStore};

use crate::Result;

/// Charge the per-CAS-write fuel for a write that has already succeeded.
///
/// `leaflet_count` is the *re-encoded* leaflet count to charge in **addition**
/// to the base write fee. Pass 0 for non-leaf writes.
pub fn charge_index_write(tracker: &Tracker, leaflet_count: u32) -> Result<()> {
    tracker.consume_fuel(INDEX_CAS_WRITE_MICRO_FUEL)?;
    charge_extra_leaflets(tracker, leaflet_count)
}

/// Charge the per-leaflet extra fuel for an FLI3 leaf write that has already
/// succeeded through a [`MeteredContentStore`] (which has already charged the
/// base write fee).
///
/// `re_encoded_leaflet_count` is the number of leaflets inside the leaf that
/// were freshly encoded — passthrough byte-copies are not charged because no
/// zstd encoding work was performed. Pass 0 to no-op.
pub fn charge_extra_leaflets(tracker: &Tracker, re_encoded_leaflet_count: u32) -> Result<()> {
    if re_encoded_leaflet_count > 0 {
        let extra = (re_encoded_leaflet_count as u64).saturating_mul(INDEX_CAS_WRITE_MICRO_FUEL);
        tracker.consume_fuel(extra)?;
    }
    Ok(())
}

/// How long a build waits before each time it asks storage again for what
/// storage did not answer.
const PATIENCE: [Duration; 6] = [
    Duration::from_millis(200),
    Duration::from_millis(400),
    Duration::from_millis(800),
    Duration::from_millis(1_600),
    Duration::from_millis(3_200),
    Duration::from_millis(6_400),
];

/// A [`ContentStore`] wrapper that charges fuel for every successful CAS
/// write the indexer makes through it.
///
/// Delegates all read paths (`has`, `get`, `get_local`, `get_range`,
/// `release`) and the `put` / `put_with_id` writes to the inner
/// store. After each successful write the wrapper charges
/// [`INDEX_CAS_WRITE_MICRO_FUEL`] against the tracker — once per CAS call,
/// regardless of `ContentKind`.
///
/// FLI3 leaf writes need an **extra** per-leaflet charge that the wrapper
/// cannot compute from blob bytes alone (it cannot distinguish passthrough
/// from re-encoded leaflets). The two leaf upload sites
/// (`build::upload::upload_indexes_to_cas` and
/// `build::incremental::upload_leaf_blobs`) add that charge explicitly via
/// [`charge_extra_leaflets`] using the
/// [`re_encoded_leaflet_count`](fluree_db_binary_index::format::leaf::LeafInfo::re_encoded_leaflet_count)
/// they already carry.
///
/// On a failed write the underlying store's error is propagated and no fuel
/// is charged.
pub struct MeteredContentStore {
    inner: Arc<dyn ContentStore>,
    tracker: Tracker,
    /// What the build wrote that an install reads, when a query server in
    /// this process will install it ([`crate::IndexHandoff`]).
    written: Option<std::sync::Mutex<WrittenObjects>>,
    /// Whether storage failed to answer since the store was made.
    failed: AtomicBool,
}

impl MeteredContentStore {
    pub fn new(inner: Arc<dyn ContentStore>, tracker: Tracker) -> Self {
        Self {
            inner,
            tracker,
            written: None,
            failed: AtomicBool::new(false),
        }
    }

    /// Whether storage failed to answer something the build asked of it. An
    /// object it says it does not hold is an answer.
    pub fn storage_failed(&self) -> bool {
        self.failed.load(Ordering::Relaxed)
    }

    /// What storage answers `ask`, asked again when it did not answer. A
    /// build reads and writes thousands of objects and, failed, starts over:
    /// one request lost on a busy network must not cost the rest. Objects are
    /// named by their content, so writing one twice writes the same.
    async fn asked<T, F>(&self, ask: impl Fn() -> F + Send + Sync) -> StorageResult<T>
    where
        T: Send,
        F: std::future::Future<Output = StorageResult<T>> + Send,
    {
        for wait in PATIENCE {
            match ask().await {
                Err(Error::Io(why)) => {
                    tracing::debug!(%why, ?wait, "storage did not answer the build; asking again");
                    tokio::time::sleep(wait).await;
                }
                answer => return self.answered(answer),
            }
        }
        self.answered(ask().await)
    }

    fn answered<T>(&self, answer: StorageResult<T>) -> StorageResult<T> {
        if matches!(&answer, Err(e) if !matches!(e, Error::NotFound(_))) {
            self.failed.store(true, Ordering::Relaxed);
        }
        answer
    }

    /// [`Self::new`], also keeping what an install of the build reads.
    pub fn recording(inner: Arc<dyn ContentStore>, tracker: Tracker) -> Self {
        Self {
            written: Some(Default::default()),
            ..Self::new(inner, tracker)
        }
    }

    /// What the build wrote that an install reads, if recording.
    pub fn take_written(&self) -> Option<WrittenObjects> {
        let written = self.written.as_ref()?;
        let mut written = written
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Some(std::mem::take(&mut *written))
    }

    fn record(&self, kind: Option<ContentKind>, id: &ContentId, bytes: &[u8]) {
        let (Some(written), Some(kind)) = (&self.written, kind) else {
            return;
        };
        if crate::handoff::install_reads(kind, bytes) {
            written
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(id.clone(), bytes, crate::handoff::WRITTEN_CAP_BYTES);
        }
    }

    /// The wrapped store, primarily for paths that need to clone the inner
    /// `Arc<dyn ContentStore>` directly (e.g. plumbing into helpers that
    /// don't go through the wrapper).
    pub fn inner(&self) -> &Arc<dyn ContentStore> {
        &self.inner
    }

    /// The tracker the wrapper charges against. Exposed so leaf upload sites
    /// can call [`charge_extra_leaflets`] for the per-leaflet portion.
    pub fn tracker(&self) -> &Tracker {
        &self.tracker
    }
}

impl fmt::Debug for MeteredContentStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MeteredContentStore")
            .field("inner", &self.inner)
            .field("tracker_enabled", &self.tracker.is_enabled())
            .finish()
    }
}

#[async_trait]
impl ContentStore for MeteredContentStore {
    async fn has(&self, id: &ContentId) -> StorageResult<bool> {
        self.asked(|| self.inner.has(id)).await
    }

    async fn sync(&self) -> StorageResult<()> {
        self.answered(self.inner.sync().await)
    }

    async fn get(&self, id: &ContentId) -> StorageResult<fluree_db_core::ContentBytes> {
        self.asked(|| self.inner.get(id)).await
    }

    async fn put(&self, kind: ContentKind, bytes: &[u8]) -> StorageResult<ContentId> {
        let cid = self.asked(|| self.inner.put(kind, bytes)).await?;
        self.record(Some(kind), &cid, bytes);
        // Tracker is no-limit by design; FuelExceededError → core::Error via
        // the trait's existing From impl preserves the trait contract.
        self.tracker.consume_fuel(INDEX_CAS_WRITE_MICRO_FUEL)?;
        Ok(cid)
    }

    async fn put_with_id(&self, id: &ContentId, bytes: &[u8]) -> StorageResult<()> {
        self.asked(|| self.inner.put_with_id(id, bytes)).await?;
        self.record(id.content_kind(), id, bytes);
        self.tracker.consume_fuel(INDEX_CAS_WRITE_MICRO_FUEL)?;
        Ok(())
    }

    fn get_local(&self, id: &ContentId) -> StorageResult<Option<fluree_db_core::ContentBytes>> {
        self.inner.get_local(id)
    }

    fn get_local_ranged(
        &self,
        id: &ContentId,
    ) -> StorageResult<Option<std::sync::Arc<dyn fluree_db_core::RangeSource>>> {
        self.inner.get_local_ranged(id)
    }

    fn supports_ranged_reads(&self) -> bool {
        self.inner.supports_ranged_reads()
    }

    fn costly_local_reads(&self) -> bool {
        self.inner.costly_local_reads()
    }

    fn keep_local(&self, id: &ContentId, bytes: &[u8]) {
        self.inner.keep_local(id, bytes);
    }

    async fn prefetch(&self, id: &ContentId) -> StorageResult<()> {
        self.asked(|| self.inner.prefetch(id)).await
    }

    async fn release(&self, id: &ContentId) -> StorageResult<()> {
        self.inner.release(id).await
    }

    async fn release_many(&self, ids: &[ContentId]) -> Vec<(ContentId, fluree_db_core::Error)> {
        self.inner.release_many(ids).await
    }

    async fn get_range(
        &self,
        id: &ContentId,
        range: std::ops::Range<u64>,
    ) -> StorageResult<Vec<u8>> {
        self.asked(|| self.inner.get_range(id, range.clone())).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fluree_db_core::storage::MemoryContentStore;
    use fluree_db_core::tracking::{micro_to_fuel, TrackingOptions};

    fn enabled_tracker() -> Tracker {
        Tracker::new(TrackingOptions {
            track_fuel: true,
            ..Default::default()
        })
    }

    fn used(tracker: &Tracker) -> f64 {
        tracker
            .tally()
            .and_then(|t| t.fuel)
            .unwrap_or_else(|| micro_to_fuel(0))
    }

    #[test]
    fn base_write_no_leaflets_charges_one_fuel() {
        let t = enabled_tracker();
        charge_index_write(&t, 0).unwrap();
        assert_eq!(used(&t), 1.0);
    }

    #[test]
    fn leaf_with_three_re_encoded_leaflets_charges_four_fuel() {
        // 1 (write) + 3 (leaflets) = 4 fuel.
        let t = enabled_tracker();
        charge_index_write(&t, 3).unwrap();
        assert_eq!(used(&t), 4.0);
    }

    #[test]
    fn disabled_tracker_is_noop() {
        let t = Tracker::disabled();
        charge_index_write(&t, 100).unwrap();
        assert!(t.tally().is_none());
    }

    /// Does not answer the first `silent` requests.
    #[derive(Debug)]
    struct Busy {
        silent: std::sync::atomic::AtomicUsize,
        held: MemoryContentStore,
    }

    impl Busy {
        fn answers(&self) -> StorageResult<()> {
            let silent = |n: usize| n.checked_sub(1);
            match self
                .silent
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, silent)
            {
                Ok(_) => Err(Error::io("connection timed out")),
                Err(_) => Ok(()),
            }
        }
    }

    #[async_trait]
    impl ContentStore for Busy {
        async fn has(&self, id: &ContentId) -> StorageResult<bool> {
            self.held.has(id).await
        }
        async fn get(&self, id: &ContentId) -> StorageResult<fluree_db_core::ContentBytes> {
            self.answers()?;
            self.held.get(id).await
        }
        async fn put(&self, kind: ContentKind, bytes: &[u8]) -> StorageResult<ContentId> {
            self.answers()?;
            self.held.put(kind, bytes).await
        }
        async fn put_with_id(&self, id: &ContentId, bytes: &[u8]) -> StorageResult<()> {
            self.held.put_with_id(id, bytes).await
        }
        async fn release(&self, id: &ContentId) -> StorageResult<()> {
            self.held.release(id).await
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_request_storage_does_not_answer_is_made_again() {
        let busy = |silent: usize| {
            let held = Busy {
                silent: silent.into(),
                held: MemoryContentStore::new(),
            };
            MeteredContentStore::new(Arc::new(held), enabled_tracker())
        };
        let store = busy(PATIENCE.len());
        let id = store.put(ContentKind::IndexLeaf, b"leaf").await.unwrap();
        assert_eq!(store.get(&id).await.unwrap(), *b"leaf");
        assert_eq!(used(store.tracker()), 1.0, "one write");
        assert!(!store.storage_failed());

        let store = busy(PATIENCE.len() + 1);
        let put = store.put(ContentKind::IndexLeaf, b"leaf").await;
        assert!(matches!(put, Err(Error::Io(_))), "{put:?}");
        assert!(store.storage_failed());

        let absent = busy(0).get(&id).await;
        assert!(matches!(absent, Err(Error::NotFound(_))), "{absent:?}");
    }

    /// Records which hints reach it.
    #[derive(Debug, Default)]
    struct HintRecorder {
        kept: std::sync::Mutex<Vec<ContentId>>,
        prefetched: std::sync::Mutex<Vec<ContentId>>,
    }

    #[async_trait]
    impl ContentStore for HintRecorder {
        async fn has(&self, _id: &ContentId) -> StorageResult<bool> {
            Ok(true)
        }
        async fn get(&self, _id: &ContentId) -> StorageResult<fluree_db_core::ContentBytes> {
            Ok(b"held".to_vec().into())
        }
        fn get_local(
            &self,
            _id: &ContentId,
        ) -> StorageResult<Option<fluree_db_core::ContentBytes>> {
            Ok(Some(b"held".to_vec().into()))
        }
        async fn put(&self, _kind: ContentKind, _bytes: &[u8]) -> StorageResult<ContentId> {
            unimplemented!()
        }
        async fn put_with_id(&self, _id: &ContentId, _bytes: &[u8]) -> StorageResult<()> {
            unimplemented!()
        }
        async fn release(&self, _id: &ContentId) -> StorageResult<()> {
            unimplemented!()
        }
        fn supports_ranged_reads(&self) -> bool {
            true
        }
        fn costly_local_reads(&self) -> bool {
            true
        }
        fn keep_local(&self, id: &ContentId, _bytes: &[u8]) {
            self.kept.lock().unwrap().push(id.clone());
        }
        async fn prefetch(&self, id: &ContentId) -> StorageResult<()> {
            self.prefetched.lock().unwrap().push(id.clone());
            Ok(())
        }
    }

    /// Metering wraps the indexer's store, so it must pass every hint on:
    /// a dropped one would silently cost the build its warming and seeding.
    #[tokio::test]
    async fn metered_store_forwards_every_hint() {
        let recorder = Arc::new(HintRecorder::default());
        let metered = MeteredContentStore::new(recorder.clone(), enabled_tracker());
        let id = ContentId::new(ContentKind::IndexLeaf, b"leaf");

        assert!(metered.supports_ranged_reads());
        assert!(metered.costly_local_reads());
        assert!(metered.get_local(&id).unwrap().is_some());
        metered.keep_local(&id, b"bytes");
        metered.prefetch(&id).await.unwrap();
        assert_eq!(*recorder.kept.lock().unwrap(), vec![id.clone()]);
        assert_eq!(*recorder.prefetched.lock().unwrap(), vec![id]);
    }

    #[tokio::test]
    async fn metered_store_charges_one_fuel_per_put() {
        let inner: Arc<dyn ContentStore> = Arc::new(MemoryContentStore::new());
        let tracker = enabled_tracker();
        let metered = MeteredContentStore::new(inner, tracker.clone());

        metered
            .put(ContentKind::IndexBranch, b"branch-bytes")
            .await
            .unwrap();
        assert_eq!(used(&tracker), 1.0);

        // Second write adds another fuel.
        metered
            .put(ContentKind::GarbageRecord, b"{}")
            .await
            .unwrap();
        assert_eq!(used(&tracker), 2.0);
    }

    #[tokio::test]
    async fn metered_store_plus_extra_leaflets_for_fli3_leaf() {
        let inner: Arc<dyn ContentStore> = Arc::new(MemoryContentStore::new());
        let tracker = enabled_tracker();
        let metered = MeteredContentStore::new(inner, tracker.clone());

        // Simulate an FLI3 leaf upload: 1 fuel for the put + 5 fuel for the
        // re-encoded leaflets inside it.
        metered
            .put(ContentKind::IndexLeaf, b"leaf-bytes")
            .await
            .unwrap();
        charge_extra_leaflets(metered.tracker(), 5).unwrap();
        assert_eq!(used(&tracker), 6.0);
    }
}
