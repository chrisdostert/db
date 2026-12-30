//! The memory a process may hold, which everything in it draws from.
//!
//! Limits set one by one do not add up: each query under its own, each cache
//! under its own, and the process past what its host gives it, which ends it.
//! So there is one limit, and what counts against it is what the host counts:
//! the memory the process holds and cannot give back, measured many times a
//! second, with what queries say they took since. As it runs short:
//!
//! 1. caches give back ([`GiveBack`]), down to what leaves room again;
//! 2. work no one waits for waits ([`Memory::short`]);
//! 3. the queries that hold more than an even share of what queries may hold
//!    stop, with an error that says so ([`Memory::over`]); those of work no
//!    one waits for first.
//!
//! What is small, or needed to free the rest (a commit, an index build), is
//! never refused.

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};
use std::time::Duration;

use crate::clock::Instant;

/// Where caches start to give back, in hundredths of the limit.
const GIVE_BACK: usize = 75;
/// What they give back down to.
const GIVEN_BACK: usize = 70;
/// Where work no one waits for waits, and its queries stop.
const SHORT: usize = 82;
/// Where people's queries stop. The rest is for what they take between two
/// checks, and for what is never refused.
const FULL: usize = 90;

/// A query holding less is never stopped: it is not what fills the memory.
const NEVER_STOPPED: usize = 16 << 20;

/// How often what is held is measured.
const MEASURED_EVERY: Duration = Duration::from_millis(50);
/// How long what caches gave back takes to reach the host: an allocator
/// keeps freed pages a while.
const RETURNS_WITHIN: Duration = Duration::from_millis(1_500);

/// The limit where the host names none.
#[cfg(not(target_arch = "wasm32"))]
const UNKNOWN: usize = 8 << 30;
// A browser's wasm memory tops out at 4 GiB.
#[cfg(target_arch = "wasm32")]
const UNKNOWN: usize = 1 << 30;

/// What holds memory only to save work, and can do without it.
pub trait GiveBack: Send + Sync {
    /// The bytes it holds.
    fn held(&self) -> usize;
    /// Let go of about `bytes`, the least useful first if it can tell.
    fn give_back(&self, bytes: usize);
}

/// Memory caches gave back that the host may not have yet.
struct Given {
    bytes: usize,
    at: Instant,
}

/// See the module.
pub struct Memory {
    limit: usize,
    /// What the process held when last measured, less what queries had
    /// charged then. Where nothing measures it: what caches say they hold.
    beside: AtomicUsize,
    /// What queries hold, by their own account.
    charged: AtomicUsize,
    /// The queries that hold some.
    charging: AtomicUsize,
    caches: Mutex<Vec<Weak<dyn GiveBack>>>,
    given: Mutex<Option<Given>>,
}

/// The process's memory.
pub fn memory() -> &'static Memory {
    static MEMORY: OnceLock<Memory> = OnceLock::new();
    #[cfg(not(target_arch = "wasm32"))]
    static WATCH: std::sync::Once = std::sync::Once::new();
    let memory = MEMORY.get_or_init(|| Memory::of(limit().unwrap_or(UNKNOWN)));
    // A thread of its own: nothing the process is busy with holds it up.
    #[cfg(not(target_arch = "wasm32"))]
    WATCH.call_once(|| {
        let watch = || loop {
            memory.measured(crate::sysmem::held_bytes());
            std::thread::sleep(MEASURED_EVERY);
        };
        if let Err(e) = std::thread::Builder::new()
            .name("memory".into())
            .spawn(watch)
        {
            tracing::error!(error = %e, "Memory is not measured: no thread for it");
        }
    });
    memory
}

fn limit() -> Option<usize> {
    crate::sysmem::memory_limit_bytes().and_then(|l| usize::try_from(l).ok())
}

impl Memory {
    /// Memory of `limit` bytes, that nothing measures but its caller.
    pub fn of(limit: usize) -> Self {
        Self {
            limit,
            beside: AtomicUsize::new(0),
            charged: AtomicUsize::new(0),
            charging: AtomicUsize::new(0),
            caches: Mutex::default(),
            given: Mutex::default(),
        }
    }

    /// The most the process may hold.
    pub fn limit(&self) -> usize {
        self.limit
    }

    fn at(&self, hundredths: usize) -> usize {
        self.limit / 100 * hundredths
    }

    /// What the process holds, about.
    pub fn held(&self) -> usize {
        self.beside
            .load(Relaxed)
            .saturating_add(self.charged.load(Relaxed))
    }

    /// Whether work no one waits for should wait before it takes more.
    pub fn short(&self) -> bool {
        self.held() >= self.at(SHORT)
    }

    /// Ask `cache` for memory when there is little, for as long as it lives.
    pub fn may_ask(&self, cache: &Arc<impl GiveBack + 'static>) {
        let cache: Weak<dyn GiveBack> = Arc::downgrade(cache) as Weak<dyn GiveBack>;
        self.caches().push(cache);
    }

    fn caches(&self) -> std::sync::MutexGuard<'_, Vec<Weak<dyn GiveBack>>> {
        self.caches.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Take in that the process holds `held` bytes (none: nothing says), and
    /// have caches give back if that leaves too little.
    pub fn measured(&self, held: Option<usize>) {
        let caches: Vec<_> = {
            let mut caches = self.caches();
            caches.retain(|c| c.strong_count() > 0);
            caches.iter().filter_map(Weak::upgrade).collect()
        };
        let charged = self.charged.load(Relaxed);
        let beside = match held {
            Some(held) => held.saturating_sub(charged),
            None => caches.iter().map(|c| c.held()).sum(),
        };
        self.beside.store(beside, Relaxed);

        let mut given = self.given.lock().unwrap_or_else(PoisonError::into_inner);
        if given
            .as_ref()
            .is_some_and(|g| g.at.elapsed() > RETURNS_WITHIN)
        {
            *given = None;
        }
        // Where caches' own word is what counts, it says so already.
        let on_its_way = held.and(given.as_ref()).map_or(0, |g| g.bytes);
        let holds = (beside + charged).saturating_sub(on_its_way);
        if holds < self.at(GIVE_BACK) {
            return;
        }
        let each: Vec<usize> = caches.iter().map(|c| c.held()).collect();
        let all: usize = each.iter().sum();
        let wanted = (holds - self.at(GIVEN_BACK)).min(all);
        if wanted == 0 {
            return;
        }
        for (cache, held) in caches.iter().zip(each) {
            // In proportion to what each holds.
            let share = (wanted as u128 * held as u128 / all as u128) as usize;
            if share > 0 {
                cache.give_back(share);
            }
        }
        tracing::info!(
            held_mb = holds >> 20,
            limit_mb = self.limit >> 20,
            given_back_mb = wanted >> 20,
            "Caches give memory back"
        );
        *given = Some(Given {
            bytes: on_its_way + wanted,
            at: Instant::now(),
        });
    }

    /// The most a query may hold now, if one that holds `bytes` is over it:
    /// memory is full, and it holds more than an even share of what queries
    /// may hold in all. `waited_for`: someone waits for its answer.
    pub fn over(&self, bytes: usize, waited_for: bool) -> Option<usize> {
        if bytes <= NEVER_STOPPED {
            return None;
        }
        let most = self.at(if waited_for { FULL } else { SHORT });
        if self.held() < most {
            return None;
        }
        let queries = most.saturating_sub(self.beside.load(Relaxed));
        let share = (queries / self.charging.load(Relaxed).max(1)).max(NEVER_STOPPED);
        (bytes > share).then_some(share)
    }

    /// A query that held `before` holds `more`.
    pub(crate) fn charge(&self, before: usize, more: usize) {
        self.charged.fetch_add(more, Relaxed);
        if before == 0 && more > 0 {
            self.charging.fetch_add(1, Relaxed);
        }
    }

    /// A query that held `before` holds `less` of it no more.
    pub(crate) fn uncharge(&self, before: usize, less: usize) {
        let less = less.min(before);
        self.charged.fetch_sub(less, Relaxed);
        if less > 0 && less == before {
            self.charging.fetch_sub(1, Relaxed);
        }
    }
}

/// Remove about `bytes` of `cache`'s entries, each as heavy as `weigh` says.
#[cfg(feature = "native")]
pub fn evict<K, V>(cache: &moka::sync::Cache<K, V>, bytes: usize, weigh: impl Fn(&K, &V) -> usize)
where
    K: std::hash::Hash + Eq + Send + Sync + 'static,
    V: Clone + Send + Sync + 'static,
{
    let mut left = bytes;
    for (key, value) in cache {
        if left == 0 {
            break;
        }
        left = left.saturating_sub(weigh(&key, &value));
        cache.invalidate(key.as_ref());
    }
    cache.run_pending_tasks();
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: usize = 1 << 20;

    struct Cache(AtomicUsize);
    impl GiveBack for Cache {
        fn held(&self) -> usize {
            self.0.load(Relaxed)
        }
        fn give_back(&self, bytes: usize) {
            self.0.fetch_sub(bytes, Relaxed);
        }
    }
    fn cache(memory: &Memory, mb: usize) -> Arc<Cache> {
        let cache = Arc::new(Cache(AtomicUsize::new(mb * MB)));
        memory.may_ask(&cache);
        cache
    }

    #[test]
    fn caches_give_back_in_proportion_and_once_for_what_is_on_its_way() {
        let memory = Memory::of(1_000 * MB);
        let (large, small) = (cache(&memory, 300), cache(&memory, 100));
        memory.measured(Some(740 * MB));
        assert_eq!((large.held(), small.held()), (300 * MB, 100 * MB));
        memory.measured(Some(780 * MB));
        assert_eq!(large.held() / MB, 240);
        assert_eq!(small.held() / MB, 80);
        // The allocator has not returned it yet: nothing more is asked.
        memory.measured(Some(780 * MB));
        assert_eq!(large.held() / MB, 240);
        // Nor of a cache that is gone.
        drop(small);
        memory.measured(Some(900 * MB));
        assert_eq!(large.held() / MB, 120);
    }

    #[test]
    fn a_query_stops_only_when_memory_is_full_and_it_holds_more_than_its_share() {
        let memory = Memory::of(1_000 * MB);
        memory.measured(Some(400 * MB));
        memory.charge(0, 300 * MB);
        memory.charge(0, 50 * MB);
        // There is room: however much it holds.
        assert_eq!(memory.over(300 * MB, true), None);
        assert!(!memory.short());
        memory.charge(300 * MB, 100 * MB);
        assert!(memory.short());
        // Work no one waits for stops first, and never the small one.
        assert_eq!(memory.over(400 * MB, true), None);
        assert_eq!(memory.over(400 * MB, false).map(|b| b / MB), Some(210));
        assert_eq!(memory.over(50 * MB, false), None);
        memory.charge(400 * MB, 60 * MB);
        assert_eq!(memory.over(460 * MB, true).map(|b| b / MB), Some(250));
        // Once it has stopped there is room again.
        memory.uncharge(460 * MB, 460 * MB);
        assert_eq!(memory.over(300 * MB, true), None);
        assert_eq!(memory.held(), 450 * MB);
    }

    #[test]
    fn what_queries_charge_is_not_counted_twice() {
        let memory = Memory::of(1_000 * MB);
        memory.charge(0, 200 * MB);
        memory.measured(Some(500 * MB));
        assert_eq!(memory.held(), 500 * MB);
        memory.charge(200 * MB, 100 * MB);
        assert_eq!(memory.held(), 600 * MB);
    }
}
