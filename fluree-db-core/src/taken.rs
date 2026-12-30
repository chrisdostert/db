//! The memory a query takes, as the allocator hands it out.
//!
//! What each step of a query holds could be estimated where it grows, and one
//! step that is not would hold what no one knows of. So a process that names
//! [`Counted`] as its allocator has each thread count what it took and gave
//! back, and a query is charged for what its thread took while it ran
//! ([`QueryCancellation::measuring`]), whatever took it. What it makes for
//! others, a cache's entry, is not its own ([`for_others`], [`given_away`]).

use std::alloc::{GlobalAlloc, Layout};
use std::cell::Cell;
use std::future::Future;
use std::pin::Pin;
use std::sync::OnceLock;
use std::task::{Context, Poll};

use crate::cancellation::QueryCancellation;

thread_local! {
    /// What this thread took less what it gave back.
    static TOOK: Cell<isize> = const { Cell::new(0) };
    /// How much of that is charged to a query, or to none.
    static CHARGED: Cell<isize> = const { Cell::new(0) };
    /// The query that runs on it, by its handle; 0 for none.
    static RUNS: Cell<usize> = const { Cell::new(0) };
}

/// An allocator that counts, per thread, what `A` hands out.
pub struct Counted<A>(pub A);

fn took(bytes: isize) {
    // A thread that is ending counts no more.
    let _ = TOOK.try_with(|t| t.set(t.get().wrapping_add(bytes)));
}

// SAFETY: each call is `A`'s own, given as it came and answered as `A` did;
// counting touches a thread-local with no destructor and allocates nothing.
unsafe impl<A: GlobalAlloc> GlobalAlloc for Counted<A> {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let at = self.0.alloc(layout);
        if !at.is_null() {
            took(layout.size() as isize);
        }
        at
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let at = self.0.alloc_zeroed(layout);
        if !at.is_null() {
            took(layout.size() as isize);
        }
        at
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        self.0.dealloc(at, layout);
        took(-(layout.size() as isize));
    }

    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let to = self.0.realloc(at, layout, size);
        if !to.is_null() {
            took(size as isize - layout.size() as isize);
        }
        to
    }
}

/// Whether this process's allocator counts.
fn counts() -> bool {
    static COUNTS: OnceLock<bool> = OnceLock::new();
    *COUNTS.get_or_init(|| {
        let before = TOOK.get();
        let held = std::hint::black_box(Box::new([0u8; 64]));
        let counted = TOOK.get() != before;
        drop(held);
        counted
    })
}

/// What this thread took since it was last asked, if `query` runs on it.
pub(crate) fn since(query: usize) -> Option<isize> {
    (RUNS.get() == query).then(|| {
        let now = TOOK.get();
        now.wrapping_sub(CHARGED.replace(now))
    })
}

/// Run `make`, whose memory is not the running query's: what it makes is for
/// every query, kept or let go of by the cache it is for.
pub fn for_others<T>(make: impl FnOnce() -> T) -> T {
    let own = TOOK.get().wrapping_sub(CHARGED.get());
    let made = make();
    CHARGED.set(TOOK.get().wrapping_sub(own));
    made
}

/// `bytes` the running query took are another's now.
pub(crate) fn given_away(bytes: usize) {
    CHARGED.set(CHARGED.get().wrapping_add(bytes as isize));
}

/// See [`QueryCancellation::measuring`].
pub(crate) struct Measuring<F> {
    query: QueryCancellation,
    id: usize,
    work: Pin<Box<F>>,
}

impl<F: Future> Measuring<F> {
    /// `work` as it was, where the allocator does not count.
    pub(crate) fn new(query: QueryCancellation, id: usize, work: F) -> Result<Self, F> {
        if !counts() {
            return Err(work);
        }
        let work = Box::pin(work);
        Ok(Self { query, id, work })
    }
}

/// The query that ran before on this thread, and what it took that is not
/// charged to it yet.
struct Before<'a> {
    runs: usize,
    took: isize,
    query: &'a QueryCancellation,
}

impl Drop for Before<'_> {
    fn drop(&mut self) {
        self.query.settle();
        RUNS.set(self.runs);
        CHARGED.set(TOOK.get().wrapping_sub(self.took));
    }
}

impl<F: Future> Future for Measuring<F> {
    type Output = F::Output;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<F::Output> {
        let this = self.get_mut();
        let now = TOOK.get();
        let _before = Before {
            runs: RUNS.replace(this.id),
            took: now.wrapping_sub(CHARGED.replace(now)),
            query: &this.query,
        };
        this.work.as_mut().poll(cx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[global_allocator]
    static COUNTED: Counted<std::alloc::System> = Counted(std::alloc::System);

    const MB: usize = 1 << 20;

    #[tokio::test]
    async fn a_query_is_charged_what_it_holds_whatever_took_it() {
        let query = QueryCancellation::new();
        let near = |held: usize| query.allocated_bytes().abs_diff(held) < MB / 4;
        let answer = query
            .measuring(async {
                let rows = vec![1u8; 8 * MB];
                query.over_memory(0);
                assert!(near(8 * MB), "seen at a check");
                query.record_alloc(8 * MB);
                assert!(near(8 * MB), "and not again when a step says so");
                tokio::task::yield_now().await;
                let shared = for_others(|| vec![1u8; 4 * MB]);
                query.over_memory(0);
                assert!(near(8 * MB), "a cache's entry is not its own");
                drop(rows);
                query.over_memory(0);
                assert!(near(0));
                for_others(|| drop(shared));
                vec![1u8; 2 * MB]
            })
            .await;
        assert!(near(2 * MB), "its answer, until its handle goes");
        drop(answer);
    }

    /// Its own work done for it by another query is that one's.
    #[tokio::test]
    async fn a_query_run_by_another_is_charged_apart() {
        let (outer, inner) = (QueryCancellation::new(), QueryCancellation::new());
        let held = outer
            .measuring(async {
                let own = vec![1u8; 4 * MB];
                let its = inner.measuring(async { vec![1u8; 8 * MB] }).await;
                (own, its)
            })
            .await;
        assert!(outer.allocated_bytes().abs_diff(4 * MB) < MB / 4);
        assert!(inner.allocated_bytes().abs_diff(8 * MB) < MB / 4);
        drop(held);
    }
}
