//! Whether the running thread is blocked on the future it polls.
//!
//! Synchronous code that needs an object from remote storage blocks its
//! thread until the read is done. If that thread was itself polling a task
//! that reads several objects side by side, the task's other reads are not
//! polled meanwhile, and keep what they hold: a turn to call the store, the
//! lead of a fetch others wait for. A blocked thread waiting for any of it
//! waits forever.
//!
//! So what a blocked thread waits for is held by blocked threads alone, each
//! of which polls the one read it waits for until that is done. Whatever
//! limits or shares remote reads keeps the two apart by [`is_blocked`].

use std::cell::Cell;

thread_local! {
    static BLOCKED: Cell<bool> = const { Cell::new(false) };
}

/// Run `wait`, which blocks this thread on a future it polls here.
pub fn blocked_on<T>(wait: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            BLOCKED.set(self.0);
        }
    }
    let _restore = Restore(BLOCKED.replace(true));
    wait()
}

/// Whether this thread is blocked on what it now polls ([`blocked_on`]).
pub fn is_blocked() -> bool {
    BLOCKED.get()
}
