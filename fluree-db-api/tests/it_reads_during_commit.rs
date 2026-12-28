//! A read never waits for a commit's storage, and a commit that is cancelled
//! or fails leaves the cached ledger as its last commit did.
//!
//! A commit works on a copy of the cached state and swaps the new one in once
//! its head is published. So while its blob is being stored, however long
//! storage takes, reads are answered from the state before it.

use crate::support;
use crate::support::hooked_storage::{HookedStorage, StorageHooks};
use async_trait::async_trait;
use fluree_db_api::{Fluree, FlureeBuilder, LedgerHandle, NameServiceMode};
use fluree_db_core::ContentKind;
use fluree_db_ledger::IndexConfig;
use fluree_db_nameservice::memory::MemoryNameService;
use serde_json::json;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Notify;

fn person(id: &str) -> serde_json::Value {
    json!({
        "@context": { "ex": "http://example.org/" },
        "@id": format!("ex:{id}"),
        "ex:name": id
    })
}

/// Storage hooks that park the next commit-blob write once armed, until released.
#[derive(Debug, Default)]
struct CommitGate {
    armed: AtomicBool,
    parked: Notify,
    release: Notify,
}

impl CommitGate {
    /// Park the next commit-blob write.
    fn arm(&self) {
        self.armed.store(true, Ordering::SeqCst);
    }

    /// Wait until a commit-blob write is parked.
    async fn parked(&self) {
        // `notify_one` stores a permit, so a write that parks before this
        // call is not missed. Bounded so a regression fails instead of
        // hanging until nextest kills the run.
        tokio::time::timeout(Duration::from_secs(60), self.parked.notified())
            .await
            .expect("the armed commit never wrote its commit blob");
    }

    /// Let the parked write proceed.
    fn release(&self) {
        self.release.notify_one();
    }
}

#[async_trait]
impl StorageHooks for CommitGate {
    async fn before_content_write(&self, kind: ContentKind) {
        if kind == ContentKind::Commit && self.armed.swap(false, Ordering::SeqCst) {
            self.parked.notify_one();
            self.release.notified().await;
        }
    }
}

async fn wait_for_t(handle: &LedgerHandle, want: i64) {
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let t = handle.t().await;
        if t == want {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "cached handle settled at t = {t}, expected {want}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// A ledger holding `ex:alice` at `t = 1`, over storage whose next commit
/// write `gate` can park.
async fn ledger_with_alice(ledger_id: &str) -> (Fluree, LedgerHandle, HookedStorage<CommitGate>) {
    let storage = HookedStorage::new(CommitGate::default());
    let fluree: Fluree = FlureeBuilder::memory().build_with(
        storage.clone(),
        NameServiceMode::ReadWrite(Arc::new(MemoryNameService::new())),
    );
    fluree
        .create_ledger(ledger_id)
        .await
        .expect("create ledger");
    let handle = fluree.ledger_cached(ledger_id).await.expect("cache it");
    commit(&fluree, &handle, "alice").await;
    assert_eq!(handle.t().await, 1);
    (fluree, handle, storage)
}

async fn commit(fluree: &Fluree, handle: &LedgerHandle, id: &str) -> i64 {
    let person = person(id);
    let done = fluree.stage(handle).insert(&person).execute().await;
    done.expect("commit").receipt.t
}

async fn holds(fluree: &Fluree, handle: &LedgerHandle, id: &str) -> bool {
    let state = handle.snapshot().await.to_ledger_state();
    let query = json!({
        "@context": { "ex": "http://example.org/" },
        "select": "?name",
        "where": { "@id": format!("ex:{id}"), "ex:name": "?name" }
    });
    let found = support::query_jsonld(fluree, &state, &query).await;
    !found.expect("query").is_empty()
}

/// The commit is parked at its storage write for the whole test, and its
/// caller goes away meanwhile, as a client that disconnects does.
#[tokio::test(flavor = "multi_thread")]
async fn reads_answer_while_a_commit_waits_on_storage() {
    let (fluree, handle, storage) = ledger_with_alice("it/reads-during-commit:main").await;
    let gate = storage.hooks();
    gate.arm();
    let committer = {
        let (fluree, handle) = (fluree.clone(), handle.clone());
        tokio::spawn(async move { commit(&fluree, &handle, "bob").await })
    };
    gate.parked().await;

    let read = async {
        assert!(holds(&fluree, &handle, "alice").await);
        assert!(
            !holds(&fluree, &handle, "bob").await,
            "bob is not saved yet"
        );
        assert_eq!(handle.t().await, 1);
    };
    tokio::time::timeout(Duration::from_secs(20), read)
        .await
        .expect("a read waited for the commit's storage write");

    // The caller abandons the wait, not the commit.
    committer.abort();
    gate.release();
    wait_for_t(&handle, 2).await;
    assert!(holds(&fluree, &handle, "alice").await);
    assert!(holds(&fluree, &handle, "bob").await);
    assert_eq!(commit(&fluree, &handle, "carol").await, 3);
}

/// The novelty ceiling is one byte above what is held, so the commit passes
/// staging's check and fails the one made as it is built.
#[tokio::test]
async fn a_failed_commit_leaves_the_ledger_as_it_was() {
    let (fluree, handle, _) = ledger_with_alice("it/failed-commit:main").await;
    let ceiling = handle.snapshot().await.novelty.size + 1;
    let bob = person("bob");
    let error = fluree
        .stage(&handle)
        .insert(&bob)
        .index_config(IndexConfig {
            reindex_min_bytes: 1,
            reindex_max_bytes: ceiling,
        })
        .execute()
        .await
        .expect_err("this commit must cross the novelty ceiling");
    assert!(
        error.to_string().to_lowercase().contains("novelty"),
        "{error}"
    );

    assert_eq!(handle.t().await, 1);
    assert!(holds(&fluree, &handle, "alice").await);
    assert!(!holds(&fluree, &handle, "bob").await);
    assert_eq!(commit(&fluree, &handle, "carol").await, 2);
}
