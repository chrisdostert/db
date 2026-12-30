//! A word search reads the texts written since the last index build that the
//! index holds already (a name another Thing has too) from the index's
//! dictionary: side by side, not each once the last has come.

use crate::support;
use async_trait::async_trait;
use fluree_db_api::tx::IndexingMode;
use fluree_db_api::{
    BackgroundIndexerWorker, FlureeBuilder, IndexerConfig, NameServiceMode, ReindexOptions,
};
use fluree_db_core::storage::{
    ContentAddressedWrite, ContentWriteResult, MemoryStorage, StorageMethod, StorageRead,
    StorageWrite,
};
use fluree_db_nameservice::memory::MemoryNameService;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;
use std::time::Duration;

const LEDGER: &str = "it/novel-words-reads:main";
/// Index builds, each of which writes its texts in a dictionary file.
const BUILDS: usize = 8;

/// Storage that is not on this machine, and how many reads of string
/// dictionary files were waited for at once, at most.
#[derive(Debug, Clone)]
struct Remote {
    inner: MemoryStorage,
    now: Arc<AtomicUsize>,
    most: Arc<AtomicUsize>,
}

#[async_trait]
impl StorageRead for Remote {
    fn permits_plaintext_cache(&self) -> bool {
        self.inner.permits_plaintext_cache()
    }

    fn is_remote(&self) -> bool {
        true
    }

    fn encryption_admin(&self) -> Option<Arc<dyn fluree_db_core::EncryptionAdmin>> {
        self.inner.encryption_admin()
    }

    async fn read_bytes(&self, address: &str) -> fluree_db_core::Result<Vec<u8>> {
        let bytes = self.inner.read_bytes(address).await?;
        if bytes.starts_with(b"FPK1") {
            self.most
                .fetch_max(self.now.fetch_add(1, Relaxed) + 1, Relaxed);
            tokio::time::sleep(Duration::from_millis(50)).await;
            self.now.fetch_sub(1, Relaxed);
        }
        Ok(bytes)
    }

    async fn exists(&self, address: &str) -> fluree_db_core::Result<bool> {
        self.inner.exists(address).await
    }

    async fn list_prefix(&self, prefix: &str) -> fluree_db_core::Result<Vec<String>> {
        self.inner.list_prefix(prefix).await
    }
}

#[async_trait]
impl StorageWrite for Remote {
    async fn write_bytes(&self, address: &str, bytes: &[u8]) -> fluree_db_core::Result<()> {
        self.inner.write_bytes(address, bytes).await
    }

    async fn delete(&self, address: &str) -> fluree_db_core::Result<()> {
        self.inner.delete(address).await
    }
}

#[async_trait]
impl ContentAddressedWrite for Remote {
    async fn content_write_bytes_with_hash(
        &self,
        kind: fluree_db_core::content_kind::ContentKind,
        namespace: &fluree_db_core::StorageNamespace,
        content_hash_hex: &str,
        bytes: &[u8],
    ) -> fluree_db_core::Result<ContentWriteResult> {
        self.inner
            .content_write_bytes_with_hash(kind, namespace, content_hash_hex, bytes)
            .await
    }
}

impl StorageMethod for Remote {
    fn storage_method(&self) -> &str {
        self.inner.storage_method()
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn texts_the_index_holds_already_are_read_side_by_side() {
    let storage = Remote {
        inner: MemoryStorage::new(),
        now: Arc::default(),
        most: Arc::default(),
    };
    let ns = Arc::new(MemoryNameService::new());
    let mode = || {
        NameServiceMode::ReadWrite(
            ns.clone() as Arc<dyn fluree_db_nameservice::NameServicePublisher>
        )
    };
    let mut writer = FlureeBuilder::memory().build_with(storage.clone(), mode());
    let (worker, indexer) = BackgroundIndexerWorker::new(
        writer.backend().clone(),
        ns.clone(),
        IndexerConfig::default().with_ledger_config_provider(writer.ledger_config_provider()),
    );
    tokio::spawn(worker.run());
    writer.set_indexing_mode(IndexingMode::Background(indexer));
    let ledger = support::genesis_ledger_for_fluree(&writer, LEDGER).await;
    let config = format!(
        r"@prefix f: <https://ns.flur.ee/db#> .
        GRAPH <urn:fluree:{LEDGER}#config> {{
            <urn:config:main> a f:LedgerConfig ; f:fullTextDefaults <urn:config:ft> .
            <urn:config:ft> a f:FullTextDefaults ; f:property <urn:config:ft:name> .
            <urn:config:ft:name> a f:FullTextProperty ; f:target <http://example.org/name> .
        }}"
    );
    let config = writer.stage_owned(ledger).upsert_turtle(&config);
    let mut ledger = config.execute().await.expect("config").ledger;
    let names = |of: &str| -> String {
        let name = |i| {
            format!("<http://example.org/{of}{i}> <http://example.org/name> \"street {i}\" .\n")
        };
        (0..BUILDS).map(name).collect()
    };
    writer
        .reindex(LEDGER, ReindexOptions::default())
        .await
        .expect("first index");
    for line in names("a").lines() {
        ledger = writer.ledger(LEDGER).await.expect("ledger");
        let insert = writer.stage_owned(ledger).insert_turtle(line);
        ledger = insert.execute().await.expect("insert").ledger;
        let built = writer.trigger_index(LEDGER, Default::default()).await;
        built.expect("index");
    }
    drop(ledger);
    // Others of the same names, no index holds yet.
    let ledger = writer.ledger(LEDGER).await.expect("ledger");
    let others = names("b");
    let insert = writer.stage_owned(ledger).insert_turtle(&others);
    insert.execute().await.expect("insert");

    // A server that has read nothing.
    let reader = FlureeBuilder::memory().build_with(storage.clone(), mode());
    let db = reader.db(LEDGER).await.expect("load");
    storage.most.store(0, Relaxed);
    let search = "SELECT ?s ?score WHERE { ?s <http://example.org/name> ?n . \
        BIND(fulltext(?n, \"street\") AS ?score) FILTER(?score > 0) } ORDER BY DESC(?score) LIMIT 100";
    let found = reader.query(&db, search).await.expect("search");
    assert_eq!(found.row_count(), 2 * BUILDS);
    let most = storage.most.load(Relaxed);
    assert!(most >= BUILDS / 2, "{most} at once");
}
