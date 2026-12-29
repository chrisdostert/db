//! What each Tokio runtime calling AWS has to itself.
//!
//! A process may run work of different urgency on runtimes of their own,
//! whose threads the system runs by priority. A pooled connection is driven
//! by the runtime that opened it, and a semaphore's permit is given back by
//! the runtime that took it. Shared between runtimes, an urgent request
//! waits on either until the least urgent runtime is next run.

use aws_smithy_http_client::{proxy::ProxyConfig, tls, Builder, ConnectorBuilder};
use aws_smithy_runtime_api::client::http::{
    HttpClient, HttpConnectorSettings, SharedHttpClient, SharedHttpConnector,
};
use aws_smithy_runtime_api::client::runtime_components::RuntimeComponents;
use aws_smithy_types::retry::RetryConfig;
use aws_smithy_types::timeout::TimeoutConfig;
use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};
use std::time::Duration;
use tokio::runtime::{Handle, Id};

/// One `T` for each runtime that asks, kept as long as this is.
pub(crate) struct PerRuntime<T> {
    make: Box<dyn Fn() -> T + Send + Sync>,
    made: Mutex<HashMap<Option<Id>, T>>,
}

impl<T: Clone> PerRuntime<T> {
    pub(crate) fn new(make: impl Fn() -> T + Send + Sync + 'static) -> Self {
        Self {
            make: Box::new(make),
            made: Mutex::default(),
        }
    }

    /// The calling runtime's.
    pub(crate) fn get(&self) -> T {
        let runtime = Handle::try_current().ok().map(|h| h.id());
        let mut made = self.made.lock().unwrap_or_else(PoisonError::into_inner);
        made.entry(runtime).or_insert_with(&self.make).clone()
    }
}

/// The SDK's default HTTPS client, one for each runtime calling.
struct Connections(PerRuntime<SharedHttpClient>);

impl std::fmt::Debug for Connections {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Connections")
    }
}

impl HttpClient for Connections {
    fn http_connector(
        &self,
        settings: &HttpConnectorSettings,
        components: &RuntimeComponents,
    ) -> SharedHttpConnector {
        self.0.get().http_connector(settings, components)
    }
}

/// The AWS SDK's configuration, as the environment has it, for clients that
/// several runtimes share: each runtime's requests go over connections it
/// opened.
pub async fn sdk_config() -> aws_config::SdkConfig {
    let connections = Connections(PerRuntime::new(|| {
        Builder::new().build_with_connector_fn(|settings, components| {
            let mut connector = ConnectorBuilder::default()
                .tls_provider(tls::Provider::Rustls(
                    tls::rustls_provider::CryptoMode::AwsLc,
                ))
                .proxy_config(ProxyConfig::from_env());
            connector.set_connector_settings(settings.cloned());
            connector.set_sleep_impl(components.and_then(RuntimeComponents::sleep_impl));
            connector.build()
        })
    }));
    aws_config::defaults(aws_config::BehaviorVersion::latest())
        .http_client(SharedHttpClient::new(connections))
        .load()
        .await
}

/// How long a connection in a region may take to open, its TLS handshake
/// included: it takes a few milliseconds, and one that hangs is given up for
/// another. The SDK's 3.1 s would be the wait of whoever reads.
const CONNECT: Duration = Duration::from_millis(250);
/// How often a request is tried: more than the SDK's 3, as each connection
/// that isn't open in time (a busy host's too) takes one.
const ATTEMPTS: u32 = 5;

/// `config` for a store in the caller's own region, whose readers wait on it.
pub fn in_region(config: aws_config::SdkConfig) -> aws_config::SdkConfig {
    config
        .into_builder()
        .timeout_config(TimeoutConfig::builder().connect_timeout(CONNECT).build())
        .retry_config(RetryConfig::standard().with_max_attempts(ATTEMPTS))
        .build()
}

#[cfg(all(test, feature = "s3"))]
mod tests {
    use super::*;
    use aws_sdk_s3::config::{Builder as S3Builder, Credentials, Region};
    use std::time::Instant;
    use tokio::net::TcpListener;

    /// A connection that hangs is given up for another, soon enough that no
    /// reader waits the SDK's 3.1 s for the first.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_connection_that_hangs_is_soon_given_up_for_another() {
        let silent = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("https://{}", silent.local_addr().unwrap());
        let taken = tokio::spawn(async move {
            let mut opened = Vec::new();
            while opened.len() < ATTEMPTS as usize {
                opened.push((silent.accept().await.unwrap().0, Instant::now()));
            }
            opened.into_iter().map(|(_, at)| at).collect::<Vec<_>>()
        });
        let config = S3Builder::from(&in_region(sdk_config().await))
            .region(Region::new("us-east-1"))
            .credentials_provider(Credentials::new("id", "secret", None, None, "test"))
            .endpoint_url(endpoint)
            .force_path_style(true)
            .build();
        let began = Instant::now();
        let asked = aws_sdk_s3::Client::from_conf(config)
            .head_bucket()
            .bucket("b")
            .send()
            .await;
        assert!(asked.is_err());
        let taken = taken.await.unwrap();
        assert!(
            taken[1] - began < Duration::from_millis(3100),
            "the second attempt came after {:?}",
            taken[1] - began
        );
    }

    /// A request S3 takes and never answers is made again, on another
    /// connection, rather than waited on.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_request_that_is_never_answered_is_made_again() {
        use fluree_db_core::StorageRead;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let s3 = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}", s3.local_addr().unwrap());
        tokio::spawn(async move {
            let (_unanswered, _) = s3.accept().await.unwrap();
            let (mut answered, _) = s3.accept().await.unwrap();
            let mut request = [0; 4096];
            let _ = answered.read(&mut request).await.unwrap();
            let answer = b"HTTP/1.1 200 OK\r\ncontent-length: 4\r\n\r\nblob";
            answered.write_all(answer).await.unwrap();
            std::future::pending::<()>().await;
        });
        let sdk = in_region(sdk_config().await)
            .into_builder()
            .region(Region::new("us-east-1"))
            .credentials_provider(aws_sdk_s3::config::SharedCredentialsProvider::new(
                Credentials::new("id", "secret", None, None, "test"),
            ))
            .build();
        let config = crate::S3Config {
            bucket: "b".into(),
            endpoint: Some(endpoint),
            force_path_style: Some(true),
            ..Default::default()
        };
        let store = crate::S3Storage::new(&sdk, config).await.unwrap();
        let began = Instant::now();
        let read = store.read_bytes("fluree:s3://blob").await.unwrap();
        assert_eq!(read, b"blob");
        assert!(
            began.elapsed() < Duration::from_secs(10),
            "{:?}",
            began.elapsed()
        );
    }

    /// A thread that blocks on a read has a turn, though its own task's other
    /// reads, not polled until it is free again, hold every turn there is.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_blocked_thread_reads_though_its_task_holds_every_turn() {
        use fluree_db_core::blocked::blocked_on;
        use fluree_db_core::StorageRead;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let s3 = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}", s3.local_addr().unwrap());
        tokio::spawn(async move {
            loop {
                let (mut asked, _) = s3.accept().await.unwrap();
                tokio::spawn(async move {
                    let mut request = [0; 4096];
                    while asked.read(&mut request).await.is_ok_and(|n| n > 0) {
                        let answer = b"HTTP/1.1 200 OK\r\ncontent-length: 4\r\n\r\nblob";
                        asked.write_all(answer).await.unwrap();
                    }
                });
            }
        });
        let sdk = in_region(sdk_config().await)
            .into_builder()
            .region(Region::new("us-east-1"))
            .credentials_provider(aws_sdk_s3::config::SharedCredentialsProvider::new(
                Credentials::new("id", "secret", None, None, "test"),
            ))
            .build();
        let config = crate::S3Config {
            bucket: "b".into(),
            endpoint: Some(endpoint),
            force_path_style: Some(true),
            max_concurrent_requests: Some(1),
            ..Default::default()
        };
        let store = crate::S3Storage::new(&sdk, config).await.unwrap();
        let mut polled = std::pin::pin!(store.read_bytes("fluree:s3://a"));
        let begun = tokio::time::timeout(Duration::ZERO, polled.as_mut()).await;
        assert!(begun.is_err(), "it holds the one turn");
        let blocked = tokio::task::block_in_place(|| {
            let read =
                tokio::time::timeout(Duration::from_secs(10), store.read_bytes("fluree:s3://b"));
            blocked_on(|| Handle::current().block_on(read))
        });
        assert_eq!(blocked.expect("no turn").unwrap(), b"blob");
        assert_eq!(polled.await.unwrap(), b"blob");
    }
}
