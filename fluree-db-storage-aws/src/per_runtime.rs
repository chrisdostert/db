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
use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};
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
