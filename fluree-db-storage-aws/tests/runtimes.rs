//! One storage, called from several runtimes: what one runtime does never
//! holds up another's requests.

use fluree_db_core::StorageWrite;
use fluree_db_storage_aws::{sdk_config, S3Config, S3Storage};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::mpsc;
use std::time::Duration;
use tokio::runtime::{Builder, Runtime};

/// An S3 that takes every write, on threads of its own. A write to a key
/// naming "held" is reported on `seen`, then answered once `answer` says.
fn s3(seen: mpsc::Sender<()>, answer: mpsc::Receiver<()>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let answer = std::sync::Arc::new(std::sync::Mutex::new(answer));
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let (mut stream, seen, answer) = (stream.unwrap(), seen.clone(), answer.clone());
            std::thread::spawn(move || {
                let mut requests = BufReader::new(stream.try_clone().unwrap());
                loop {
                    let (mut length, mut held, mut line) = (0, false, String::new());
                    loop {
                        line.clear();
                        if requests.read_line(&mut line).unwrap_or(0) == 0 {
                            return;
                        }
                        let header = line.trim().to_ascii_lowercase();
                        held |= header.starts_with("put ") && header.contains("held");
                        if let Some(n) = header.strip_prefix("content-length: ") {
                            length = n.parse().unwrap();
                        }
                        if header.is_empty() {
                            break;
                        }
                    }
                    requests.read_exact(&mut vec![0; length]).unwrap();
                    if held {
                        seen.send(()).unwrap();
                        answer.lock().unwrap().recv().unwrap();
                    }
                    stream
                        .write_all(b"HTTP/1.1 200 OK\r\nETag: \"e\"\r\nContent-Length: 0\r\n\r\n")
                        .unwrap();
                }
            });
        }
    });
    url
}

fn runtime() -> Runtime {
    Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .unwrap()
}

/// Keep `runtime`'s one worker until the sender returned is dropped.
fn stall(runtime: &Runtime) -> mpsc::Sender<()> {
    let (release, held) = mpsc::channel::<()>();
    let (started, starts) = mpsc::channel();
    runtime.spawn(async move {
        started.send(()).unwrap();
        let _ = held.recv();
    });
    starts.recv().unwrap();
    release
}

async fn storage(endpoint: String, at_once: usize) -> S3Storage {
    std::env::set_var("AWS_ACCESS_KEY_ID", "testing");
    std::env::set_var("AWS_SECRET_ACCESS_KEY", "testing");
    std::env::set_var("AWS_REGION", "us-east-1");
    let config = S3Config {
        bucket: "b".into(),
        endpoint: Some(endpoint),
        force_path_style: Some(true),
        max_concurrent_requests: Some(at_once),
        ..S3Config::default()
    };
    S3Storage::new(&sdk_config().await, config).await.unwrap()
}

/// Whether `storage` takes a write from `runtime` in good time.
fn writes(runtime: &Runtime, storage: &S3Storage) -> bool {
    let write = async { storage.write_bytes("fluree:s3://mine", b"x").await.unwrap() };
    runtime.block_on(async {
        tokio::time::timeout(Duration::from_secs(5), write)
            .await
            .is_ok()
    })
}

/// A connection is driven by the runtime that opened it, so one another
/// runtime opened answers only as fast as that runtime is run.
#[test]
fn a_request_never_waits_on_a_connection_another_runtime_opened() {
    let (urgent, idle) = (runtime(), runtime());
    let url = s3(mpsc::channel().0, mpsc::channel().1);
    let storage = urgent.block_on(storage(url, 32));
    assert!(writes(&idle, &storage), "opens a connection, and leaves it");
    let _stalled = stall(&idle);
    assert!(
        writes(&urgent, &storage),
        "waited on the other's connection"
    );
}

/// Nor for a turn that a request of another runtime holds.
#[test]
fn a_request_never_waits_for_a_turn_another_runtime_holds() {
    let (urgent, idle) = (runtime(), runtime());
    let (seen, sees) = mpsc::channel();
    let (_answer, answers) = mpsc::channel();
    let storage = urgent.block_on(storage(s3(seen, answers), 1));
    let theirs = storage.clone();
    idle.spawn(async move { theirs.write_bytes("fluree:s3://held", b"x").await });
    sees.recv().unwrap();
    assert!(writes(&urgent, &storage), "waited for the other's turn");
}
