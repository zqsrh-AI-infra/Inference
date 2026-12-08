use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use inference_gateway::api::create_router;
use inference_gateway::metrics::create_shared_metrics;
use inference_gateway::models::ModelManager;
use inference_gateway::scheduler::Scheduler;
use tower::ServiceExt;

const MODEL_ID: &str = "gguf-smoke";
const DEFAULT_GGUF: &str =
    "/Users/z/.lmstudio/models/lmstudio-community/gemma-4-E4B-it-GGUF/gemma-4-E4B-it-Q4_K_M.gguf";

fn smoke_model_path() -> PathBuf {
    std::env::var("GGUF_SMOKE_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(DEFAULT_GGUF))
}

fn smoke_router() -> (axum::Router, Arc<ModelManager>) {
    let model_manager = Arc::new(ModelManager::new());
    let scheduler = Arc::new(Scheduler::new(model_manager.clone()));
    let metrics = create_shared_metrics();
    let app = create_router(model_manager.clone(), scheduler, metrics);
    (app, model_manager)
}

async fn post(app: &axum::Router, uri: &str, body: String) -> (StatusCode, String) {
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(uri)
                .header("content-type", "application/json")
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .unwrap();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

fn load_body(path: &Path) -> String {
    serde_json::json!({
        "config": {
            "id": MODEL_ID,
            "name": "GGUF smoke",
            "backend": "Gguf",
            "path": path,
            "capabilities": ["chat"],
            "load_policy": "lazy",
            "max_sequence_length": 2048,
            "inference_timeout_secs": 120,
            "startup_timeout_secs": 180,
            "use_gpu": true
        }
    })
    .to_string()
}

fn chat_body() -> String {
    serde_json::json!({
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": "Reply with hello."}],
        "temperature": 0,
        "max_tokens": 16
    })
    .to_string()
}

fn process_table() -> Vec<(u32, u32, String)> {
    let output = std::process::Command::new("ps")
        .args(["-ax", "-o", "pid=,ppid=,command="])
        .output()
        .expect("ps must be available to observe sidecar teardown");
    assert!(
        output.status.success(),
        "ps failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter_map(|line| {
            let mut parts = line.split_whitespace();
            let pid = parts.next()?.parse().ok()?;
            let ppid = parts.next()?.parse().ok()?;
            let command = parts.collect::<Vec<_>>().join(" ");
            Some((pid, ppid, command))
        })
        .collect()
}

fn descendants_of(root: u32) -> Vec<(u32, String)> {
    let mut children: std::collections::HashMap<u32, Vec<(u32, String)>> =
        std::collections::HashMap::new();
    for (pid, ppid, command) in process_table() {
        children.entry(ppid).or_default().push((pid, command));
    }
    let mut out = Vec::new();
    let mut stack = vec![root];
    while let Some(parent) = stack.pop() {
        if let Some(kids) = children.get(&parent) {
            for (pid, command) in kids {
                out.push((*pid, command.clone()));
                stack.push(*pid);
            }
        }
    }
    out
}

fn command_basename(command: &str) -> String {
    command
        .split_whitespace()
        .next()
        .unwrap_or(command)
        .rsplit('/')
        .next()
        .unwrap_or(command)
        .to_string()
}

/// shortcut: only children of this test are visible, upgrade if llama-server is spawned detached
struct ReapGuard {
    pids: Vec<u32>,
    basenames: HashSet<String>,
    armed: bool,
}

impl ReapGuard {
    fn new() -> Self {
        Self {
            pids: Vec::new(),
            basenames: HashSet::new(),
            armed: true,
        }
    }

    fn record(&mut self, spawned: &[(u32, String)]) {
        self.pids = spawned.iter().map(|(pid, _)| *pid).collect();
        self.basenames = spawned
            .iter()
            .map(|(_, command)| command_basename(command))
            .collect();
    }

    async fn leftovers(&self) -> Vec<String> {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        let alive = loop {
            let table = process_table();
            let alive: Vec<u32> = self
                .pids
                .iter()
                .copied()
                .filter(|pid| table.iter().any(|(candidate, _, _)| candidate == pid))
                .collect();
            if alive.is_empty() || tokio::time::Instant::now() >= deadline {
                break alive;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        };
        let mut leftovers: Vec<String> = alive
            .iter()
            .map(|pid| format!("pid {pid} still alive"))
            .collect();
        for (pid, command) in descendants_of(std::process::id()) {
            if self.basenames.contains(&command_basename(&command)) {
                leftovers.push(format!("child {pid} still running: {command}"));
            }
        }
        leftovers
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ReapGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut pids = self.pids.clone();
        for (pid, command) in descendants_of(std::process::id()) {
            if self.basenames.contains(&command_basename(&command)) {
                pids.push(pid);
            }
        }
        for pid in pids {
            let _ = std::process::Command::new("kill")
                .args(["-KILL", &pid.to_string()])
                .status();
        }
    }
}

async fn chat_through_gateway(
    app: &axum::Router,
    path: &Path,
    reap: &mut ReapGuard,
) -> Result<(), String> {
    let (status, body) = post(app, "/api/v1/models/load", load_body(path)).await;
    if status != StatusCode::OK {
        return Err(format!("load failed: {status} {body}"));
    }

    let before: HashSet<u32> = descendants_of(std::process::id())
        .into_iter()
        .map(|(pid, _)| pid)
        .collect();
    let (status, body) = post(app, "/api/v1/chat/completions", chat_body()).await;
    let spawned: Vec<(u32, String)> = descendants_of(std::process::id())
        .into_iter()
        .filter(|(pid, _)| !before.contains(pid))
        .collect();
    reap.record(&spawned);

    if status != StatusCode::OK {
        return Err(format!(
            "chat failed within configured timeout: {status} {body}"
        ));
    }
    if spawned.is_empty() {
        return Err(
            "chat succeeded but this test spawned no child; cannot prove llama-server teardown"
                .to_string(),
        );
    }

    let json: serde_json::Value = serde_json::from_str(&body)
        .map_err(|err| format!("chat body was not json: {err}: {body}"))?;
    let content = json["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("");
    if content.trim().is_empty() || !content.chars().any(|ch| ch.is_alphanumeric()) {
        return Err(format!("expected a non-empty coherent reply, got {body}"));
    }
    let prompt_tokens = json["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
    let completion_tokens = json["usage"]["completion_tokens"].as_u64().unwrap_or(0);
    if prompt_tokens == 0 || completion_tokens == 0 {
        return Err(format!(
            "expected non-zero prompt_tokens and completion_tokens, got {body}"
        ));
    }
    Ok(())
}

#[ignore = "opt-in real llama-server smoke; skips if the GGUF file is absent"]
#[tokio::test]
async fn real_llama_server_chat_returns_tokens_and_unload_reaps_child() {
    let path = smoke_model_path();
    if !path.exists() {
        eprintln!(
            "skipping gguf smoke: model file absent at {} (override with GGUF_SMOKE_MODEL)",
            path.display()
        );
        return;
    }

    let (app, manager) = smoke_router();
    let mut reap = ReapGuard::new();
    let chat = chat_through_gateway(&app, &path, &mut reap).await;

    let (unload_status, unload_body) = post(
        &app,
        "/api/v1/models/unload",
        serde_json::json!({"model_id": MODEL_ID}).to_string(),
    )
    .await;
    let shutdown = manager.shutdown().await;
    let leftovers = reap.leftovers().await;
    if leftovers.is_empty() {
        reap.disarm();
    }

    assert!(
        leftovers.is_empty(),
        "spawned llama-server child still present after unload and shutdown: {leftovers:?}"
    );
    chat.expect("gateway chat against real llama-server");
    assert_eq!(
        unload_status,
        StatusCode::OK,
        "unload failed: {unload_body}"
    );
    shutdown.expect("manager shutdown");
}

#[test]
fn default_cargo_test_skips_gguf_smoke_without_a_model_file() {
    let src = include_str!("test_gguf_smoke.rs");
    let marker = "async fn real_llama_server_chat_returns_tokens_and_unload_reaps_child";
    let at = src.find(marker).expect("smoke test renamed");
    let header = &src[at.saturating_sub(400)..at];
    assert!(
        header.contains("#[ignore"),
        "smoke test must stay ignored so cargo test does not load a GGUF"
    );
    assert!(
        src.contains("if !path.exists()"),
        "smoke test must skip when the GGUF path is absent"
    );

    let hyphen = ["llama", "rs"].join("-");
    let under = ["llama", "rs"].join("_");
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut pending = vec![
        root.join("Cargo.toml"),
        root.join("Cargo.lock"),
        root.join("src"),
        root.join("tests"),
    ];
    while let Some(path) = pending.pop() {
        if path.is_dir() {
            for entry in std::fs::read_dir(&path).unwrap() {
                pending.push(entry.unwrap().path());
            }
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        assert!(
            !text.contains(&hyphen) && !text.contains(&under),
            "removed crate reference reintroduced in {}",
            path.display()
        );
    }
}
