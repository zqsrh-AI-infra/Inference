use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;

use crate::config::{DeviceType, ModelConfig};
use crate::inference::{Capability, InferenceError};

const DEFAULT_STARTUP_TIMEOUT_SECS: u64 = 30;
const DEFAULT_CONTEXT_SIZE: usize = 2048;
const OFFLOAD_ALL_LAYERS: usize = 999;
const HEALTH_POLL_INTERVAL: Duration = Duration::from_millis(100);
const PORT_BIND_ATTEMPTS: u8 = 3;

/// Spawns and health-checks a worker, returning its loopback base URL plus a
/// shutdown/liveness handle. Production launches `llama-server`; tests inject a
/// local HTTP stub so no GGUF file is required.
#[async_trait]
pub trait WorkerLauncher: Send + Sync {
    async fn launch(&self, config: &ModelConfig) -> Result<Box<dyn WorkerHandle>, InferenceError>;
}

const HEALTH_PROBE_TIMEOUT: Duration = Duration::from_secs(1);

#[async_trait]
pub trait WorkerHandle: Send + Sync {
    fn base_url(&self) -> &str;
    fn terminate(&mut self);

    /// Liveness probe run before a cached worker is reused. The default asks
    /// the worker's `/health` endpoint; test doubles may override it.
    async fn is_healthy(&self) -> bool {
        static CLIENT: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
        let client = CLIENT.get_or_init(reqwest::Client::new);
        let url = format!("{}/health", self.base_url().trim_end_matches('/'));
        match tokio::time::timeout(HEALTH_PROBE_TIMEOUT, client.get(&url).send()).await {
            Ok(Ok(response)) => response.status() == reqwest::StatusCode::OK,
            _ => false,
        }
    }
}

pub struct ProcessWorkerLauncher {
    client: reqwest::Client,
}

impl ProcessWorkerLauncher {
    pub fn new() -> Self {
        Self {
            client: reqwest::Client::new(),
        }
    }
}

impl Default for ProcessWorkerLauncher {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl WorkerLauncher for ProcessWorkerLauncher {
    async fn launch(&self, config: &ModelConfig) -> Result<Box<dyn WorkerHandle>, InferenceError> {
        let bin = resolve_llama_server_bin(config);
        let context_size = config
            .max_sequence_length
            .unwrap_or(DEFAULT_CONTEXT_SIZE)
            .max(1);
        let gpu_layers = derive_gpu_layers(config);
        let timeout_secs = config
            .startup_timeout_secs
            .unwrap_or(DEFAULT_STARTUP_TIMEOUT_SECS);

        for attempt in 1..=PORT_BIND_ATTEMPTS {
            let port = reserve_ephemeral_port()?;
            let mut command =
                build_llama_server_command(&bin, config, port, context_size, gpu_layers);
            command
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::piped());
            // std Command has no kill_on_drop; a drop during launch must kill the process.
            let mut command = tokio::process::Command::from(command);
            let mut child = command.kill_on_drop(true).spawn().map_err(|e| {
                InferenceError::BackendError(format!(
                    "Failed to start llama-server at {:?}: {}",
                    bin, e
                ))
            })?;

            let stderr_capture = spawn_stderr_reader(child.stderr.take());
            let base_url = format!("http://127.0.0.1:{}", port);
            let health_url = format!("{}/health", base_url);
            let deadline = tokio::time::Instant::now() + Duration::from_secs(timeout_secs);

            loop {
                if let Some(status) = child.try_wait()? {
                    let stderr = stderr_capture.finish().await;
                    if address_in_use(&stderr) && attempt < PORT_BIND_ATTEMPTS {
                        break;
                    }
                    return Err(InferenceError::BackendError(format!(
                        "llama-server exited during startup with status {:?}: {}",
                        status, stderr
                    )));
                }

                let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
                if remaining.is_zero() {
                    return startup_timeout(child, stderr_capture, timeout_secs).await;
                }

                // 503 and other non-200s are still starting. A stalled send
                // must not outlive the startup deadline.
                let ready = match tokio::time::timeout(
                    remaining,
                    self.client.get(&health_url).send(),
                )
                .await
                {
                    Ok(Ok(response)) => response.status() == reqwest::StatusCode::OK,
                    Ok(Err(_)) => false,
                    Err(_) => {
                        return startup_timeout(child, stderr_capture, timeout_secs).await;
                    }
                };

                if ready {
                    return Ok(Box::new(ProcessWorkerHandle {
                        base_url,
                        child: Some(child),
                    }));
                }

                let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
                if remaining.is_zero() {
                    return startup_timeout(child, stderr_capture, timeout_secs).await;
                }
                tokio::time::sleep(HEALTH_POLL_INTERVAL.min(remaining)).await;
            }
        }

        Err(InferenceError::BackendError(
            "llama-server exited during startup: address already in use".to_string(),
        ))
    }
}

async fn startup_timeout(
    mut child: tokio::process::Child,
    stderr_capture: StderrCapture,
    timeout_secs: u64,
) -> Result<Box<dyn WorkerHandle>, InferenceError> {
    let _ = child.kill().await;
    let stderr = stderr_capture.finish().await;
    Err(InferenceError::BackendError(format!(
        "llama-server failed to become ready within {}s: {}",
        timeout_secs, stderr
    )))
}

/// Build the llama-server command for a model. Embedding-capable models get
/// `--embeddings`; chat-only models do not.
pub fn build_llama_server_command(
    bin: &Path,
    config: &ModelConfig,
    port: u16,
    context_size: usize,
    gpu_layers: usize,
) -> Command {
    let mut command = Command::new(bin);
    command
        .arg("-m")
        .arg(&config.path)
        .arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg(port.to_string())
        .arg("--ctx-size")
        .arg(context_size.to_string())
        .arg("--n-gpu-layers")
        .arg(gpu_layers.to_string())
        .arg("--jinja");

    if config.capabilities.contains(&Capability::Embedding) {
        command.arg("--embeddings");
    }

    command
}

fn resolve_llama_server_bin(config: &ModelConfig) -> PathBuf {
    config
        .llama_server_bin
        .clone()
        .or_else(|| std::env::var("LLAMA_SERVER_BIN").ok().map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("llama-server"))
}

// shortcut: bind retries cover the reserve-then-release collision but do not remove it; upgrade if llama-server gains port-0 auto-assign
fn reserve_ephemeral_port() -> Result<u16, InferenceError> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    Ok(listener.local_addr()?.port())
}

fn derive_gpu_layers(config: &ModelConfig) -> usize {
    if let Some(layers) = config.gpu_layers {
        return layers;
    }
    if config.use_gpu {
        return OFFLOAD_ALL_LAYERS;
    }
    match config.device.device_type {
        DeviceType::Metal | DeviceType::Cuda => OFFLOAD_ALL_LAYERS,
        _ => 0,
    }
}

struct StderrCapture {
    text: Arc<Mutex<String>>,
    task: tokio::task::JoinHandle<()>,
}

impl StderrCapture {
    async fn finish(self) -> String {
        let _ = self.task.await;
        captured_text(&self.text)
    }
}

fn spawn_stderr_reader(stderr: Option<tokio::process::ChildStderr>) -> StderrCapture {
    let text = Arc::new(Mutex::new(String::new()));
    let text_for_task = text.clone();
    let task = tokio::spawn(async move {
        let Some(stderr) = stderr else {
            return;
        };
        use tokio::io::{AsyncBufReadExt, BufReader};
        let mut lines = BufReader::new(stderr).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            let mut guard = text_for_task.lock().unwrap();
            append_capped(&mut guard, &line);
        }
    });
    StderrCapture { text, task }
}

fn address_in_use(stderr: &str) -> bool {
    let lower = stderr.to_ascii_lowercase();
    lower.contains("address already in use") || lower.contains("address is in use")
}

fn append_capped(target: &mut String, line: &str) {
    target.push_str(line);
    target.push('\n');

    const MAX_LEN: usize = 16 * 1024;
    if target.len() > MAX_LEN {
        let mut cut = target.len() - MAX_LEN;
        while cut > 0 && !target.is_char_boundary(cut) {
            cut -= 1;
        }
        target.drain(..cut);
    }
}

fn captured_text(capture: &Arc<Mutex<String>>) -> String {
    capture
        .lock()
        .map(|guard| guard.clone())
        .unwrap_or_default()
}

pub struct ProcessWorkerHandle {
    base_url: String,
    child: Option<tokio::process::Child>,
}

impl ProcessWorkerHandle {
    fn kill_child(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.start_kill();
            while matches!(child.try_wait(), Ok(None)) {
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }
}

impl WorkerHandle for ProcessWorkerHandle {
    fn base_url(&self) -> &str {
        &self.base_url
    }

    fn terminate(&mut self) {
        self.kill_child();
    }
}

impl Drop for ProcessWorkerHandle {
    fn drop(&mut self) {
        self.kill_child();
    }
}
