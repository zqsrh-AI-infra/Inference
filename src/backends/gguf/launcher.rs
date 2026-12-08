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

/// Spawns and health-checks a worker, returning its loopback base URL plus a
/// shutdown/liveness handle. Production launches `llama-server`; tests inject a
/// local HTTP stub so no GGUF file is required.
#[async_trait]
pub trait WorkerLauncher: Send + Sync {
    async fn launch(&self, config: &ModelConfig) -> Result<Box<dyn WorkerHandle>, InferenceError>;
}

pub trait WorkerHandle: Send + Sync {
    fn base_url(&self) -> &str;
    fn terminate(&mut self);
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
        let port = reserve_ephemeral_port()?;
        let context_size = config.max_sequence_length.unwrap_or(DEFAULT_CONTEXT_SIZE).max(1);
        let gpu_layers = derive_gpu_layers(config);

        let mut command = build_llama_server_command(&bin, config, port, context_size, gpu_layers);
        let mut child = command
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| {
                InferenceError::BackendError(format!(
                    "Failed to start llama-server at {:?}: {}",
                    bin, e
                ))
            })?;

        let stderr_capture = spawn_stderr_reader(&mut child);

        let base_url = format!("http://127.0.0.1:{}", port);
        let health_url = format!("{}/health", base_url);
        let timeout_secs = config
            .startup_timeout_secs
            .unwrap_or(DEFAULT_STARTUP_TIMEOUT_SECS);
        let deadline = tokio::time::Instant::now() + Duration::from_secs(timeout_secs);

        loop {
            if let Some(status) = child.try_wait()? {
                let stderr = captured_text(&stderr_capture);
                return Err(InferenceError::BackendError(format!(
                    "llama-server exited during startup with status {:?}: {}",
                    status, stderr
                )));
            }

            let ready = match self.client.get(&health_url).send().await {
                Ok(response) => response.status() == reqwest::StatusCode::OK,
                Err(_) => false,
            };

            if ready {
                return Ok(Box::new(ProcessWorkerHandle {
                    base_url,
                    child: Some(child),
                }));
            }

            if tokio::time::Instant::now() >= deadline {
                break;
            }

            tokio::time::sleep(HEALTH_POLL_INTERVAL).await;
        }

        let stderr = captured_text(&stderr_capture);
        let _ = child.kill();
        let _ = child.wait();
        Err(InferenceError::BackendError(format!(
            "llama-server failed to become ready within {}s: {}",
            timeout_secs, stderr
        )))
    }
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

// shortcut: reserve-then-release has a tiny port race; llama-server has no
// port-0 auto-assign mode, so an OS-assigned ephemeral port is the next best.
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

fn spawn_stderr_reader(child: &mut std::process::Child) -> Arc<Mutex<String>> {
    let capture = Arc::new(Mutex::new(String::new()));
    let capture_for_thread = capture.clone();

    if let Some(stderr) = child.stderr.take() {
        std::thread::spawn(move || {
            use std::io::BufRead;
            let reader = std::io::BufReader::new(stderr);
            for line in reader.lines() {
                if let Ok(line) = line {
                    let mut guard = capture_for_thread.lock().unwrap();
                    append_capped(&mut guard, &line);
                }
            }
        });
    }

    capture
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
    child: Option<std::process::Child>,
}

impl ProcessWorkerHandle {
    fn kill_child(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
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
