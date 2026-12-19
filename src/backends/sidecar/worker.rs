use std::net::TcpListener;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;

use crate::config::ModelConfig;
use crate::inference::InferenceError;

const HEALTH_POLL_INTERVAL: Duration = Duration::from_millis(100);
const PORT_BIND_ATTEMPTS: u8 = 3;
const HEALTH_PROBE_TIMEOUT: Duration = Duration::from_secs(1);

/// Spawns and health-checks a worker, returning its loopback base URL plus a
/// shutdown/liveness handle. Production launches a sidecar server binary; tests
/// inject a local HTTP stub so no model weights are required.
#[async_trait]
pub trait WorkerLauncher: Send + Sync {
    async fn launch(&self, config: &ModelConfig) -> Result<Box<dyn WorkerHandle>, InferenceError>;
}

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

/// Describes how to spawn a specific sidecar HTTP server for a model.
pub trait SidecarCommandSpec: Send + Sync {
    fn server_name(&self) -> &'static str;
    fn default_startup_timeout_secs(&self) -> u64;
    fn build_command(&self, config: &ModelConfig, port: u16) -> Command;
}

pub struct SidecarProcessLauncher<S: SidecarCommandSpec> {
    client: reqwest::Client,
    spec: S,
}

impl<S: SidecarCommandSpec> SidecarProcessLauncher<S> {
    pub fn new(spec: S) -> Self {
        Self {
            client: reqwest::Client::new(),
            spec,
        }
    }
}

#[async_trait]
impl<S: SidecarCommandSpec> WorkerLauncher for SidecarProcessLauncher<S> {
    async fn launch(&self, config: &ModelConfig) -> Result<Box<dyn WorkerHandle>, InferenceError> {
        let server_name = self.spec.server_name();
        let timeout_secs = config
            .startup_timeout_secs
            .unwrap_or_else(|| self.spec.default_startup_timeout_secs());

        for attempt in 1..=PORT_BIND_ATTEMPTS {
            let port = reserve_ephemeral_port()?;
            let mut command = self.spec.build_command(config, port);
            let program = command.get_program().to_os_string();
            command
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::piped());
            // std Command has no kill_on_drop; a drop during launch must kill the process.
            let mut command = tokio::process::Command::from(command);
            let mut child = command.kill_on_drop(true).spawn().map_err(|e| {
                InferenceError::BackendError(format!(
                    "Failed to start {} at {:?}: {}",
                    server_name, program, e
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
                        "{} exited during startup with status {:?}: {}",
                        server_name, status, stderr
                    )));
                }

                let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
                if remaining.is_zero() {
                    return startup_timeout(server_name, child, stderr_capture, timeout_secs).await;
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
                        return startup_timeout(server_name, child, stderr_capture, timeout_secs)
                            .await;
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
                    return startup_timeout(server_name, child, stderr_capture, timeout_secs).await;
                }
                tokio::time::sleep(HEALTH_POLL_INTERVAL.min(remaining)).await;
            }
        }

        Err(InferenceError::BackendError(format!(
            "{} exited during startup: address already in use",
            server_name
        )))
    }
}

async fn startup_timeout(
    server_name: &str,
    mut child: tokio::process::Child,
    stderr_capture: StderrCapture,
    timeout_secs: u64,
) -> Result<Box<dyn WorkerHandle>, InferenceError> {
    let _ = child.kill().await;
    let stderr = stderr_capture.finish().await;
    Err(InferenceError::BackendError(format!(
        "{} failed to become ready within {}s: {}",
        server_name, timeout_secs, stderr
    )))
}

// shortcut: bind retries cover the reserve-then-release collision but do not remove it; upgrade if sidecars gain port-0 auto-assign
fn reserve_ephemeral_port() -> Result<u16, InferenceError> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    Ok(listener.local_addr()?.port())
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
