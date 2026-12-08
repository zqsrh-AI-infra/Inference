use inference_gateway::backends::{BackendType, ModelBackend, ModelInfo};
use inference_gateway::inference::{
    Capability, InferenceError, InferenceRequest, InferenceResponse,
};
use std::sync::Arc;

pub struct TestBackend {
    model_info: ModelInfo,
    should_error: bool,
}

impl TestBackend {
    pub fn new(id: &str, capabilities: Vec<Capability>) -> Self {
        Self {
            model_info: ModelInfo {
                id: id.to_string(),
                name: id.to_string(),
                backend: BackendType::Onnx,
                capabilities,
                metadata: Default::default(),
            },
            should_error: false,
        }
    }

    pub fn with_error(mut self) -> Self {
        self.should_error = true;
        self
    }
}

#[async_trait::async_trait]
impl ModelBackend for TestBackend {
    async fn infer(&self, _request: InferenceRequest) -> Result<InferenceResponse, InferenceError> {
        if self.should_error {
            Err(InferenceError::ModelNotFound("test".to_string()))
        } else {
            Ok(InferenceResponse::Raw(
                inference_gateway::inference::RawResponse {
                    output: serde_json::json!({"test": "output"}),
                    metadata: Default::default(),
                },
            ))
        }
    }

    fn get_model_info(&self) -> ModelInfo {
        self.model_info.clone()
    }

    fn capabilities(&self) -> Vec<Capability> {
        self.model_info.capabilities.clone()
    }

    async fn warmup(&self) -> Result<(), InferenceError> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_model_backend_infer_success() {
        let backend = TestBackend::new("test-model", vec![Capability::Chat]);

        let request = InferenceRequest {
            model: "test-model".to_string(),
            input: serde_json::json!({"messages": [{"role": "user", "content": "hello"}]}),
            parameters: Default::default(),
        };

        let result = backend.infer(request).await;
        assert!(result.is_ok());
    }

    #[tokio::test]
    async fn test_model_backend_infer_with_error() {
        let backend = TestBackend::new("test-model", vec![Capability::Chat]).with_error();

        let request = InferenceRequest {
            model: "test-model".to_string(),
            input: serde_json::json!({}),
            parameters: Default::default(),
        };

        let result = backend.infer(request).await;
        assert!(result.is_err());
    }

    #[test]
    fn test_model_backend_get_info() {
        let backend = TestBackend::new("test-model", vec![Capability::Chat, Capability::Embedding]);

        let info = backend.get_model_info();
        assert_eq!(info.id, "test-model");
        assert_eq!(info.backend, BackendType::Onnx);
        assert!(info.capabilities.contains(&Capability::Chat));
        assert!(info.capabilities.contains(&Capability::Embedding));
    }

    #[test]
    fn test_model_backend_capabilities() {
        let capabilities = vec![Capability::Rerank, Capability::Classification];
        let backend = TestBackend::new("test-model", capabilities.clone());

        assert_eq!(backend.capabilities(), capabilities);
    }

    #[tokio::test]
    async fn test_model_backend_warmup() {
        let backend = TestBackend::new("test-model", vec![Capability::Chat]);
        let result = backend.warmup().await;
        assert!(result.is_ok());
    }

    #[tokio::test]
    async fn test_model_backend_shutdown_default_noop() {
        let backend = TestBackend::new("test-model", vec![Capability::Chat]);
        let result = backend.shutdown().await;
        assert!(result.is_ok());
    }

    #[test]
    fn test_llama_server_embedding_model_enables_embeddings_flag() {
        let config: inference_gateway::config::ModelConfig =
            serde_json::from_value(serde_json::json!({
                "id": "embed-model",
                "name": "Embed Model",
                "backend": "Gguf",
                "path": "/tmp/model.gguf",
                "capabilities": ["embedding"]
            }))
            .unwrap();

        let command = inference_gateway::backends::gguf::build_llama_server_command(
            std::path::Path::new("/usr/bin/llama-server"),
            &config,
            8080,
            2048,
            999,
        );
        let args: Vec<String> = command
            .get_args()
            .map(|a| a.to_string_lossy().to_string())
            .collect();

        assert!(args.iter().any(|a| a == "--embeddings"));
    }

    #[test]
    fn test_llama_server_chat_only_model_omits_embeddings_flag() {
        let config: inference_gateway::config::ModelConfig =
            serde_json::from_value(serde_json::json!({
                "id": "chat-model",
                "name": "Chat Model",
                "backend": "Gguf",
                "path": "/tmp/model.gguf",
                "capabilities": ["chat"]
            }))
            .unwrap();

        let command = inference_gateway::backends::gguf::build_llama_server_command(
            std::path::Path::new("/usr/bin/llama-server"),
            &config,
            8080,
            2048,
            999,
        );
        let args: Vec<String> = command
            .get_args()
            .map(|a| a.to_string_lossy().to_string())
            .collect();

        assert!(!args.iter().any(|a| a == "--embeddings"));
    }
}

mod launcher_startup {
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    use inference_gateway::backends::gguf::launcher::ProcessWorkerLauncher;
    use inference_gateway::backends::gguf::WorkerLauncher;
    use inference_gateway::config::ModelConfig;

    fn scratch_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "gguf-launch-{}-{}-{}",
            name,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_script(dir: &Path, name: &str, body: &str) -> PathBuf {
        let path = dir.join(name);
        std::fs::write(&path, body).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        path
    }

    fn config(bin: &Path, timeout_secs: u64) -> ModelConfig {
        serde_json::from_value(serde_json::json!({
            "id": "m",
            "name": "m",
            "backend": "Gguf",
            "path": "/tmp/model.gguf",
            "capabilities": ["chat"],
            "llama_server_bin": bin,
            "startup_timeout_secs": timeout_secs,
        }))
        .unwrap()
    }

    fn process_alive(pid: u32) -> bool {
        std::process::Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|status| status.success())
            .unwrap_or(false)
    }

    fn kill_pid(pid: u32) {
        let _ = std::process::Command::new("kill")
            .args(["-9", &pid.to_string()])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
    }

    #[tokio::test]
    async fn dropping_launch_kills_the_child() {
        let dir = scratch_dir("drop");
        let pid_file = dir.join("pid");
        let script = write_script(
            &dir,
            "sleep.sh",
            &format!(
                "#!/bin/sh\necho $$ > '{}'\nexec sleep 60\n",
                pid_file.display()
            ),
        );
        let launcher = ProcessWorkerLauncher::new();
        let config = config(&script, 30);
        let mut launch = Box::pin(launcher.launch(&config));

        let started = tokio::time::timeout(Duration::from_secs(5), async {
            while !pid_file.exists() {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        });
        tokio::select! {
            result = &mut launch => panic!("launch finished before cancel: {}", result.err().map(|err| err.to_string()).unwrap_or_else(|| "ready".to_string())),
            wait = started => wait.expect("child did not start"),
        }
        drop(launch);

        let pid: u32 = std::fs::read_to_string(&pid_file)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        let mut dead = false;
        for _ in 0..50 {
            if !process_alive(pid) {
                dead = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let stat = std::process::Command::new("ps")
            .args(["-o", "pid,ppid,stat,command", "-p", &pid.to_string()])
            .output()
            .ok()
            .map(|output| String::from_utf8_lossy(&output.stdout).into_owned())
            .unwrap_or_default();
        if !dead {
            kill_pid(pid);
        }
        let _ = std::fs::remove_dir_all(&dir);
        assert!(dead, "dropping launch left pid {pid} alive\n{stat}");
    }

    #[tokio::test]
    async fn stalled_health_poll_ends_at_startup_timeout() {
        let dir = scratch_dir("stall");
        let pid_file = dir.join("pid");
        let script = write_script(
            &dir,
            "stall.py",
            &format!(
                "#!/usr/bin/env python3\nimport os, socket, sys, time\nopen(r'''{}''', 'w').write(str(os.getpid()))\nargs = sys.argv\nport = int(args[args.index('--port') + 1])\ns = socket.socket()\ns.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\ns.bind(('127.0.0.1', port))\ns.listen(1)\ns.accept()\ntime.sleep(30)\n",
                pid_file.display()
            ),
        );
        let launcher = ProcessWorkerLauncher::new();
        let started = std::time::Instant::now();
        let result =
            tokio::time::timeout(Duration::from_secs(8), launcher.launch(&config(&script, 1)))
                .await;
        let elapsed = started.elapsed();

        let pid = std::fs::read_to_string(&pid_file)
            .ok()
            .and_then(|text| text.trim().parse::<u32>().ok());
        let still_alive = pid.map(process_alive).unwrap_or(false);
        if still_alive {
            if let Some(pid) = pid {
                kill_pid(pid);
            }
        }
        let _ = std::fs::remove_dir_all(&dir);

        let err = match result {
            Ok(Err(err)) => err,
            Ok(Ok(_)) => panic!("stalled server became ready"),
            Err(_) => panic!("health poll hung past startup timeout"),
        };
        let message = err.to_string();
        assert!(
            message.contains("failed to become ready within 1s"),
            "{message}"
        );
        assert!(elapsed < Duration::from_secs(8), "elapsed {elapsed:?}");
        assert!(!still_alive, "timed-out child {pid:?} still alive");
    }

    #[tokio::test]
    async fn address_in_use_retries_then_other_exits_do_not() {
        let dir = scratch_dir("retry");
        let counter = dir.join("count");
        let retry_script = write_script(
            &dir,
            "retry.sh",
            &format!(
                "#!/bin/sh\necho x >> '{}'\necho 'Address already in use' >&2\nexit 1\n",
                counter.display()
            ),
        );
        let launcher = ProcessWorkerLauncher::new();
        let err = match launcher.launch(&config(&retry_script, 5)).await {
            Err(err) => err,
            Ok(_) => panic!("bind collision should fail after retries"),
        };
        let message = err.to_string();
        let retries = std::fs::read_to_string(&counter).unwrap_or_default();
        assert_eq!(
            retries.lines().count(),
            3,
            "address-in-use should retry 3 times, stderr={message}"
        );
        assert!(message.contains("exited during startup"), "{message}");
        assert!(message.contains("Address already in use"), "{message}");

        std::fs::write(&counter, "").unwrap();
        let fail_script = write_script(
            &dir,
            "fail.sh",
            &format!(
                "#!/bin/sh\necho x >> '{}'\necho 'failed to load model' >&2\nexit 1\n",
                counter.display()
            ),
        );
        let err = match launcher.launch(&config(&fail_script, 5)).await {
            Err(err) => err,
            Ok(_) => panic!("startup failure should fail"),
        };
        let message = err.to_string();
        let attempts = std::fs::read_to_string(&counter).unwrap_or_default();
        assert_eq!(
            attempts.lines().count(),
            1,
            "non-bind failure should not retry, stderr={message}"
        );
        assert!(message.contains("failed to load model"), "{message}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
