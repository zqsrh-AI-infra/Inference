use std::path::{Path, PathBuf};
use std::process::Command;

use async_trait::async_trait;

use crate::backends::sidecar::{
    SidecarCommandSpec, SidecarProcessLauncher, WorkerHandle, WorkerLauncher,
};
use crate::config::ModelConfig;
use crate::inference::{Capability, InferenceError};

const DEFAULT_MLX_STARTUP_TIMEOUT_SECS: u64 = 60;

struct MlxCommandSpec;

impl SidecarCommandSpec for MlxCommandSpec {
    fn server_name(&self) -> &'static str {
        "mlx-server"
    }

    fn default_startup_timeout_secs(&self) -> u64 {
        DEFAULT_MLX_STARTUP_TIMEOUT_SECS
    }

    fn build_command(&self, config: &ModelConfig, port: u16) -> Command {
        let bin = resolve_mlx_server_bin(config);
        build_mlx_server_command(&bin, config, port)
    }
}

pub struct MlxProcessLauncher(SidecarProcessLauncher<MlxCommandSpec>);

impl MlxProcessLauncher {
    pub fn new() -> Self {
        Self(SidecarProcessLauncher::new(MlxCommandSpec))
    }
}

impl Default for MlxProcessLauncher {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl WorkerLauncher for MlxProcessLauncher {
    async fn launch(&self, config: &ModelConfig) -> Result<Box<dyn WorkerHandle>, InferenceError> {
        self.0.launch(config).await
    }
}

pub fn resolve_mlx_server_bin(config: &ModelConfig) -> PathBuf {
    if let Some(bin) = config.mlx_server_bin.clone() {
        return bin;
    }
    if let Ok(env_bin) = std::env::var("MLX_SERVER_BIN") {
        if !env_bin.trim().is_empty() {
            return PathBuf::from(env_bin);
        }
    }
    if find_in_path("mlx_lm.server").is_some() {
        return PathBuf::from("mlx_lm.server");
    }
    PathBuf::from("python3")
}

fn find_in_path(name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(name);
        if is_executable(&candidate) {
            return Some(candidate);
        }
    }
    None
}

fn is_executable(path: &Path) -> bool {
    let Ok(metadata) = std::fs::metadata(path) else {
        return false;
    };
    if !metadata.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        metadata.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn is_python_bin(bin_name: &str) -> bool {
    bin_name == "python" || bin_name == "python3" || bin_name.starts_with("python3.")
}

fn has_flag(args: &[String], flag: &str) -> bool {
    let prefix = format!("{flag}=");
    args.iter().any(|arg| arg == flag || arg.starts_with(&prefix))
}

/// Build the MLX sidecar server command for a model.
///
/// Adapts flags to the target server CLI:
/// - `python` / `python3` / `python3.*`: `<bin> -m mlx_lm server --model <path> --host 127.0.0.1 --port <port>`
/// - `mlx-openai-server`: `<bin> launch --model-path <path> [--model-type <embeddings|lm>] --host 127.0.0.1 --port <port>`
/// - `vllm-mlx`: `<bin> serve <path> --host 127.0.0.1 --port <port>`
/// - default (`mlx_lm.server` or custom binary/script): `<bin> --model <path> --host 127.0.0.1 --port <port>`
pub fn build_mlx_server_command(bin: &Path, config: &ModelConfig, port: u16) -> Command {
    let mut command = Command::new(bin);
    let bin_name = bin.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let port_str = port.to_string();

    if is_python_bin(bin_name) {
        command
            .arg("-m")
            .arg("mlx_lm")
            .arg("server")
            .arg("--model")
            .arg(&config.path)
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(&port_str);
    } else if bin_name == "mlx-openai-server" {
        command
            .arg("launch")
            .arg("--model-path")
            .arg(&config.path);
        if !has_flag(&config.mlx_server_args, "--model-type") {
            let model_type = if config.capabilities.contains(&Capability::Embedding)
                && !config.capabilities.contains(&Capability::Chat)
            {
                "embeddings"
            } else {
                "lm"
            };
            command.arg("--model-type").arg(model_type);
        }
        command
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(&port_str);
    } else if bin_name == "vllm-mlx" {
        command
            .arg("serve")
            .arg(&config.path)
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(&port_str);
    } else {
        command
            .arg("--model")
            .arg(&config.path)
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(&port_str);
    }

    for arg in &config.mlx_server_args {
        command.arg(arg);
    }

    command
}
