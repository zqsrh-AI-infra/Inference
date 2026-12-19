use std::path::{Path, PathBuf};
use std::process::Command;

use async_trait::async_trait;

use crate::backends::sidecar::{SidecarCommandSpec, SidecarProcessLauncher};
pub use crate::backends::sidecar::{WorkerHandle, WorkerLauncher};
use crate::config::{DeviceType, ModelConfig};
use crate::inference::{Capability, InferenceError};

const DEFAULT_STARTUP_TIMEOUT_SECS: u64 = 30;
const DEFAULT_CONTEXT_SIZE: usize = 2048;
const OFFLOAD_ALL_LAYERS: usize = 999;

struct GgufCommandSpec;

impl SidecarCommandSpec for GgufCommandSpec {
    fn server_name(&self) -> &'static str {
        "llama-server"
    }

    fn default_startup_timeout_secs(&self) -> u64 {
        DEFAULT_STARTUP_TIMEOUT_SECS
    }

    fn build_command(&self, config: &ModelConfig, port: u16) -> Command {
        let bin = resolve_llama_server_bin(config);
        let context_size = config
            .max_sequence_length
            .unwrap_or(DEFAULT_CONTEXT_SIZE)
            .max(1);
        let gpu_layers = derive_gpu_layers(config);
        build_llama_server_command(&bin, config, port, context_size, gpu_layers)
    }
}

pub struct ProcessWorkerLauncher(SidecarProcessLauncher<GgufCommandSpec>);

impl ProcessWorkerLauncher {
    pub fn new() -> Self {
        Self(SidecarProcessLauncher::new(GgufCommandSpec))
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
        self.0.launch(config).await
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
