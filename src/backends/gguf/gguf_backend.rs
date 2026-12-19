use std::sync::Arc;

use async_trait::async_trait;

use crate::backends::sidecar::{OpenAiSidecarBackend, PathRequirement, SidecarBackendOptions};
use crate::backends::{BackendType, ModelBackend, ModelInfo};
use crate::config::ModelConfig;
use crate::inference::{Capability, InferenceError, InferenceRequest, InferenceResponse};

use super::launcher::{ProcessWorkerLauncher, WorkerLauncher};

pub struct GgufBackend(OpenAiSidecarBackend);

impl GgufBackend {
    pub fn new(config: &ModelConfig) -> Result<Self, InferenceError> {
        Self::new_with_launcher(config, Arc::new(ProcessWorkerLauncher::new()))
    }

    pub fn new_with_launcher(
        config: &ModelConfig,
        launcher: Arc<dyn WorkerLauncher>,
    ) -> Result<Self, InferenceError> {
        let inner = OpenAiSidecarBackend::new(
            config,
            launcher,
            SidecarBackendOptions {
                backend_type: BackendType::Gguf,
                server_name: "llama-server",
                upstream_model: config.id.clone(),
                path_requirement: PathRequirement::AnyExisting,
            },
        )?;
        Ok(Self(inner))
    }
}

#[async_trait]
impl ModelBackend for GgufBackend {
    async fn infer(
        &self,
        request: InferenceRequest,
    ) -> Result<InferenceResponse, InferenceError> {
        self.0.infer(request).await
    }

    fn get_model_info(&self) -> ModelInfo {
        self.0.get_model_info()
    }

    fn capabilities(&self) -> Vec<Capability> {
        self.0.capabilities()
    }

    async fn warmup(&self) -> Result<(), InferenceError> {
        self.0.warmup().await
    }

    async fn shutdown(&self) -> Result<(), InferenceError> {
        self.0.shutdown().await
    }
}
