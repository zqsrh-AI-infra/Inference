use std::sync::Arc;

use async_trait::async_trait;

use crate::backends::sidecar::{
    OpenAiSidecarBackend, PathRequirement, SidecarBackendOptions, WorkerLauncher,
};
use crate::backends::{BackendType, ModelBackend, ModelInfo};
use crate::config::ModelConfig;
use crate::inference::{Capability, InferenceError, InferenceRequest, InferenceResponse};

use super::launcher::MlxProcessLauncher;

pub struct MlxBackend(OpenAiSidecarBackend);

impl MlxBackend {
    pub fn new(config: &ModelConfig) -> Result<Self, InferenceError> {
        Self::new_with_launcher(config, Arc::new(MlxProcessLauncher::new()))
    }

    pub fn new_with_launcher(
        config: &ModelConfig,
        launcher: Arc<dyn WorkerLauncher>,
    ) -> Result<Self, InferenceError> {
        // Default the upstream "model" field to the local model directory path
        // so mlx_lm.server matches its preloaded model key instead of treating
        // the gateway model id as a HuggingFace repo id.
        let upstream_model = config
            .metadata
            .get("upstream_model")
            .cloned()
            .unwrap_or_else(|| config.path.to_string_lossy().into_owned());

        let inner = OpenAiSidecarBackend::new(
            config,
            launcher,
            SidecarBackendOptions {
                backend_type: BackendType::Mlx,
                server_name: "mlx-server",
                upstream_model,
                path_requirement: PathRequirement::Directory,
            },
        )?;
        Ok(Self(inner))
    }
}

#[async_trait]
impl ModelBackend for MlxBackend {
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
