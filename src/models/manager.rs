use crate::backends::sidecar::WorkerLauncher;
use crate::backends::{BackendType, ModelBackend, ModelInfo};
use crate::config::{LoadPolicy, ModelConfig};
use crate::inference::{Capability, InferenceError, InferenceRequest, InferenceResponse};
use dashmap::DashMap;
use parking_lot::RwLock;
use std::collections::HashMap;
use std::sync::Arc;
use tracing::info;

pub type BackendFactory =
    Arc<dyn Fn(&ModelConfig) -> Result<Arc<dyn ModelBackend>, InferenceError> + Send + Sync>;

#[derive(Debug, Clone)]
pub struct ModelLoadingState {
    pub model_id: String,
    pub started_at: std::time::Instant,
}

pub struct ModelManager {
    backends: Arc<DashMap<String, Arc<dyn ModelBackend>>>,
    model_configs: Arc<DashMap<String, ModelConfig>>,
    loading_models: DashMap<String, ModelLoadingState>,
    default_model: RwLock<Option<String>>,
    factories: HashMap<BackendType, BackendFactory>,
}

impl ModelManager {
    pub fn new() -> Self {
        let mut factories: HashMap<BackendType, BackendFactory> = HashMap::new();
        factories.insert(
            BackendType::Onnx,
            Arc::new(|config| Ok(Arc::new(crate::backends::onnx::OnnxBackend::new(config)?))),
        );
        factories.insert(
            BackendType::Gguf,
            Arc::new(|config| Ok(Arc::new(crate::backends::gguf::GgufBackend::new(config)?))),
        );
        factories.insert(
            BackendType::Mlx,
            Arc::new(|config| Ok(Arc::new(crate::backends::mlx::MlxBackend::new(config)?))),
        );

        Self {
            backends: Arc::new(DashMap::new()),
            model_configs: Arc::new(DashMap::new()),
            loading_models: DashMap::new(),
            default_model: RwLock::new(None),
            factories,
        }
    }

    pub fn with_backend_factory(mut self, backend: BackendType, factory: BackendFactory) -> Self {
        self.factories.insert(backend, factory);
        self
    }

    /// Construct a manager whose GGUF backends use the injected worker launcher
    /// (tests inject an HTTP stub so no llama-server binary or GGUF file is needed).
    pub fn with_gguf_launcher(launcher: Arc<dyn WorkerLauncher>) -> Self {
        Self::new().with_backend_factory(
            BackendType::Gguf,
            Arc::new(move |config| {
                Ok(Arc::new(
                    crate::backends::gguf::GgufBackend::new_with_launcher(
                        config,
                        launcher.clone(),
                    )?,
                ))
            }),
        )
    }

    /// Construct a manager whose MLX backends use the injected worker launcher
    /// (tests inject an HTTP stub so no MLX server binary or model weights are needed).
    pub fn with_mlx_launcher(launcher: Arc<dyn WorkerLauncher>) -> Self {
        Self::new().with_backend_factory(
            BackendType::Mlx,
            Arc::new(move |config| {
                Ok(Arc::new(
                    crate::backends::mlx::MlxBackend::new_with_launcher(
                        config,
                        launcher.clone(),
                    )?,
                ))
            }),
        )
    }

    pub async fn load_model(&self, config: ModelConfig) -> Result<ModelInfo, InferenceError> {
        let model_id = config.id.clone();

        if self.backends.contains_key(&model_id) {
            return Err(InferenceError::BackendError(format!(
                "Model {} is already loaded",
                model_id
            )));
        }

        if self.loading_models.contains_key(&model_id) {
            return Err(InferenceError::ModelLoading(format!(
                "Model {} is currently being loaded, please wait",
                model_id
            )));
        }

        self.loading_models.insert(
            model_id.clone(),
            ModelLoadingState {
                model_id: model_id.clone(),
                started_at: std::time::Instant::now(),
            },
        );

        info!("Loading model {} from {:?}", model_id, config.path);

        let result = async {
            let factory = self.factories.get(&config.backend).ok_or_else(|| {
                InferenceError::BackendError(format!(
                    "{:?} backend not yet implemented",
                    config.backend
                ))
            })?;
            let backend: Arc<dyn ModelBackend> = factory(&config)?;

            let is_lazy = config.load_policy == LoadPolicy::Lazy;

            if !is_lazy {
                backend.warmup().await?;
            } else {
                info!(
                    "Model {} loaded in lazy mode, warmup deferred to first request",
                    model_id
                );
            }

            let model_info = backend.get_model_info();
            self.backends.insert(model_id.clone(), backend);
            self.model_configs.insert(model_id.clone(), config);

            info!("Model {} loaded successfully", model_id);
            Ok(model_info)
        }
        .await;

        self.loading_models.remove(&model_id);

        result
    }

    pub async fn unload_model(&self, model_id: &str) -> Result<(), InferenceError> {
        let backend = self
            .backends
            .get(model_id)
            .map(|r| r.value().clone())
            .ok_or_else(|| {
                InferenceError::ModelNotFound(format!("Model {} not found", model_id))
            })?;

        backend.shutdown().await?;

        self.backends.remove(model_id);
        self.model_configs.remove(model_id);
        info!("Model {} unloaded successfully", model_id);
        Ok(())
    }

    pub async fn shutdown(&self) -> Result<(), InferenceError> {
        let mut errors = Vec::new();
        for entry in self.backends.iter() {
            if let Err(e) = entry.value().shutdown().await {
                errors.push(format!("{}: {}", entry.key(), e));
            }
        }

        if errors.is_empty() {
            Ok(())
        } else {
            Err(InferenceError::BackendError(errors.join("; ")))
        }
    }

    /// Register an already-constructed backend (used by tests and programmatic loaders).
    pub fn register_backend(&self, backend: Arc<dyn ModelBackend>) -> Result<(), InferenceError> {
        let info = backend.get_model_info();
        if self.backends.contains_key(&info.id) {
            return Err(InferenceError::BackendError(format!(
                "Model {} is already loaded",
                info.id
            )));
        }

        self.backends.insert(info.id.clone(), backend);
        Ok(())
    }

    pub fn get_model(&self, model_id: &str) -> Option<Arc<dyn ModelBackend>> {
        self.backends.get(model_id).map(|r| r.value().clone())
    }

    pub fn get_model_info(&self, model_id: &str) -> Option<ModelInfo> {
        self.backends
            .get(model_id)
            .map(|r| r.value().get_model_info())
    }

    pub fn list_models(&self) -> Vec<ModelInfo> {
        self.backends
            .iter()
            .map(|r| r.value().get_model_info())
            .collect()
    }

    pub async fn infer(
        &self,
        request: InferenceRequest,
    ) -> Result<InferenceResponse, InferenceError> {
        let model_id = request.model.clone();

        if self.is_model_loading(&model_id) {
            return Err(InferenceError::ModelLoading(format!(
                "Model {} is currently being loaded, please retry in a few moments",
                model_id
            )));
        }

        let backend = self
            .get_model(&model_id)
            .ok_or_else(|| InferenceError::ModelNotFound(model_id.clone()))?;

        backend.infer(request).await
    }

    pub fn set_default_model(&self, model_id: &str) -> Result<(), InferenceError> {
        if !self.backends.contains_key(model_id) {
            return Err(InferenceError::ModelNotFound(format!(
                "Model {} not found",
                model_id
            )));
        }
        *self.default_model.write() = Some(model_id.to_string());
        Ok(())
    }

    pub fn get_default_model(&self) -> Option<String> {
        self.default_model.read().clone()
    }

    pub fn is_model_loaded(&self, model_id: &str) -> bool {
        self.backends.contains_key(model_id)
    }

    pub fn is_model_loading(&self, model_id: &str) -> bool {
        self.loading_models.contains_key(model_id)
    }

    pub fn get_model_loading_time(&self, model_id: &str) -> Option<std::time::Duration> {
        self.loading_models
            .get(model_id)
            .map(|state| state.started_at.elapsed())
    }

    pub fn get_models_by_capability(&self, capability: Capability) -> Vec<ModelInfo> {
        self.backends
            .iter()
            .filter(|r| r.value().capabilities().contains(&capability))
            .map(|r| r.value().get_model_info())
            .collect()
    }
}

impl Default for ModelManager {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone)]
pub struct LoadedModel {
    pub info: ModelInfo,
    pub backend_type: BackendType,
    pub capabilities: Vec<Capability>,
    pub metadata: HashMap<String, String>,
}
