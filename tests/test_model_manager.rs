use inference_gateway::backends::{BackendType, ModelBackend, ModelInfo};
use inference_gateway::config::{DeviceConfig, DeviceType, LoadPolicy, ModelConfig};
use inference_gateway::inference::{Capability, InferenceError, InferenceRequest, InferenceResponse, ChatResponse, Usage};
use inference_gateway::models::ModelManager;
use std::path::PathBuf;
use std::sync::Arc;

pub struct MockBackend {
    model_info: ModelInfo,
}

pub struct ShutdownTrackingBackend {
    model_info: ModelInfo,
    shutdown_count: Arc<std::sync::atomic::AtomicUsize>,
}

impl ShutdownTrackingBackend {
    pub fn new(id: &str, capabilities: Vec<Capability>) -> Self {
        Self {
            model_info: ModelInfo {
                id: id.to_string(),
                name: id.to_string(),
                backend: BackendType::Onnx,
                capabilities,
                metadata: Default::default(),
            },
            shutdown_count: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        }
    }

    pub fn shutdown_count(&self) -> usize {
        self.shutdown_count
            .load(std::sync::atomic::Ordering::SeqCst)
    }
}

#[async_trait::async_trait]
impl ModelBackend for ShutdownTrackingBackend {
    async fn infer(
        &self,
        _request: InferenceRequest,
    ) -> Result<InferenceResponse, InferenceError> {
        Ok(InferenceResponse::Raw(inference_gateway::inference::RawResponse {
            output: serde_json::json!({}),
            metadata: Default::default(),
        }))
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

    async fn shutdown(&self) -> Result<(), InferenceError> {
        self.shutdown_count
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }
}

impl MockBackend {
    pub fn new(id: &str, capabilities: Vec<Capability>) -> Self {
        Self {
            model_info: ModelInfo {
                id: id.to_string(),
                name: id.to_string(),
                backend: BackendType::Onnx,
                capabilities,
                metadata: Default::default(),
            },
        }
    }
}

#[async_trait::async_trait]
impl ModelBackend for MockBackend {
    async fn infer(
        &self,
        _request: InferenceRequest,
    ) -> Result<InferenceResponse, InferenceError> {
        Ok(InferenceResponse::Chat(ChatResponse {
            id: "test-chat".to_string(),
            object: "chat.completion".to_string(),
            created: 1234567890,
            model: self.model_info.id.clone(),
            choices: vec![],
            usage: Usage {
                prompt_tokens: 10,
                completion_tokens: 20,
                total_tokens: 30,
            },
        }))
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

fn create_test_model_config(id: &str) -> ModelConfig {
    ModelConfig {
        id: id.to_string(),
        name: id.to_string(),
        backend: BackendType::Onnx,
        path: PathBuf::from(format!("/tmp/test-model-{}.onnx", id)),
        capabilities: vec![Capability::Chat, Capability::Embedding],
        metadata: Default::default(),
        device: DeviceConfig {
            device_type: DeviceType::Auto,
            device_ids: vec![],
        },
        batch_size: None,
        max_sequence_length: None,
        inference_timeout_secs: 300,
        use_gpu: false,
        max_concurrent_requests: None,
        load_policy: LoadPolicy::Eager,
        idle_ttl_secs: None,
        llama_server_bin: None,
        startup_timeout_secs: None,
        gpu_layers: None,
        mlx_server_bin: None,
        mlx_server_args: vec![],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_model_manager_list_empty() {
        let manager = ModelManager::new();
        let models = manager.list_models();
        assert!(models.is_empty());
    }

    #[tokio::test]
    async fn test_model_manager_default_model_none() {
        let manager = ModelManager::new();
        let default = manager.get_default_model();
        assert!(default.is_none());
    }

    #[tokio::test]
    async fn test_model_manager_is_model_loaded_false() {
        let manager = ModelManager::new();
        assert!(!manager.is_model_loaded("nonexistent"));
    }

    #[tokio::test]
    async fn test_model_manager_get_model_info_none() {
        let manager = ModelManager::new();
        let info = manager.get_model_info("nonexistent");
        assert!(info.is_none());
    }

    #[tokio::test]
    async fn test_model_manager_get_model_none() {
        let manager = ModelManager::new();
        let model = manager.get_model("nonexistent");
        assert!(model.is_none());
    }

    #[tokio::test]
    async fn test_model_manager_unload_nonexistent() {
        let manager = ModelManager::new();
        let result = manager.unload_model("nonexistent").await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_model_manager_set_default_model_not_loaded() {
        let manager = ModelManager::new();
        let result = manager.set_default_model("nonexistent");
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_model_manager_get_models_by_capability() {
        let manager = ModelManager::new();
        let models = manager.get_models_by_capability(Capability::Chat);
        assert!(models.is_empty());
    }

    #[test]
    fn test_model_config_default_device() {
        let config = create_test_model_config("test");
        assert_eq!(config.device.device_type, DeviceType::Auto);
    }

    #[test]
    fn test_model_config_capabilities() {
        let config = create_test_model_config("test");
        assert!(config.capabilities.contains(&Capability::Chat));
        assert!(config.capabilities.contains(&Capability::Embedding));
    }

    #[test]
    fn test_backend_type_display() {
        assert_eq!(BackendType::Onnx.to_string(), "onnx");
        assert_eq!(BackendType::Gguf.to_string(), "gguf");
        assert_eq!(BackendType::Mlx.to_string(), "mlx");
        assert_eq!(BackendType::Candle.to_string(), "candle");
        assert_eq!(BackendType::TensorRT.to_string(), "tensorrt");
    }

    #[tokio::test]
    async fn test_lazy_load_skips_backend_warmup() {
        let manager = ModelManager::new();
        let mut config = create_test_model_config("lazy-model");
        config.load_policy = LoadPolicy::Lazy;
        config.path = PathBuf::from("/nonexistent/lazy-model.onnx");

        let result = manager.load_model(config).await;
        assert!(result.is_ok());
        assert!(manager.is_model_loaded("lazy-model"));
    }

    #[tokio::test]
    async fn test_eager_load_invokes_backend_warmup() {
        let manager = ModelManager::new();
        let mut config = create_test_model_config("eager-model");
        config.load_policy = LoadPolicy::Eager;
        config.path = PathBuf::from("/nonexistent/eager-model.onnx");

        let result = manager.load_model(config).await;
        assert!(result.is_err());
        assert!(!manager.is_model_loaded("eager-model"));
    }

    #[tokio::test]
    async fn test_unload_invokes_backend_shutdown() {
        let manager = ModelManager::new();
        let backend = Arc::new(ShutdownTrackingBackend::new(
            "spy-model",
            vec![Capability::Chat],
        ));
        manager.register_backend(backend.clone()).unwrap();

        manager.unload_model("spy-model").await.unwrap();

        assert_eq!(backend.shutdown_count(), 1);
        assert!(!manager.is_model_loaded("spy-model"));
    }

    #[tokio::test]
    async fn test_manager_shutdown_invokes_backend_shutdown() {
        let manager = ModelManager::new();
        let backend = Arc::new(ShutdownTrackingBackend::new(
            "spy-model",
            vec![Capability::Chat],
        ));
        manager.register_backend(backend.clone()).unwrap();

        manager.shutdown().await.unwrap();

        assert_eq!(backend.shutdown_count(), 1);
    }

    struct CountingLauncher {
        launches: Arc<std::sync::atomic::AtomicUsize>,
        terminations: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl CountingLauncher {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                launches: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                terminations: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            })
        }

        fn launches(&self) -> usize {
            self.launches.load(std::sync::atomic::Ordering::SeqCst)
        }

        fn terminations(&self) -> usize {
            self.terminations.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    struct CountingHandle {
        terminations: Arc<std::sync::atomic::AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl inference_gateway::backends::sidecar::WorkerHandle for CountingHandle {
        fn base_url(&self) -> &str {
            "http://127.0.0.1:0"
        }

        fn terminate(&mut self) {
            self.terminations
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }

        async fn is_healthy(&self) -> bool {
            true
        }
    }

    #[async_trait::async_trait]
    impl inference_gateway::backends::sidecar::WorkerLauncher for CountingLauncher {
        async fn launch(
            &self,
            _config: &ModelConfig,
        ) -> Result<Box<dyn inference_gateway::backends::sidecar::WorkerHandle>, InferenceError>
        {
            self.launches
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(Box::new(CountingHandle {
                terminations: self.terminations.clone(),
            }))
        }
    }

    fn create_temp_model_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("{}-{}", name, uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[tokio::test]
    async fn test_mlx_lazy_load_skips_launch_and_eager_warms_up() {
        let dir = create_temp_model_dir("mlx-mgr");
        let launcher = CountingLauncher::new();
        let manager = ModelManager::with_mlx_launcher(launcher.clone());

        let mut lazy_config = create_test_model_config("mlx-lazy");
        lazy_config.backend = BackendType::Mlx;
        lazy_config.path = dir.clone();
        lazy_config.load_policy = LoadPolicy::Lazy;

        let info = manager.load_model(lazy_config).await.unwrap();
        assert_eq!(info.backend, BackendType::Mlx);
        assert_eq!(launcher.launches(), 0);

        let mut eager_config = create_test_model_config("mlx-eager");
        eager_config.backend = BackendType::Mlx;
        eager_config.path = dir.clone();
        eager_config.load_policy = LoadPolicy::Eager;

        manager.load_model(eager_config).await.unwrap();
        assert_eq!(launcher.launches(), 1);

        manager.unload_model("mlx-eager").await.unwrap();
        assert_eq!(launcher.terminations(), 1);
        assert!(!manager.is_model_loaded("mlx-eager"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}