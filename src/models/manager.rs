use crate::backends::gguf::WorkerLauncher;
use crate::backends::{BackendType, ModelBackend, ModelInfo};
use crate::config::{LoadPolicy, ModelConfig};
use crate::inference::{Capability, InferenceError, InferenceRequest, InferenceResponse};
use dashmap::DashMap;
use parking_lot::{Mutex, RwLock};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{watch, Mutex as AsyncMutex};
use tracing::info;

#[derive(Debug, Clone)]
pub struct ModelLoadingState {
    pub model_id: String,
    pub started_at: std::time::Instant,
}

const IDLE_REAPER_INTERVAL: Duration = Duration::from_millis(100);

struct ModelActivity {
    last_used: Instant,
    in_flight: usize,
}

impl ModelActivity {
    fn now() -> Self {
        Self {
            last_used: Instant::now(),
            in_flight: 0,
        }
    }
}

/// Decrements in-flight on completion or cancellation so a dropped request
/// cannot pin a sidecar past its idle TTL.
struct InFlightGuard {
    activities: Arc<Mutex<HashMap<String, ModelActivity>>>,
    model_id: String,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        let mut activities = self.activities.lock();
        if let Some(activity) = activities.get_mut(&self.model_id) {
            activity.in_flight = activity.in_flight.saturating_sub(1);
            activity.last_used = Instant::now();
        }
    }
}

pub struct ModelManager {
    backends: Arc<DashMap<String, Arc<dyn ModelBackend>>>,
    model_configs: Arc<DashMap<String, ModelConfig>>,
    loading_models: DashMap<String, ModelLoadingState>,
    default_model: RwLock<Option<String>>,
    gguf_launcher: Option<Arc<dyn WorkerLauncher>>,
    activities: Arc<Mutex<HashMap<String, ModelActivity>>>,
    /// Held for the whole idle shutdown so a request cannot start mid-eviction.
    evict_gate: Arc<AsyncMutex<()>>,
    reaper_stop: watch::Sender<bool>,
    reaper_task: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

impl ModelManager {
    pub fn new() -> Self {
        let (reaper_stop, reaper_rx) = watch::channel(false);
        let manager = Self {
            backends: Arc::new(DashMap::new()),
            model_configs: Arc::new(DashMap::new()),
            loading_models: DashMap::new(),
            default_model: RwLock::new(None),
            gguf_launcher: None,
            activities: Arc::new(Mutex::new(HashMap::new())),
            evict_gate: Arc::new(AsyncMutex::new(())),
            reaper_stop,
            reaper_task: Mutex::new(None),
        };
        manager.spawn_reaper(reaper_rx);
        manager
    }

    /// Construct a manager whose GGUF backends use the injected worker launcher
    /// (tests inject an HTTP stub so no llama-server binary or GGUF file is needed).
    pub fn with_gguf_launcher(launcher: Arc<dyn WorkerLauncher>) -> Self {
        let mut manager = Self::new();
        manager.gguf_launcher = Some(launcher);
        manager
    }

    fn spawn_reaper(&self, reaper_rx: watch::Receiver<bool>) {
        let backends = Arc::clone(&self.backends);
        let configs = Arc::clone(&self.model_configs);
        let activities = Arc::clone(&self.activities);
        let gate = Arc::clone(&self.evict_gate);
        // shortcut: no reaper if constructed off a tokio runtime, start one before new() if that becomes a caller
        let task = tokio::runtime::Handle::try_current().ok().map(|runtime| {
            runtime.spawn(idle_reaper_loop(
                reaper_rx, backends, configs, activities, gate,
            ))
        });
        *self.reaper_task.lock() = task;
    }

    async fn stop_reaper(&self) {
        let _ = self.reaper_stop.send(true);
        if let Some(task) = self.reaper_task.lock().take() {
            let _ = task.await;
        }
    }

    async fn begin_request(&self, model_id: &str) -> InFlightGuard {
        let _gate = self.evict_gate.lock().await;
        {
            let mut activities = self.activities.lock();
            let activity = activities
                .entry(model_id.to_string())
                .or_insert_with(ModelActivity::now);
            activity.in_flight += 1;
            activity.last_used = Instant::now();
        }
        InFlightGuard {
            activities: Arc::clone(&self.activities),
            model_id: model_id.to_string(),
        }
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
            let backend: Arc<dyn ModelBackend> = match config.backend {
                BackendType::Onnx => Arc::new(crate::backends::onnx::OnnxBackend::new(&config)?),
                BackendType::Gguf => match &self.gguf_launcher {
                    Some(launcher) => {
                        Arc::new(crate::backends::gguf::GgufBackend::new_with_launcher(
                            &config,
                            launcher.clone(),
                        )?)
                    }
                    None => Arc::new(crate::backends::gguf::GgufBackend::new(&config)?),
                },
                BackendType::Candle => {
                    return Err(InferenceError::BackendError(
                        "Candle backend not yet implemented".to_string(),
                    ));
                }
                BackendType::TensorRT => {
                    return Err(InferenceError::BackendError(
                        "TensorRT backend not yet implemented".to_string(),
                    ));
                }
            };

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
            self.activities
                .lock()
                .insert(model_id.clone(), ModelActivity::now());

            info!("Model {} loaded successfully", model_id);
            Ok(model_info)
        }
        .await;

        self.loading_models.remove(&model_id);

        result
    }

    pub async fn unload_model(&self, model_id: &str) -> Result<(), InferenceError> {
        let _gate = self.evict_gate.lock().await;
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
        self.activities.lock().remove(model_id);
        info!("Model {} unloaded successfully", model_id);
        Ok(())
    }

    pub async fn shutdown(&self) -> Result<(), InferenceError> {
        self.stop_reaper().await;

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

        let _in_flight = self.begin_request(&model_id).await;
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

impl Drop for ModelManager {
    fn drop(&mut self) {
        let _ = self.reaper_stop.send(true);
        if let Some(task) = self.reaper_task.lock().take() {
            task.abort();
        }
    }
}

impl Default for ModelManager {
    fn default() -> Self {
        Self::new()
    }
}

async fn idle_reaper_loop(
    mut stop: watch::Receiver<bool>,
    backends: Arc<DashMap<String, Arc<dyn ModelBackend>>>,
    configs: Arc<DashMap<String, ModelConfig>>,
    activities: Arc<Mutex<HashMap<String, ModelActivity>>>,
    gate: Arc<AsyncMutex<()>>,
) {
    loop {
        tokio::select! {
            _ = tokio::time::sleep(IDLE_REAPER_INTERVAL) => {}
            changed = stop.changed() => {
                if changed.is_err() || *stop.borrow() {
                    break;
                }
            }
        }
        if *stop.borrow() {
            break;
        }
        reap_idle_backends(&backends, &configs, &activities, &gate).await;
    }
}

async fn reap_idle_backends(
    backends: &DashMap<String, Arc<dyn ModelBackend>>,
    configs: &DashMap<String, ModelConfig>,
    activities: &Mutex<HashMap<String, ModelActivity>>,
    gate: &AsyncMutex<()>,
) {
    let _gate = gate.lock().await;
    let now = Instant::now();
    let victims: Vec<(String, u64)> = configs
        .iter()
        .filter_map(|entry| {
            let ttl = entry.value().idle_ttl_secs.unwrap_or(0);
            if ttl == 0 {
                return None;
            }
            let activity = activities.lock().get(entry.key()).map(|activity| {
                (
                    activity.in_flight,
                    now.saturating_duration_since(activity.last_used),
                )
            });
            match activity {
                Some((0, idle_for)) if idle_for >= Duration::from_secs(ttl) => {
                    Some((entry.key().clone(), ttl))
                }
                _ => None,
            }
        })
        .collect();

    for (model_id, ttl) in victims {
        let still_idle = activities.lock().get(&model_id).is_some_and(|activity| {
            activity.in_flight == 0
                && now.saturating_duration_since(activity.last_used) >= Duration::from_secs(ttl)
        });
        if !still_idle {
            continue;
        }

        let Some(backend) = backends.get(&model_id).map(|entry| entry.clone()) else {
            continue;
        };
        if backend.shutdown().await.is_err() {
            continue;
        }
        if let Some(activity) = activities.lock().get_mut(&model_id) {
            if activity.in_flight == 0 {
                activity.last_used = Instant::now();
            }
        }
        info!("Stopped idle backend for model {}", model_id);
    }
}

#[derive(Debug, Clone)]
pub struct LoadedModel {
    pub info: ModelInfo,
    pub backend_type: BackendType,
    pub capabilities: Vec<Capability>,
    pub metadata: HashMap<String, String>,
}
