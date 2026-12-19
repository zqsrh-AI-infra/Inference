use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use tower::ServiceExt;
use inference_gateway::api::create_router;
use inference_gateway::models::ModelManager;
use inference_gateway::scheduler::Scheduler;
use inference_gateway::metrics::create_shared_metrics;
use std::sync::Arc;

#[cfg(test)]
mod health_tests {
    use super::*;

    async fn create_test_app() -> axum::Router {
        let model_manager = Arc::new(ModelManager::new());
        let scheduler = Arc::new(Scheduler::new(model_manager.clone()));
        let metrics = create_shared_metrics();
        create_router(model_manager, scheduler, metrics)
    }

    #[tokio::test]
    async fn test_health_endpoint() {
        let app = create_test_app().await;

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/api/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);

        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["status"], "healthy");
        assert_eq!(json["service"], "inference-gateway");
    }
}

#[cfg(test)]
mod metrics_tests {
    use super::*;

    async fn create_test_app() -> axum::Router {
        let model_manager = Arc::new(ModelManager::new());
        let scheduler = Arc::new(Scheduler::new(model_manager.clone()));
        let metrics = create_shared_metrics();
        create_router(model_manager, scheduler, metrics)
    }

    #[tokio::test]
    async fn test_metrics_endpoint() {
        let app = create_test_app().await;

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/api/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
    }
}

#[cfg(test)]
mod models_api_tests {
    use super::*;

    async fn create_test_app() -> axum::Router {
        let model_manager = Arc::new(ModelManager::new());
        let scheduler = Arc::new(Scheduler::new(model_manager.clone()));
        let metrics = create_shared_metrics();
        create_router(model_manager, scheduler, metrics)
    }

    #[tokio::test]
    async fn test_list_models_empty() {
        let app = create_test_app().await;

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/api/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);

        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["object"], "list");
        assert!(json["data"].is_array());
        assert_eq!(json["data"].as_array().unwrap().len(), 0);
    }

    #[tokio::test]
    async fn test_get_model_not_found() {
        let app = create_test_app().await;

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/api/v1/models/nonexistent")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_unload_model_not_found() {
        let app = create_test_app().await;

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/models/unload")
                    .header("Content-Type", "application/json")
                    .body(Body::from(r#"{"model_id": "nonexistent"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_load_model_lazy_and_unload_roundtrip() {
        let app = create_test_app().await;

        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/models/load")
                    .header("Content-Type", "application/json")
                    .body(Body::from(
                        r#"{
                            "config": {
                                "id": "lazy-model",
                                "name": "Lazy Model",
                                "backend": "Onnx",
                                "path": "/nonexistent/lazy-model.onnx"
                            }
                        }"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);

        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["data"].as_array().unwrap().len(), 1);

        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/models/unload")
                    .header("Content-Type", "application/json")
                    .body(Body::from(r#"{"model_id": "lazy-model"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/api/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["data"].as_array().unwrap().len(), 0);
    }

    #[tokio::test]
    async fn test_load_model_eager_missing_file_fails() {
        let app = create_test_app().await;

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/models/load")
                    .header("Content-Type", "application/json")
                    .body(Body::from(
                        r#"{
                            "config": {
                                "id": "eager-model",
                                "name": "Eager Model",
                                "backend": "Onnx",
                                "path": "/nonexistent/eager-model.onnx",
                                "load_policy": "eager"
                            }
                        }"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    }
}

#[cfg(test)]
mod inference_api_tests {
    use super::*;

    async fn create_test_app() -> axum::Router {
        let model_manager = Arc::new(ModelManager::new());
        let scheduler = Arc::new(Scheduler::new(model_manager.clone()));
        let metrics = create_shared_metrics();
        create_router(model_manager, scheduler, metrics)
    }

    #[tokio::test]
    async fn test_inference_model_not_found() {
        let app = create_test_app().await;

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/inference")
                    .header("Content-Type", "application/json")
                    .body(Body::from(r#"{"model": "nonexistent", "input": {}}"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }
}

#[cfg(test)]
mod chat_api_tests {
    use super::*;

    async fn create_test_app() -> axum::Router {
        let model_manager = Arc::new(ModelManager::new());
        let scheduler = Arc::new(Scheduler::new(model_manager.clone()));
        let metrics = create_shared_metrics();
        create_router(model_manager, scheduler, metrics)
    }

    #[tokio::test]
    async fn test_chat_completions_invalid_request() {
        let app = create_test_app().await;

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/chat/completions")
                    .header("Content-Type", "application/json")
                    .body(Body::from(r#"{"invalid": "request"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    }

    #[tokio::test]
    async fn test_chat_completions_model_not_found() {
        let app = create_test_app().await;

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/chat/completions")
                    .header("Content-Type", "application/json")
                    .body(Body::from(r#"{
                        "model": "nonexistent",
                        "messages": [{"role": "user", "content": "hi"}]
                    }"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }
}

#[cfg(test)]
mod embeddings_api_tests {
    use super::*;

    async fn create_test_app() -> axum::Router {
        let model_manager = Arc::new(ModelManager::new());
        let scheduler = Arc::new(Scheduler::new(model_manager.clone()));
        let metrics = create_shared_metrics();
        create_router(model_manager, scheduler, metrics)
    }

    #[tokio::test]
    async fn test_embeddings_model_not_found() {
        let app = create_test_app().await;

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/embeddings")
                    .header("Content-Type", "application/json")
                    .body(Body::from(r#"{
                        "model": "nonexistent",
                        "input": "Hello world"
                    }"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }
}

#[cfg(test)]
mod rerank_api_tests {
    use super::*;

    async fn create_test_app() -> axum::Router {
        let model_manager = Arc::new(ModelManager::new());
        let scheduler = Arc::new(Scheduler::new(model_manager.clone()));
        let metrics = create_shared_metrics();
        create_router(model_manager, scheduler, metrics)
    }

    #[tokio::test]
    async fn test_rerank_model_not_found() {
        let app = create_test_app().await;

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/rerank")
                    .header("Content-Type", "application/json")
                    .body(Body::from(r#"{
                        "model": "nonexistent",
                        "query": "What is Rust?",
                        "documents": ["Rust is a programming language"]
                    }"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }
}
#[cfg(test)]
mod gguf_sidecar_tests {
    use super::*;

    use std::collections::VecDeque;
    use std::path::PathBuf;
    use std::pin::Pin;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::task::{Context, Poll};
    use std::time::Duration;

    use async_trait::async_trait;
    use axum::extract::State;
    use axum::response::Response;
    use axum::routing::{get, post};
    use axum::Json;
    use bytes::Bytes;
    use futures_util::Stream;
    use inference_gateway::backends::gguf::{WorkerHandle, WorkerLauncher};
    use inference_gateway::config::ModelConfig;
    use inference_gateway::inference::InferenceError;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::sync::oneshot;

    #[derive(Clone)]
    struct StubState {
        received: Arc<Mutex<Vec<serde_json::Value>>>,
    }

    async fn stub_health() -> Json<serde_json::Value> {
        Json(serde_json::json!({"status": "ok"}))
    }

    async fn stub_chat_completions(
        State(state): State<StubState>,
        Json(body): Json<serde_json::Value>,
    ) -> Json<serde_json::Value> {
        state.received.lock().unwrap().push(body);
        Json(serde_json::json!({
            "id": "stub-chat",
            "object": "chat.completion",
            "created": 1700000000_u64,
            "model": "stub-model",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "stub reply"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
        }))
    }

    async fn stub_embeddings(
        State(state): State<StubState>,
        Json(body): Json<serde_json::Value>,
    ) -> Json<serde_json::Value> {
        let count = match body.get("input") {
            Some(serde_json::Value::Array(items)) => items.len(),
            _ => 1,
        };
        let data: Vec<serde_json::Value> = (0..count)
            .map(|i| {
                serde_json::json!({
                    "object": "embedding",
                    "embedding": [i as f64 + 0.1, i as f64 + 0.2, i as f64 + 0.3],
                    "index": i
                })
            })
            .collect();
        state.received.lock().unwrap().push(body);
        Json(serde_json::json!({
            "object": "list",
            "data": data,
            "model": "stub-embedding-model",
            "usage": {"prompt_tokens": 4, "total_tokens": 4}
        }))
    }

    struct StubWorkerLauncher {
        base_url: Mutex<String>,
        launch_count: Arc<AtomicUsize>,
        terminate_count: Arc<AtomicUsize>,
        fail_launch: bool,
        launch_delay: Option<Duration>,
    }

    impl StubWorkerLauncher {
        fn new(base_url: String, fail_launch: bool) -> Self {
            Self::with_launch_delay(base_url, fail_launch, None)
        }

        fn with_launch_delay(
            base_url: String,
            fail_launch: bool,
            launch_delay: Option<Duration>,
        ) -> Self {
            Self {
                base_url: Mutex::new(base_url),
                launch_count: Arc::new(AtomicUsize::new(0)),
                terminate_count: Arc::new(AtomicUsize::new(0)),
                fail_launch,
                launch_delay,
            }
        }

        fn set_base_url(&self, base_url: String) {
            *self.base_url.lock().unwrap() = base_url;
        }

        fn launch_count(&self) -> usize {
            self.launch_count.load(Ordering::SeqCst)
        }

        fn terminate_count(&self) -> usize {
            self.terminate_count.load(Ordering::SeqCst)
        }
    }

    #[async_trait]
    impl WorkerLauncher for StubWorkerLauncher {
        async fn launch(
            &self,
            _config: &ModelConfig,
        ) -> Result<Box<dyn WorkerHandle>, InferenceError> {
            if self.fail_launch {
                return Err(InferenceError::BackendError(
                    "llama-server failed to start: test startup failure".to_string(),
                ));
            }
            self.launch_count.fetch_add(1, Ordering::SeqCst);
            if let Some(delay) = self.launch_delay {
                tokio::time::sleep(delay).await;
            }
            Ok(Box::new(StubWorkerHandle {
                base_url: self.base_url.lock().unwrap().clone(),
                terminate_count: self.terminate_count.clone(),
            }))
        }
    }

    struct StubWorkerHandle {
        base_url: String,
        terminate_count: Arc<AtomicUsize>,
    }

    impl WorkerHandle for StubWorkerHandle {
        fn base_url(&self) -> &str {
            &self.base_url
        }

        fn terminate(&mut self) {
            self.terminate_count.fetch_add(1, Ordering::SeqCst);
        }
    }

    struct StubWorkerServer {
        base_url: String,
        received: Arc<Mutex<Vec<serde_json::Value>>>,
        shutdown_tx: Option<oneshot::Sender<()>>,
    }

    impl StubWorkerServer {
        async fn shutdown(mut self) {
            if let Some(tx) = self.shutdown_tx.take() {
                let _ = tx.send(());
            }
        }
    }

    async fn spawn_stub_worker() -> StubWorkerServer {
        let received = Arc::new(Mutex::new(Vec::new()));
        let state = StubState {
            received: received.clone(),
        };
        let app = axum::Router::new()
            .route("/health", get(stub_health))
            .route("/v1/chat/completions", post(stub_chat_completions))
            .route("/v1/embeddings", post(stub_embeddings))
            .with_state(state);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        tokio::spawn(async move {
            axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = shutdown_rx.await;
                })
                .await
                .unwrap();
        });

        StubWorkerServer {
            base_url: format!("http://{}", addr),
            received,
            shutdown_tx: Some(shutdown_tx),
        }
    }

    async fn create_gguf_app(
        launcher: Arc<StubWorkerLauncher>,
    ) -> (axum::Router, Arc<StubWorkerLauncher>) {
        let (app, launcher, _manager) = create_gguf_app_with_manager(launcher).await;
        (app, launcher)
    }

    async fn create_gguf_app_with_manager(
        launcher: Arc<StubWorkerLauncher>,
    ) -> (axum::Router, Arc<StubWorkerLauncher>, Arc<ModelManager>) {
        let dyn_launcher: Arc<dyn WorkerLauncher> = launcher.clone();
        let model_manager = Arc::new(ModelManager::with_gguf_launcher(dyn_launcher));
        let scheduler = Arc::new(Scheduler::new(model_manager.clone()));
        let metrics = create_shared_metrics();
        let app = create_router(model_manager.clone(), scheduler, metrics);
        (app, launcher, model_manager)
    }

    fn create_dummy_gguf(id: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!("{}-{}.gguf", id, uuid::Uuid::new_v4()));
        std::fs::write(&path, b"stub").unwrap();
        path
    }

    fn gguf_load_body(id: &str, path: &PathBuf, load_policy: &str) -> String {
        gguf_load_body_with_capabilities(id, path, load_policy, &["chat"])
    }

    fn gguf_load_body_with_capabilities(
        id: &str,
        path: &PathBuf,
        load_policy: &str,
        capabilities: &[&str],
    ) -> String {
        serde_json::json!({
            "config": {
                "id": id,
                "name": id,
                "backend": "Gguf",
                "path": path.to_string_lossy(),
                "capabilities": capabilities,
                "load_policy": load_policy
            }
        })
        .to_string()
    }

    async fn load_gguf_model(app: &axum::Router, id: &str, path: &PathBuf, load_policy: &str) {
        load_gguf_model_with_capabilities(app, id, path, load_policy, &["chat"]).await
    }

    async fn load_gguf_model_with_capabilities(
        app: &axum::Router,
        id: &str,
        path: &PathBuf,
        load_policy: &str,
        capabilities: &[&str],
    ) {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/models/load")
                    .header("Content-Type", "application/json")
                    .body(Body::from(gguf_load_body_with_capabilities(
                        id,
                        path,
                        load_policy,
                        capabilities,
                    )))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_gguf_lazy_launch_on_first_request() {
        let server = spawn_stub_worker().await;
        let base_url = server.base_url.clone();
        let launcher = Arc::new(StubWorkerLauncher::new(base_url, false));
        let (app, launcher) = create_gguf_app(launcher).await;

        let path = create_dummy_gguf("lazy");
        load_gguf_model(&app, "lazy-model", &path, "lazy").await;
        assert_eq!(launcher.launch_count(), 0);

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/chat/completions")
                    .header("Content-Type", "application/json")
                    .body(Body::from(
                        r#"{"model":"lazy-model","messages":[{"role":"user","content":"hi"}]}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(launcher.launch_count(), 1);

        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["choices"][0]["message"]["content"], "stub reply");
        assert_eq!(json["usage"]["prompt_tokens"], 7);
        assert_eq!(json["usage"]["completion_tokens"], 3);
        assert_eq!(json["usage"]["total_tokens"], 10);

        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn test_gguf_eager_load_launches_immediately() {
        let server = spawn_stub_worker().await;
        let base_url = server.base_url.clone();
        let launcher = Arc::new(StubWorkerLauncher::new(base_url, false));
        let (app, launcher) = create_gguf_app(launcher).await;

        let path = create_dummy_gguf("eager");
        load_gguf_model(&app, "eager-model", &path, "eager").await;

        assert_eq!(launcher.launch_count(), 1);

        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn test_gguf_chat_forwards_parameters_and_usage() {
        let server = spawn_stub_worker().await;
        let base_url = server.base_url.clone();
        let received = server.received.clone();
        let launcher = Arc::new(StubWorkerLauncher::new(base_url, false));
        let (app, _launcher) = create_gguf_app(launcher).await;

        let path = create_dummy_gguf("params");
        load_gguf_model(&app, "params-model", &path, "lazy").await;

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/chat/completions")
                    .header("Content-Type", "application/json")
                    .body(Body::from(
                        r#"{
                            "model": "params-model",
                            "messages": [
                                {"role": "system", "content": "be brief"},
                                {"role": "user", "content": "hello"}
                            ],
                            "temperature": 0.3,
                            "top_p": 0.8,
                            "max_tokens": 42,
                            "stream": false
                        }"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);

        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["usage"]["prompt_tokens"], 7);
        assert_eq!(json["usage"]["completion_tokens"], 3);
        assert_eq!(json["usage"]["total_tokens"], 10);

        let received_bodies = received.lock().unwrap();
        assert_eq!(received_bodies.len(), 1);
        let forwarded = &received_bodies[0];
        assert!((forwarded["temperature"].as_f64().unwrap() - 0.3).abs() < 1e-6);
        assert!((forwarded["top_p"].as_f64().unwrap() - 0.8).abs() < 1e-6);
        assert_eq!(forwarded["max_tokens"], 42);
        assert_eq!(forwarded["stream"], false);
        assert_eq!(forwarded["messages"].as_array().unwrap().len(), 2);
        assert_eq!(forwarded["messages"][0]["role"], "system");
        assert_eq!(forwarded["messages"][0]["content"], "be brief");

        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn test_gguf_inference_accepts_messages_and_plain_string() {
        let server = spawn_stub_worker().await;
        let base_url = server.base_url.clone();
        let launcher = Arc::new(StubWorkerLauncher::new(base_url, false));
        let (app, _launcher) = create_gguf_app(launcher).await;

        let path = create_dummy_gguf("inference");
        load_gguf_model(&app, "inference-model", &path, "lazy").await;

        let messages_response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/inference")
                    .header("Content-Type", "application/json")
                    .body(Body::from(
                        r#"{"model":"inference-model","input":{"messages":[{"role":"user","content":"hi"}]}}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(messages_response.status(), StatusCode::OK);

        let string_response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/inference")
                    .header("Content-Type", "application/json")
                    .body(Body::from(
                        r#"{"model":"inference-model","input":"hello"}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(string_response.status(), StatusCode::OK);

        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn test_gguf_missing_file_returns_clear_error() {
        let server = spawn_stub_worker().await;
        let base_url = server.base_url.clone();
        let launcher = Arc::new(StubWorkerLauncher::new(base_url, false));
        let (app, launcher) = create_gguf_app(launcher).await;

        let path = PathBuf::from("/nonexistent/missing.gguf");
        load_gguf_model(&app, "missing-model", &path, "lazy").await;

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/chat/completions")
                    .header("Content-Type", "application/json")
                    .body(Body::from(
                        r#"{"model":"missing-model","messages":[{"role":"user","content":"hi"}]}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(launcher.launch_count(), 0);

        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(json["error"].as_str().unwrap().contains("Model file not found"));
    }

    #[tokio::test]
    async fn test_gguf_startup_failure_returns_clear_error() {
        let server = spawn_stub_worker().await;
        let base_url = server.base_url.clone();
        let launcher = Arc::new(StubWorkerLauncher::new(base_url, true));
        let (app, launcher) = create_gguf_app(launcher).await;

        let path = create_dummy_gguf("fail");
        load_gguf_model(&app, "fail-model", &path, "lazy").await;

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/chat/completions")
                    .header("Content-Type", "application/json")
                    .body(Body::from(
                        r#"{"model":"fail-model","messages":[{"role":"user","content":"hi"}]}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(launcher.launch_count(), 0);

        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(json["error"]
            .as_str()
            .unwrap()
            .contains("test startup failure"));

        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn test_gguf_unload_terminates_worker() {
        let server = spawn_stub_worker().await;
        let base_url = server.base_url.clone();
        let launcher = Arc::new(StubWorkerLauncher::new(base_url, false));
        let (app, launcher) = create_gguf_app(launcher).await;

        let path = create_dummy_gguf("unload");
        load_gguf_model(&app, "unload-model", &path, "lazy").await;

        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/chat/completions")
                    .header("Content-Type", "application/json")
                    .body(Body::from(
                        r#"{"model":"unload-model","messages":[{"role":"user","content":"hi"}]}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(launcher.launch_count(), 1);

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/models/unload")
                    .header("Content-Type", "application/json")
                    .body(Body::from(r#"{"model_id": "unload-model"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(launcher.terminate_count(), 1);

        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn test_gguf_embeddings_single_string() {
        let server = spawn_stub_worker().await;
        let launcher = Arc::new(StubWorkerLauncher::new(server.base_url.clone(), false));
        let (app, _launcher) = create_gguf_app(launcher).await;

        let path = create_dummy_gguf("embed-single");
        load_gguf_model_with_capabilities(&app, "embed-model", &path, "lazy", &["embedding"])
            .await;

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/embeddings")
                    .header("Content-Type", "application/json")
                    .body(Body::from(r#"{"model":"embed-model","input":"Hello world"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);

        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["object"], "list");
        let data = json["data"].as_array().unwrap();
        assert_eq!(data.len(), 1);
        assert_eq!(data[0]["object"], "embedding");
        assert_eq!(data[0]["index"], 0);
        assert_eq!(
            data[0]["embedding"][0].as_f64().unwrap() as f32,
            0.1_f32
        );
        assert_eq!(
            data[0]["embedding"][1].as_f64().unwrap() as f32,
            0.2_f32
        );
        assert_eq!(json["usage"]["prompt_tokens"], 4);
        assert_eq!(json["usage"]["completion_tokens"], 0);
        assert_eq!(json["usage"]["total_tokens"], 4);

        let received_bodies = server.received.lock().unwrap();
        assert_eq!(received_bodies.len(), 1);
        assert_eq!(received_bodies[0]["model"], "embed-model");
        assert_eq!(received_bodies[0]["input"], "Hello world");

        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn test_gguf_embeddings_batch_string_array() {
        let server = spawn_stub_worker().await;
        let launcher = Arc::new(StubWorkerLauncher::new(server.base_url.clone(), false));
        let (app, _launcher) = create_gguf_app(launcher).await;

        let path = create_dummy_gguf("embed-batch");
        load_gguf_model_with_capabilities(&app, "embed-model", &path, "lazy", &["embedding"])
            .await;

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/embeddings")
                    .header("Content-Type", "application/json")
                    .body(Body::from(
                        r#"{"model":"embed-model","input":["one","two","three"]}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);

        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let data = json["data"].as_array().unwrap();
        assert_eq!(data.len(), 3);
        assert_eq!(data[0]["index"], 0);
        assert_eq!(data[1]["index"], 1);
        assert_eq!(data[2]["index"], 2);
        assert_eq!(
            data[2]["embedding"][0].as_f64().unwrap() as f32,
            2.1_f32
        );

        let received_bodies = server.received.lock().unwrap();
        assert_eq!(received_bodies.len(), 1);
        assert_eq!(
            received_bodies[0]["input"],
            serde_json::json!(["one", "two", "three"])
        );

        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn test_gguf_embeddings_chat_only_model_rejected_without_worker() {
        let server = spawn_stub_worker().await;
        let launcher = Arc::new(StubWorkerLauncher::new(server.base_url.clone(), false));
        let (app, launcher) = create_gguf_app(launcher).await;

        let path = create_dummy_gguf("chat-only-embed");
        load_gguf_model(&app, "chat-only-model", &path, "lazy").await;

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/embeddings")
                    .header("Content-Type", "application/json")
                    .body(Body::from(r#"{"model":"chat-only-model","input":"Hello"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(launcher.launch_count(), 0);
        assert!(server.received.lock().unwrap().is_empty());

        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(json["error"].as_str().unwrap().contains("not supported"));

        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn test_gguf_embeddings_empty_input_rejected_without_worker() {
        let server = spawn_stub_worker().await;
        let launcher = Arc::new(StubWorkerLauncher::new(server.base_url.clone(), false));
        let (app, launcher) = create_gguf_app(launcher).await;

        let path = create_dummy_gguf("embed-empty");
        load_gguf_model_with_capabilities(&app, "embed-model", &path, "lazy", &["embedding"])
            .await;

        let empty_string = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/embeddings")
                    .header("Content-Type", "application/json")
                    .body(Body::from(r#"{"model":"embed-model","input":""}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(empty_string.status(), StatusCode::BAD_REQUEST);

        let empty_array = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/embeddings")
                    .header("Content-Type", "application/json")
                    .body(Body::from(r#"{"model":"embed-model","input":[]}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(empty_array.status(), StatusCode::BAD_REQUEST);

        assert_eq!(launcher.launch_count(), 0);
        assert!(server.received.lock().unwrap().is_empty());

        let _ = std::fs::remove_file(&path);
    }

    fn chat_request(model: &str) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri("/api/v1/chat/completions")
            .header("Content-Type", "application/json")
            .body(Body::from(format!(
                r#"{{"model":"{}","messages":[{{"role":"user","content":"hi"}}]}}"#,
                model
            )))
            .unwrap()
    }

    fn embeddings_request(model: &str) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri("/api/v1/embeddings")
            .header("Content-Type", "application/json")
            .body(Body::from(format!(
                r#"{{"model":"{}","input":"hello"}}"#,
                model
            )))
            .unwrap()
    }

    fn gguf_load_body_with_capabilities_and_timeout(
        id: &str,
        path: &PathBuf,
        load_policy: &str,
        capabilities: &[&str],
        inference_timeout_secs: u64,
    ) -> String {
        serde_json::json!({
            "config": {
                "id": id,
                "name": id,
                "backend": "Gguf",
                "path": path.to_string_lossy(),
                "capabilities": capabilities,
                "load_policy": load_policy,
                "inference_timeout_secs": inference_timeout_secs
            }
        })
        .to_string()
    }

    async fn load_gguf_model_with_timeout(
        app: &axum::Router,
        id: &str,
        path: &PathBuf,
        load_policy: &str,
        inference_timeout_secs: u64,
    ) {
        load_gguf_model_with_capabilities_and_timeout(
            app,
            id,
            path,
            load_policy,
            &["chat"],
            inference_timeout_secs,
        )
        .await;
    }

    async fn load_gguf_model_with_capabilities_and_timeout(
        app: &axum::Router,
        id: &str,
        path: &PathBuf,
        load_policy: &str,
        capabilities: &[&str],
        inference_timeout_secs: u64,
    ) {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/models/load")
                    .header("Content-Type", "application/json")
                    .body(Body::from(gguf_load_body_with_capabilities_and_timeout(
                        id,
                        path,
                        load_policy,
                        capabilities,
                        inference_timeout_secs,
                    )))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }

    fn gguf_load_body_with_idle_ttl(
        id: &str,
        path: &PathBuf,
        idle_ttl_secs: Option<u64>,
    ) -> String {
        let mut config = serde_json::json!({
            "id": id,
            "name": id,
            "backend": "Gguf",
            "path": path.to_string_lossy(),
            "capabilities": ["chat"],
            "load_policy": "lazy",
        });
        if let Some(ttl) = idle_ttl_secs {
            config["idle_ttl_secs"] = serde_json::json!(ttl);
        }
        serde_json::json!({ "config": config }).to_string()
    }

    async fn load_gguf_model_with_idle_ttl(
        app: &axum::Router,
        id: &str,
        path: &PathBuf,
        idle_ttl_secs: Option<u64>,
    ) {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/models/load")
                    .header("Content-Type", "application/json")
                    .body(Body::from(gguf_load_body_with_idle_ttl(
                        id,
                        path,
                        idle_ttl_secs,
                    )))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }

    async fn assert_model_still_listed(app: &axum::Router, id: &str) {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let listed = json["data"]
            .as_array()
            .unwrap()
            .iter()
            .any(|model| model["id"] == id);
        assert!(listed, "idle eviction must keep {id} listed");

        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/v1/models/{id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["data"]["id"], id);
    }

    async fn wait_for<F>(mut condition: F, what: &str)
    where
        F: FnMut() -> bool,
    {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while tokio::time::Instant::now() < deadline {
            if condition() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("timed out waiting for {what}");
    }

    #[derive(Clone)]
    struct GatedState {
        received: Arc<Mutex<Vec<serde_json::Value>>>,
        pending: Arc<Mutex<VecDeque<oneshot::Sender<()>>>>,
    }

    async fn gated_chat_completions(
        State(state): State<GatedState>,
        Json(body): Json<serde_json::Value>,
    ) -> Json<serde_json::Value> {
        state.received.lock().unwrap().push(body);
        let (tx, rx) = oneshot::channel::<()>();
        state.pending.lock().unwrap().push_back(tx);
        let _ = rx.await;
        Json(serde_json::json!({
            "id": "gated-chat",
            "object": "chat.completion",
            "created": 1700000000_u64,
            "model": "stub-model",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "gated reply"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        }))
    }

    struct GatedStubServer {
        base_url: String,
        pending: Arc<Mutex<VecDeque<oneshot::Sender<()>>>>,
    }

    impl GatedStubServer {
        fn pending_len(&self) -> usize {
            self.pending.lock().unwrap().len()
        }

        fn release_one(&self) {
            let sender = self.pending.lock().unwrap().pop_front().expect("no pending request");
            let _ = sender.send(());
        }
    }

    async fn spawn_gated_stub_worker() -> GatedStubServer {
        let state = GatedState {
            received: Arc::new(Mutex::new(Vec::new())),
            pending: Arc::new(Mutex::new(VecDeque::new())),
        };
        let app = axum::Router::new()
            .route("/health", get(stub_health))
            .route("/v1/chat/completions", post(gated_chat_completions))
            .with_state(state.clone());

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        GatedStubServer {
            base_url: format!("http://{}", addr),
            pending: state.pending,
        }
    }

    struct DropSignal {
        tx: Option<oneshot::Sender<()>>,
    }

    impl Stream for DropSignal {
        type Item = Result<Bytes, std::convert::Infallible>;

        fn poll_next(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            Poll::Pending
        }
    }

    impl Drop for DropSignal {
        fn drop(&mut self) {
            if let Some(tx) = self.tx.take() {
                let _ = tx.send(());
            }
        }
    }

    #[derive(Clone)]
    struct TimeoutState {
        calls: Arc<AtomicUsize>,
        drop_rx: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
    }

    async fn timeout_chat_completions(
        State(state): State<TimeoutState>,
        Json(_body): Json<serde_json::Value>,
    ) -> Response {
        let call = state.calls.fetch_add(1, Ordering::SeqCst);
        if call == 0 {
            let (tx, rx) = oneshot::channel::<()>();
            *state.drop_rx.lock().unwrap() = Some(rx);
            let stream = DropSignal { tx: Some(tx) };
            return Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "application/json")
                .body(axum::body::Body::from_stream(stream))
                .unwrap();
        }

        Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "application/json")
            .body(axum::body::Body::from(Bytes::from(
                serde_json::json!({
                    "id": "fast-chat",
                    "object": "chat.completion",
                    "created": 1700000000_u64,
                    "model": "stub-model",
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "fast reply"},
                        "finish_reason": "stop"
                    }],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
                })
                .to_string(),
            )))
            .unwrap()
    }

    async fn timeout_embeddings(
        State(state): State<TimeoutState>,
        Json(_body): Json<serde_json::Value>,
    ) -> Response {
        let call = state.calls.fetch_add(1, Ordering::SeqCst);
        if call == 0 {
            let (tx, rx) = oneshot::channel::<()>();
            *state.drop_rx.lock().unwrap() = Some(rx);
            let stream = DropSignal { tx: Some(tx) };
            return Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "application/json")
                .body(axum::body::Body::from_stream(stream))
                .unwrap();
        }

        Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "application/json")
            .body(axum::body::Body::from(Bytes::from(
                serde_json::json!({
                    "object": "list",
                    "data": [{
                        "object": "embedding",
                        "embedding": [0.1, 0.2, 0.3],
                        "index": 0
                    }],
                    "model": "stub-embedding-model",
                    "usage": {"prompt_tokens": 1, "total_tokens": 1}
                })
                .to_string(),
            )))
            .unwrap()
    }

    struct TimeoutStubServer {
        base_url: String,
        drop_rx: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
    }

    impl TimeoutStubServer {
        fn take_drop_rx(&self) -> Option<oneshot::Receiver<()>> {
            self.drop_rx.lock().unwrap().take()
        }
    }

    async fn spawn_timeout_stub_worker() -> TimeoutStubServer {
        let state = TimeoutState {
            calls: Arc::new(AtomicUsize::new(0)),
            drop_rx: Arc::new(Mutex::new(None)),
        };
        let app = axum::Router::new()
            .route("/health", get(stub_health))
            .route("/v1/chat/completions", post(timeout_chat_completions))
            .route("/v1/embeddings", post(timeout_embeddings))
            .with_state(state.clone());

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        TimeoutStubServer {
            base_url: format!("http://{}", addr),
            drop_rx: state.drop_rx,
        }
    }

    async fn spawn_transport_error_stub_worker() -> (String, Arc<AtomicUsize>) {
        // A raw TCP stub is the deterministic way to force a connection-level
        // (transport) failure: axum/hyper turns a streaming body error into an
        // HTTP 502, which the backend correctly treats as a live worker.
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_for_task = calls.clone();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        tokio::spawn(async move {
            loop {
                let (mut socket, _) = match listener.accept().await {
                    Ok(accepted) => accepted,
                    Err(_) => break,
                };
                let calls = calls_for_task.clone();
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    let n = match socket.read(&mut buf).await {
                        Ok(n) if n > 0 => n,
                        _ => return,
                    };
                    let request = String::from_utf8_lossy(&buf[..n]);
                    let first_line = request.lines().next().unwrap_or("");
                    let path = first_line.split_whitespace().nth(1).unwrap_or("");

                    if path == "/health" {
                        let _ = socket
                            .write_all(
                                b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok",
                            )
                            .await;
                        return;
                    }

                    let call = calls.fetch_add(1, Ordering::SeqCst);
                    if call == 0 {
                        // Simulate a transport failure mid-response: send a valid
                        // head with an over-long content-length, then close the
                        // connection so the client hits an incomplete body error.
                        let _ = socket
                            .write_all(
                                b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 100\r\n\r\n{",
                            )
                            .await;
                        drop(socket);
                        return;
                    }

                    let body = if path == "/v1/embeddings" {
                        serde_json::json!({
                            "object": "list",
                            "data": [{
                                "object": "embedding",
                                "embedding": [0.1, 0.2, 0.3],
                                "index": 0
                            }],
                            "model": "stub-embedding-model",
                            "usage": {"prompt_tokens": 1, "total_tokens": 1}
                        })
                    } else {
                        serde_json::json!({
                            "id": "recovered-chat",
                            "object": "chat.completion",
                            "created": 1700000000_u64,
                            "model": "stub-model",
                            "choices": [{
                                "index": 0,
                                "message": {"role": "assistant", "content": "recovered reply"},
                                "finish_reason": "stop"
                            }],
                            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
                        })
                    }
                    .to_string();
                    let response = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = socket.write_all(response.as_bytes()).await;
                });
            }
        });

        (format!("http://{}", addr), calls)
    }

    #[tokio::test]
    async fn test_gguf_concurrent_cold_start_coalesces_and_health_stays_responsive() {
        let server = spawn_stub_worker().await;
        let launcher = Arc::new(StubWorkerLauncher::with_launch_delay(
            server.base_url.clone(),
            false,
            Some(Duration::from_millis(500)),
        ));
        let (app, launcher) = create_gguf_app(launcher).await;

        let path = create_dummy_gguf("coalesce");
        load_gguf_model(&app, "coalesce-model", &path, "lazy").await;

        let mut handles = Vec::new();
        for _ in 0..5 {
            let app = app.clone();
            handles.push(tokio::spawn(async move {
                app.oneshot(chat_request("coalesce-model")).await.unwrap()
            }));
        }

        tokio::time::sleep(Duration::from_millis(100)).await;
        let health_start = tokio::time::Instant::now();
        let health_response = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(health_response.status(), StatusCode::OK);
        assert!(
            health_start.elapsed() < Duration::from_millis(300),
            "health must not block on cold start"
        );

        for handle in handles {
            let response = handle.await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
        }

        assert_eq!(launcher.launch_count(), 1);

        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn test_gguf_max_concurrent_requests_serializes_inference() {
        let server = spawn_gated_stub_worker().await;
        let launcher = Arc::new(StubWorkerLauncher::new(server.base_url.clone(), false));
        let (app, launcher) = create_gguf_app(launcher).await;

        let path = create_dummy_gguf("serialize");
        load_gguf_model(&app, "serialize-model", &path, "lazy").await;

        let first = {
            let app = app.clone();
            tokio::spawn(async move {
                app.oneshot(chat_request("serialize-model")).await.unwrap()
            })
        };
        wait_for(|| server.pending_len() == 1, "first request to reach the stub").await;

        let second = {
            let app = app.clone();
            tokio::spawn(async move {
                app.oneshot(chat_request("serialize-model")).await.unwrap()
            })
        };

        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(
            server.pending_len(),
            1,
            "second request must wait for the concurrency permit"
        );

        server.release_one();
        let first_response = first.await.unwrap();
        assert_eq!(first_response.status(), StatusCode::OK);

        wait_for(|| server.pending_len() == 1, "second request to reach the stub").await;
        server.release_one();
        let second_response = second.await.unwrap();
        assert_eq!(second_response.status(), StatusCode::OK);

        assert_eq!(launcher.launch_count(), 1);

        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn test_gguf_timeout_aborts_request_and_releases_permit() {
        let server = spawn_timeout_stub_worker().await;
        let launcher = Arc::new(StubWorkerLauncher::new(server.base_url.clone(), false));
        let (app, _launcher) = create_gguf_app(launcher).await;

        let path = create_dummy_gguf("timeout");
        load_gguf_model_with_timeout(&app, "timeout-model", &path, "lazy", 1).await;

        let response = app
            .clone()
            .oneshot(chat_request("timeout-model"))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);

        wait_for(
            || server.drop_rx.lock().unwrap().is_some(),
            "stub to register the slow request",
        )
        .await;
        let drop_rx = server.take_drop_rx().unwrap();
        tokio::time::timeout(Duration::from_secs(5), drop_rx)
            .await
            .expect("stub should observe the upstream request being aborted")
            .expect("drop signal sender was dropped without signalling");

        let response = app
            .oneshot(chat_request("timeout-model"))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);

        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn test_gguf_per_request_timeout_override() {
        let server = spawn_timeout_stub_worker().await;
        let launcher = Arc::new(StubWorkerLauncher::new(server.base_url.clone(), false));
        let (app, _launcher) = create_gguf_app(launcher).await;

        let path = create_dummy_gguf("override");
        load_gguf_model(&app, "override-model", &path, "lazy").await;

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/inference")
                    .header("Content-Type", "application/json")
                    .body(Body::from(
                        r#"{"model":"override-model","input":"hi","parameters":{"timeout_secs":1}}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);

        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn test_gguf_recovers_after_worker_exit() {
        let server = spawn_stub_worker().await;
        let launcher = Arc::new(StubWorkerLauncher::new(server.base_url.clone(), false));
        let (app, launcher) = create_gguf_app(launcher).await;

        let path = create_dummy_gguf("crash");
        load_gguf_model(&app, "crash-model", &path, "lazy").await;

        let response = app
            .clone()
            .oneshot(chat_request("crash-model"))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(launcher.launch_count(), 1);

        server.shutdown().await;

        let fresh_server = spawn_stub_worker().await;
        launcher.set_base_url(fresh_server.base_url.clone());

        let response = app
            .oneshot(chat_request("crash-model"))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(launcher.launch_count(), 2);

        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn test_gguf_recovers_after_transport_error() {
        let (base_url, calls) = spawn_transport_error_stub_worker().await;
        let launcher = Arc::new(StubWorkerLauncher::new(base_url, false));
        let (app, launcher) = create_gguf_app(launcher).await;

        let path = create_dummy_gguf("transport");
        load_gguf_model(&app, "transport-model", &path, "lazy").await;

        let response = app
            .clone()
            .oneshot(chat_request("transport-model"))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(launcher.launch_count(), 1);

        let response = app
            .oneshot(chat_request("transport-model"))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(launcher.launch_count(), 2);
        assert_eq!(calls.load(Ordering::SeqCst), 2);

        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn test_gguf_chat_invalid_input_rejected_without_worker() {
        let server = spawn_stub_worker().await;
        let launcher = Arc::new(StubWorkerLauncher::new(server.base_url.clone(), false));
        let (app, launcher) = create_gguf_app(launcher).await;

        let path = create_dummy_gguf("chat-invalid");
        load_gguf_model(&app, "chat-model", &path, "lazy").await;

        let empty_messages = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/chat/completions")
                    .header("Content-Type", "application/json")
                    .body(Body::from(r#"{"model":"chat-model","messages":[]}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(empty_messages.status(), StatusCode::BAD_REQUEST);

        let empty_object = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/inference")
                    .header("Content-Type", "application/json")
                    .body(Body::from(r#"{"model":"chat-model","input":{}}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(empty_object.status(), StatusCode::BAD_REQUEST);

        assert_eq!(launcher.launch_count(), 0);
        assert!(server.received.lock().unwrap().is_empty());

        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn test_gguf_chat_embedding_only_model_rejected_without_worker() {
        let server = spawn_stub_worker().await;
        let launcher = Arc::new(StubWorkerLauncher::new(server.base_url.clone(), false));
        let (app, launcher) = create_gguf_app(launcher).await;

        let path = create_dummy_gguf("embed-only-chat");
        load_gguf_model_with_capabilities(&app, "embed-only-model", &path, "lazy", &["embedding"])
            .await;

        let response = app
            .oneshot(chat_request("embed-only-model"))
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(launcher.launch_count(), 0);
        assert!(server.received.lock().unwrap().is_empty());

        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(json["error"].as_str().unwrap().contains("not supported"));

        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn test_gguf_embeddings_timeout_aborts_request_and_releases_permit() {
        let server = spawn_timeout_stub_worker().await;
        let launcher = Arc::new(StubWorkerLauncher::new(server.base_url.clone(), false));
        let (app, _launcher) = create_gguf_app(launcher).await;

        let path = create_dummy_gguf("embed-timeout");
        load_gguf_model_with_capabilities_and_timeout(
            &app,
            "embed-timeout-model",
            &path,
            "lazy",
            &["embedding"],
            1,
        )
        .await;

        let response = app
            .clone()
            .oneshot(embeddings_request("embed-timeout-model"))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);

        wait_for(
            || server.drop_rx.lock().unwrap().is_some(),
            "stub to register the slow embedding request",
        )
        .await;
        let drop_rx = server.take_drop_rx().unwrap();
        tokio::time::timeout(Duration::from_secs(5), drop_rx)
            .await
            .expect("stub should observe the upstream embedding request being aborted")
            .expect("drop signal sender was dropped without signalling");

        let response = app
            .oneshot(embeddings_request("embed-timeout-model"))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["data"].as_array().unwrap().len(), 1);

        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn test_gguf_embeddings_recovers_after_transport_error() {
        let (base_url, calls) = spawn_transport_error_stub_worker().await;
        let launcher = Arc::new(StubWorkerLauncher::new(base_url, false));
        let (app, launcher) = create_gguf_app(launcher).await;

        let path = create_dummy_gguf("embed-transport");
        load_gguf_model_with_capabilities(
            &app,
            "embed-transport-model",
            &path,
            "lazy",
            &["embedding"],
        )
        .await;

        let response = app
            .clone()
            .oneshot(embeddings_request("embed-transport-model"))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(launcher.launch_count(), 1);

        let response = app
            .oneshot(embeddings_request("embed-transport-model"))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(launcher.launch_count(), 2);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["data"].as_array().unwrap().len(), 1);

        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn test_idle_ttl_stops_sidecar_keeps_registration_and_restarts() {
        let server = spawn_stub_worker().await;
        let launcher = Arc::new(StubWorkerLauncher::new(server.base_url.clone(), false));
        let (app, launcher) = create_gguf_app(launcher).await;

        let path = create_dummy_gguf("idle");
        load_gguf_model_with_idle_ttl(&app, "idle-model", &path, Some(1)).await;

        let response = app
            .clone()
            .oneshot(chat_request("idle-model"))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(launcher.launch_count(), 1);
        assert_eq!(launcher.terminate_count(), 0);

        wait_for(
            || launcher.terminate_count() == 1,
            "idle sidecar to be stopped",
        )
        .await;
        assert_model_still_listed(&app, "idle-model").await;

        let response = app
            .oneshot(chat_request("idle-model"))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["choices"][0]["message"]["content"], "stub reply");
        assert_eq!(launcher.launch_count(), 2);

        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn test_in_flight_request_is_not_idle_evicted() {
        let server = spawn_gated_stub_worker().await;
        let launcher = Arc::new(StubWorkerLauncher::new(server.base_url.clone(), false));
        let (app, launcher) = create_gguf_app(launcher).await;

        let path = create_dummy_gguf("inflight");
        load_gguf_model_with_idle_ttl(&app, "inflight-model", &path, Some(1)).await;

        let pending = {
            let app = app.clone();
            tokio::spawn(async move { app.oneshot(chat_request("inflight-model")).await.unwrap() })
        };
        wait_for(
            || server.pending_len() == 1,
            "in-flight request to reach the stub",
        )
        .await;

        tokio::time::sleep(Duration::from_millis(1500)).await;
        assert_eq!(
            launcher.terminate_count(),
            0,
            "in-flight request must not be idle-evicted"
        );

        server.release_one();
        let response = pending.await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(launcher.launch_count(), 1);

        wait_for(
            || launcher.terminate_count() == 1,
            "sidecar to stop once the request is idle",
        )
        .await;
        assert_model_still_listed(&app, "inflight-model").await;

        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn test_unset_or_zero_idle_ttl_is_never_evicted() {
        let server = spawn_stub_worker().await;
        let launcher = Arc::new(StubWorkerLauncher::new(server.base_url.clone(), false));
        let (app, launcher) = create_gguf_app(launcher).await;

        let ttl_path = create_dummy_gguf("ttl");
        let zero_path = create_dummy_gguf("zero");
        let unset_path = create_dummy_gguf("unset");
        load_gguf_model_with_idle_ttl(&app, "ttl-model", &ttl_path, Some(1)).await;
        load_gguf_model_with_idle_ttl(&app, "zero-model", &zero_path, Some(0)).await;
        load_gguf_model_with_idle_ttl(&app, "unset-model", &unset_path, None).await;

        for model in ["ttl-model", "zero-model", "unset-model"] {
            let response = app.clone().oneshot(chat_request(model)).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
        }
        assert_eq!(launcher.launch_count(), 3);

        wait_for(
            || launcher.terminate_count() >= 1,
            "configured idle sidecar to stop",
        )
        .await;
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert_eq!(
            launcher.terminate_count(),
            1,
            "unset and zero idle_ttl_secs must not stop a sidecar"
        );

        for model in ["zero-model", "unset-model"] {
            let response = app.clone().oneshot(chat_request(model)).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert_model_still_listed(&app, model).await;
        }
        assert_eq!(
            launcher.launch_count(),
            3,
            "surviving sidecars must not have been restarted"
        );

        let _ = std::fs::remove_file(&ttl_path);
        let _ = std::fs::remove_file(&zero_path);
        let _ = std::fs::remove_file(&unset_path);
    }

    #[tokio::test]
    async fn test_idle_reaper_stops_when_manager_shuts_down() {
        let server = spawn_stub_worker().await;
        let launcher = Arc::new(StubWorkerLauncher::new(server.base_url.clone(), false));
        let (app, launcher, manager) = create_gguf_app_with_manager(launcher).await;

        let path = create_dummy_gguf("reaper-stop");
        load_gguf_model_with_idle_ttl(&app, "reaper-model", &path, Some(1)).await;

        let response = app
            .clone()
            .oneshot(chat_request("reaper-model"))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(launcher.launch_count(), 1);

        manager.shutdown().await.unwrap();
        assert_eq!(launcher.terminate_count(), 1);
        assert_model_still_listed(&app, "reaper-model").await;

        let response = app
            .clone()
            .oneshot(chat_request("reaper-model"))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(launcher.launch_count(), 2);

        tokio::time::sleep(Duration::from_millis(1500)).await;
        assert_eq!(
            launcher.terminate_count(),
            1,
            "reaper must not evict after manager shutdown"
        );

        let _ = std::fs::remove_file(&path);
    }

    async fn create_mlx_app(
        launcher: Arc<StubWorkerLauncher>,
    ) -> (axum::Router, Arc<StubWorkerLauncher>) {
        let dyn_launcher: Arc<dyn WorkerLauncher> = launcher.clone();
        let model_manager = Arc::new(ModelManager::with_mlx_launcher(dyn_launcher));
        let scheduler = Arc::new(Scheduler::new(model_manager.clone()));
        let metrics = create_shared_metrics();
        let app = create_router(model_manager.clone(), scheduler, metrics);
        (app, launcher)
    }

    fn create_dummy_mlx_dir(id: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("{}-mlx-{}", id, uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    async fn load_mlx_model(
        app: &axum::Router,
        id: &str,
        dir: &PathBuf,
        capabilities: &[&str],
        metadata: serde_json::Value,
    ) {
        let body = serde_json::json!({
            "config": {
                "id": id,
                "name": id,
                "backend": "Mlx",
                "path": dir.to_string_lossy(),
                "capabilities": capabilities,
                "metadata": metadata,
                "load_policy": "lazy",
            }
        })
        .to_string();

        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/models/load")
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_mlx_chat_sends_model_path_and_unload_terminates_worker() {
        let server = spawn_stub_worker().await;
        let launcher = Arc::new(StubWorkerLauncher::new(server.base_url.clone(), false));
        let (app, launcher) = create_mlx_app(launcher).await;

        let dir = create_dummy_mlx_dir("chat");
        load_mlx_model(&app, "mlx-chat", &dir, &["chat"], serde_json::json!({})).await;
        assert_eq!(launcher.launch_count(), 0);

        let response = app
            .clone()
            .oneshot(chat_request("mlx-chat"))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body_bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body_bytes).unwrap();
        assert_eq!(json["model"], "mlx-chat");
        assert!(json["choices"][0]["message"]["content"].is_string());
        assert_eq!(json["usage"]["total_tokens"], 10);

        let received = server.received.lock().unwrap().clone();
        assert_eq!(received.len(), 1);
        assert_eq!(received[0]["model"], dir.to_string_lossy().as_ref());

        let unload = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/models/unload")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({"model_id": "mlx-chat"}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(unload.status(), StatusCode::OK);
        assert_eq!(launcher.terminate_count(), 1);

        server.shutdown().await;
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_mlx_embedding_and_upstream_model_override() {
        let server = spawn_stub_worker().await;
        let launcher = Arc::new(StubWorkerLauncher::new(server.base_url.clone(), false));
        let (app, launcher) = create_mlx_app(launcher).await;

        let dir = create_dummy_mlx_dir("embed");
        load_mlx_model(
            &app,
            "mlx-embed",
            &dir,
            &["embedding"],
            serde_json::json!({"upstream_model": "custom/embed-model"}),
        )
        .await;

        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/embeddings")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({
                            "model": "mlx-embed",
                            "input": ["hello", "world"]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body_bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body_bytes).unwrap();
        assert_eq!(json["model"], "mlx-embed");
        assert_eq!(json["data"].as_array().unwrap().len(), 2);

        let received = server.received.lock().unwrap().clone();
        assert_eq!(received.len(), 1);
        assert_eq!(received[0]["model"], "custom/embed-model");
        assert_eq!(received[0]["input"], serde_json::json!(["hello", "world"]));
        assert_eq!(launcher.launch_count(), 1);

        server.shutdown().await;
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_mlx_invalid_request_rejected_before_launch() {
        let server = spawn_stub_worker().await;
        let launcher = Arc::new(StubWorkerLauncher::new(server.base_url.clone(), false));
        let (app, launcher) = create_mlx_app(launcher).await;

        let dir = create_dummy_mlx_dir("invalid");
        load_mlx_model(
            &app,
            "mlx-chat-invalid",
            &dir,
            &["chat"],
            serde_json::json!({}),
        )
        .await;

        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({
                            "model": "mlx-chat-invalid",
                            "messages": []
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(launcher.launch_count(), 0);

        server.shutdown().await;
        let _ = std::fs::remove_dir_all(&dir);
    }
}
