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

    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use async_trait::async_trait;
    use axum::extract::State;
    use axum::routing::{get, post};
    use axum::Json;
    use inference_gateway::backends::gguf::{WorkerHandle, WorkerLauncher};
    use inference_gateway::config::ModelConfig;
    use inference_gateway::inference::InferenceError;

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
        base_url: String,
        launch_count: Arc<AtomicUsize>,
        terminate_count: Arc<AtomicUsize>,
        fail_launch: bool,
    }

    impl StubWorkerLauncher {
        fn new(base_url: String, fail_launch: bool) -> Self {
            Self {
                base_url,
                launch_count: Arc::new(AtomicUsize::new(0)),
                terminate_count: Arc::new(AtomicUsize::new(0)),
                fail_launch,
            }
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
            Ok(Box::new(StubWorkerHandle {
                base_url: self.base_url.clone(),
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

    async fn spawn_stub_worker() -> (String, Arc<Mutex<Vec<serde_json::Value>>>) {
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
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        (format!("http://{}", addr), received)
    }

    async fn create_gguf_app(
        launcher: Arc<StubWorkerLauncher>,
    ) -> (axum::Router, Arc<StubWorkerLauncher>) {
        let dyn_launcher: Arc<dyn WorkerLauncher> = launcher.clone();
        let model_manager = Arc::new(ModelManager::with_gguf_launcher(dyn_launcher));
        let scheduler = Arc::new(Scheduler::new(model_manager.clone()));
        let metrics = create_shared_metrics();
        let app = create_router(model_manager, scheduler, metrics);
        (app, launcher)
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
        let (base_url, _received) = spawn_stub_worker().await;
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
        let (base_url, _received) = spawn_stub_worker().await;
        let launcher = Arc::new(StubWorkerLauncher::new(base_url, false));
        let (app, launcher) = create_gguf_app(launcher).await;

        let path = create_dummy_gguf("eager");
        load_gguf_model(&app, "eager-model", &path, "eager").await;

        assert_eq!(launcher.launch_count(), 1);

        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn test_gguf_chat_forwards_parameters_and_usage() {
        let (base_url, received) = spawn_stub_worker().await;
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
        let (base_url, _received) = spawn_stub_worker().await;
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
        let (base_url, _received) = spawn_stub_worker().await;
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
        let (base_url, _received) = spawn_stub_worker().await;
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
        let (base_url, _received) = spawn_stub_worker().await;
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
        let (base_url, received) = spawn_stub_worker().await;
        let launcher = Arc::new(StubWorkerLauncher::new(base_url, false));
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

        let received_bodies = received.lock().unwrap();
        assert_eq!(received_bodies.len(), 1);
        assert_eq!(received_bodies[0]["model"], "embed-model");
        assert_eq!(received_bodies[0]["input"], "Hello world");

        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn test_gguf_embeddings_batch_string_array() {
        let (base_url, received) = spawn_stub_worker().await;
        let launcher = Arc::new(StubWorkerLauncher::new(base_url, false));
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

        let received_bodies = received.lock().unwrap();
        assert_eq!(received_bodies.len(), 1);
        assert_eq!(
            received_bodies[0]["input"],
            serde_json::json!(["one", "two", "three"])
        );

        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn test_gguf_embeddings_chat_only_model_rejected_without_worker() {
        let (base_url, received) = spawn_stub_worker().await;
        let launcher = Arc::new(StubWorkerLauncher::new(base_url, false));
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
        assert!(received.lock().unwrap().is_empty());

        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(json["error"].as_str().unwrap().contains("not supported"));

        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn test_gguf_embeddings_empty_input_rejected_without_worker() {
        let (base_url, received) = spawn_stub_worker().await;
        let launcher = Arc::new(StubWorkerLauncher::new(base_url, false));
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
        assert!(received.lock().unwrap().is_empty());

        let _ = std::fs::remove_file(&path);
    }
}
