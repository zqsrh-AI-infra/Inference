use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use tracing::info;

use crate::backends::{BackendType, ModelBackend};
use crate::config::ModelConfig;
use crate::inference::{
    Capability, ChatChoice, ChatMessage, ChatResponse, EmbeddingData, EmbeddingResponse,
    InferenceError, InferenceRequest, InferenceResponse, Usage,
};

use super::supervisor::{PathRequirement, WorkerLease, WorkerSupervisor};
use super::worker::WorkerLauncher;

struct UpstreamRequest {
    path: &'static str,
    body: serde_json::Value,
}

pub struct SidecarBackendOptions {
    pub backend_type: BackendType,
    pub server_name: &'static str,
    pub upstream_model: String,
    pub path_requirement: PathRequirement,
}

pub struct OpenAiSidecarBackend {
    config: ModelConfig,
    options: SidecarBackendOptions,
    supervisor: WorkerSupervisor,
    client: reqwest::Client,
    semaphore: Arc<tokio::sync::Semaphore>,
}

impl OpenAiSidecarBackend {
    pub fn new(
        config: &ModelConfig,
        launcher: Arc<dyn WorkerLauncher>,
        options: SidecarBackendOptions,
    ) -> Result<Self, InferenceError> {
        let max_concurrent_requests = config.max_concurrent_requests.unwrap_or(1).max(1);
        let supervisor = WorkerSupervisor::new_with_path_requirement(
            config,
            launcher,
            options.path_requirement,
        );

        Ok(Self {
            config: config.clone(),
            options,
            supervisor,
            client: reqwest::Client::new(),
            semaphore: Arc::new(tokio::sync::Semaphore::new(max_concurrent_requests)),
        })
    }

    fn prepare_request(
        &self,
        capability: Capability,
        input: &serde_json::Value,
    ) -> Result<UpstreamRequest, InferenceError> {
        match capability {
            Capability::Chat => self.build_chat_request(input),
            Capability::Embedding => self.build_embedding_request(input),
            _ => Err(InferenceError::CapabilityNotSupported(capability.to_string())),
        }
    }

    fn build_chat_request(
        &self,
        input: &serde_json::Value,
    ) -> Result<UpstreamRequest, InferenceError> {
        let messages = parse_messages(input)?;
        let temperature = input
            .get("temperature")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.7);
        let top_p = input.get("top_p").and_then(|v| v.as_f64());
        let max_tokens = input.get("max_tokens").and_then(|v| v.as_u64());

        let mut body = serde_json::Map::new();
        body.insert(
            "model".to_string(),
            serde_json::json!(self.options.upstream_model),
        );
        body.insert("messages".to_string(), serde_json::json!(messages));
        body.insert("temperature".to_string(), serde_json::json!(temperature));
        body.insert("stream".to_string(), serde_json::json!(false));
        if let Some(top_p) = top_p {
            body.insert("top_p".to_string(), serde_json::json!(top_p));
        }
        if let Some(max_tokens) = max_tokens {
            body.insert("max_tokens".to_string(), serde_json::json!(max_tokens));
        }

        Ok(UpstreamRequest {
            path: "/v1/chat/completions",
            body: serde_json::Value::Object(body),
        })
    }

    fn build_embedding_request(
        &self,
        input: &serde_json::Value,
    ) -> Result<UpstreamRequest, InferenceError> {
        let raw_input = input
            .get("input")
            .cloned()
            .unwrap_or(serde_json::Value::Null);
        let embedding_input = parse_embedding_input(&raw_input)?;

        let mut body = serde_json::Map::new();
        body.insert(
            "model".to_string(),
            serde_json::json!(self.options.upstream_model),
        );
        body.insert("input".to_string(), embedding_input);

        Ok(UpstreamRequest {
            path: "/v1/embeddings",
            body: serde_json::Value::Object(body),
        })
    }

    async fn execute_upstream(
        &self,
        request: &UpstreamRequest,
        timeout_secs: u64,
    ) -> Result<serde_json::Value, InferenceError> {
        // Acquire the lease before waiting for a concurrency permit so queued
        // callers count as in-flight and cannot be idle-evicted while waiting.
        let lease = self.supervisor.acquire().await?;

        // Own the concurrency permit for the whole upstream request lifecycle so
        // it is released exactly once, after success, failure, or timeout.
        let _permit = self
            .semaphore
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| InferenceError::BackendError("Inference semaphore closed".to_string()))?;

        let url = format!(
            "{}{}",
            lease.base_url().trim_end_matches('/'),
            request.path
        );

        // Bound only the upstream HTTP round trip, not launch or permit queueing.
        tokio::time::timeout(
            Duration::from_secs(timeout_secs),
            self.post_json(&url, &request.body, &lease),
        )
        .await
        .map_err(|_| {
            InferenceError::InferenceTimeout(format!(
                "Inference for model '{}' timed out after {}s",
                self.config.id, timeout_secs
            ))
        })?
    }

    async fn post_json(
        &self,
        url: &str,
        body: &serde_json::Value,
        lease: &WorkerLease,
    ) -> Result<serde_json::Value, InferenceError> {
        let server_name = self.options.server_name;
        let response = match self.client.post(url).json(body).send().await {
            Ok(response) => response,
            Err(e) => {
                lease.report_failure().await;
                return Err(InferenceError::BackendError(format!(
                    "Failed to reach {} at {}: {}",
                    server_name, url, e
                )));
            }
        };

        let status = response.status();
        if !status.is_success() {
            let text = response.text().await.unwrap_or_default();
            return Err(InferenceError::BackendError(format!(
                "{} returned {}: {}",
                server_name, status, text
            )));
        }

        match response.json().await {
            Ok(upstream) => Ok(upstream),
            Err(e) if e.is_body() => {
                // Body read failure = connection dropped mid-response (worker died).
                lease.report_failure().await;
                Err(InferenceError::BackendError(format!(
                    "Connection to {} dropped while reading response: {}",
                    server_name, e
                )))
            }
            Err(e) => Err(InferenceError::BackendError(format!(
                "Failed to decode {} response: {}",
                server_name, e
            ))),
        }
    }

    fn resolve_timeout_secs(&self, parameters: &HashMap<String, serde_json::Value>) -> u64 {
        parameters
            .get("timeout_secs")
            .and_then(|v| v.as_u64())
            .unwrap_or(self.config.inference_timeout_secs)
    }

    fn map_response(
        &self,
        capability: Capability,
        upstream: serde_json::Value,
    ) -> Result<InferenceResponse, InferenceError> {
        match capability {
            Capability::Chat => Ok(InferenceResponse::Chat(self.map_chat_response(upstream)?)),
            Capability::Embedding => Ok(InferenceResponse::Embedding(
                self.map_embedding_response(upstream)?,
            )),
            _ => Err(InferenceError::CapabilityNotSupported(capability.to_string())),
        }
    }

    fn map_embedding_response(
        &self,
        upstream: serde_json::Value,
    ) -> Result<EmbeddingResponse, InferenceError> {
        let data = upstream
            .get("data")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                InferenceError::BackendError(format!(
                    "{} embedding response missing 'data'",
                    self.options.server_name
                ))
            })?;

        let mapped_data: Vec<EmbeddingData> = data
            .iter()
            .enumerate()
            .map(|(fallback_index, item)| {
                let embedding = item
                    .get("embedding")
                    .and_then(|v| v.as_array())
                    .map(|values| {
                        values
                            .iter()
                            .filter_map(|v| v.as_f64().map(|f| f as f32))
                            .collect()
                    })
                    .unwrap_or_default();
                let index = item
                    .get("index")
                    .and_then(|v| v.as_u64())
                    .map(|i| i as usize)
                    .unwrap_or(fallback_index);

                EmbeddingData {
                    object: "embedding".to_string(),
                    embedding,
                    index,
                }
            })
            .collect();

        let usage = parse_usage(&upstream);

        Ok(EmbeddingResponse {
            object: "list".to_string(),
            data: mapped_data,
            model: self.config.id.clone(),
            usage,
        })
    }

    fn map_chat_response(
        &self,
        upstream: serde_json::Value,
    ) -> Result<ChatResponse, InferenceError> {
        let created = upstream
            .get("created")
            .and_then(|v| v.as_u64())
            .unwrap_or_else(now_unix);
        let id = upstream
            .get("id")
            .and_then(|v| v.as_str())
            .map(String::from)
            .unwrap_or_else(|| format!("chat-{}", uuid::Uuid::new_v4()));

        let choices = upstream
            .get("choices")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                InferenceError::BackendError(format!(
                    "{} response missing 'choices'",
                    self.options.server_name
                ))
            })?;

        let mapped_choices: Vec<ChatChoice> = choices
            .iter()
            .enumerate()
            .map(|(index, choice)| {
                let message = choice
                    .get("message")
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({}));
                let content = message
                    .get("content")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let role = message
                    .get("role")
                    .and_then(|v| v.as_str())
                    .unwrap_or("assistant")
                    .to_string();
                let finish_reason = choice
                    .get("finish_reason")
                    .and_then(|v| v.as_str())
                    .map(String::from);

                ChatChoice {
                    index,
                    message: ChatMessage { role, content },
                    finish_reason,
                }
            })
            .collect();

        let usage = parse_usage(&upstream);

        Ok(ChatResponse {
            id,
            object: "chat.completion".to_string(),
            created,
            model: self.config.id.clone(),
            choices: mapped_choices,
            usage,
        })
    }

    fn determine_capability(
        &self,
        input: &serde_json::Value,
    ) -> Result<Capability, InferenceError> {
        if let Some(cap_str) = input.get("capability").and_then(|v| v.as_str()) {
            let cap = cap_str
                .parse::<Capability>()
                .map_err(|_| InferenceError::CapabilityNotSupported(cap_str.to_string()))?;
            if !self.config.capabilities.contains(&cap) {
                return Err(InferenceError::CapabilityNotSupported(format!(
                    "Capability '{}' is not supported by model '{}'",
                    cap_str, self.config.id
                )));
            }
            Ok(cap)
        } else if self.config.capabilities.contains(&Capability::Chat) {
            Ok(Capability::Chat)
        } else if self.config.capabilities.contains(&Capability::Embedding) {
            Ok(Capability::Embedding)
        } else {
            Ok(self
                .config
                .capabilities
                .first()
                .cloned()
                .unwrap_or(Capability::Chat))
        }
    }
}

fn parse_usage(upstream: &serde_json::Value) -> Usage {
    let usage = upstream
        .get("usage")
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));
    Usage {
        prompt_tokens: usage
            .get("prompt_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize,
        completion_tokens: usage
            .get("completion_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize,
        total_tokens: usage
            .get("total_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize,
    }
}

fn parse_embedding_input(input: &serde_json::Value) -> Result<serde_json::Value, InferenceError> {
    match input {
        serde_json::Value::String(s) => {
            if s.is_empty() {
                return Err(InferenceError::InvalidRequest(
                    "embedding input string is empty".to_string(),
                ));
            }
            Ok(serde_json::Value::String(s.clone()))
        }
        serde_json::Value::Array(items) => {
            if items.is_empty() {
                return Err(InferenceError::InvalidRequest(
                    "embedding input array is empty".to_string(),
                ));
            }

            let mut strings = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    serde_json::Value::String(s) => {
                        if s.is_empty() {
                            return Err(InferenceError::InvalidRequest(
                                "embedding input array contains an empty string".to_string(),
                            ));
                        }
                        strings.push(serde_json::Value::String(s.clone()));
                    }
                    _ => {
                        return Err(InferenceError::InvalidRequest(
                            "embedding input must be a string or an array of strings".to_string(),
                        ))
                    }
                }
            }
            Ok(serde_json::Value::Array(strings))
        }
        _ => Err(InferenceError::InvalidRequest(
            "embedding input must be a string or an array of strings".to_string(),
        )),
    }
}

fn parse_messages(input: &serde_json::Value) -> Result<Vec<ChatMessage>, InferenceError> {
    if let Some(msgs) = input
        .get("messages")
        .and_then(|v| serde_json::from_value::<Vec<ChatMessage>>(v.clone()).ok())
    {
        if msgs.is_empty() {
            return Err(InferenceError::InvalidRequest(
                "messages array is empty, at least one message is required".to_string(),
            ));
        }
        return Ok(msgs);
    }

    if let Some(text) = input.as_str() {
        return Ok(vec![ChatMessage {
            role: "user".to_string(),
            content: text.to_string(),
        }]);
    }

    if let Some(text) = input.get("input").and_then(|v| v.as_str()) {
        return Ok(vec![ChatMessage {
            role: "user".to_string(),
            content: text.to_string(),
        }]);
    }

    Err(InferenceError::InvalidRequest(
        "No messages or string input found. Provide 'messages' array or a string 'input'."
            .to_string(),
    ))
}

fn now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs()
}

#[async_trait]
impl ModelBackend for OpenAiSidecarBackend {
    async fn infer(
        &self,
        request: InferenceRequest,
    ) -> Result<InferenceResponse, InferenceError> {
        let capability = self.determine_capability(&request.input)?;
        let upstream_request = self.prepare_request(capability, &request.input)?;
        let timeout_secs = self.resolve_timeout_secs(&request.parameters);
        let upstream_response = self
            .execute_upstream(&upstream_request, timeout_secs)
            .await?;
        self.map_response(capability, upstream_response)
    }

    fn get_model_info(&self) -> crate::backends::ModelInfo {
        crate::backends::ModelInfo {
            id: self.config.id.clone(),
            name: self.config.name.clone(),
            backend: self.options.backend_type,
            capabilities: self.config.capabilities.clone(),
            metadata: self.config.metadata.clone(),
        }
    }

    fn capabilities(&self) -> Vec<Capability> {
        self.config.capabilities.clone()
    }

    async fn warmup(&self) -> Result<(), InferenceError> {
        info!(
            "Warming up {} backend for model: {}",
            self.options.backend_type, self.config.id
        );
        self.supervisor.warmup().await
    }

    async fn shutdown(&self) -> Result<(), InferenceError> {
        self.supervisor.shutdown().await;
        Ok(())
    }
}
