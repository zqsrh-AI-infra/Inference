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

use super::launcher::{ProcessWorkerLauncher, WorkerLauncher};
use super::worker_supervisor::{WorkerLease, WorkerSupervisor};

pub struct GgufBackend {
    config: ModelConfig,
    supervisor: WorkerSupervisor,
    client: reqwest::Client,
    semaphore: Arc<tokio::sync::Semaphore>,
}

impl GgufBackend {
    pub fn new(config: &ModelConfig) -> Result<Self, InferenceError> {
        Self::new_with_launcher(config, Arc::new(ProcessWorkerLauncher::new()))
    }

    pub fn new_with_launcher(
        config: &ModelConfig,
        launcher: Arc<dyn WorkerLauncher>,
    ) -> Result<Self, InferenceError> {
        let max_concurrent_requests = config.max_concurrent_requests.unwrap_or(1).max(1);

        Ok(Self {
            config: config.clone(),
            supervisor: WorkerSupervisor::new(config, launcher),
            client: reqwest::Client::new(),
            semaphore: Arc::new(tokio::sync::Semaphore::new(max_concurrent_requests)),
        })
    }

    async fn infer_chat(
        &self,
        input: serde_json::Value,
        parameters: &HashMap<String, serde_json::Value>,
    ) -> Result<ChatResponse, InferenceError> {
        let lease = self.supervisor.acquire().await?;

        // Own the concurrency permit for the whole upstream request lifecycle so
        // it is released exactly once, after success, failure, or timeout.
        let _permit = self
            .semaphore
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| InferenceError::BackendError("Inference semaphore closed".to_string()))?;

        let messages = parse_messages(&input)?;
        let temperature = input
            .get("temperature")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.7);
        let top_p = input.get("top_p").and_then(|v| v.as_f64());
        let max_tokens = input.get("max_tokens").and_then(|v| v.as_u64());

        let mut body = serde_json::Map::new();
        body.insert("model".to_string(), serde_json::json!(self.config.id));
        body.insert("messages".to_string(), serde_json::json!(messages));
        body.insert("temperature".to_string(), serde_json::json!(temperature));
        body.insert("stream".to_string(), serde_json::json!(false));
        if let Some(top_p) = top_p {
            body.insert("top_p".to_string(), serde_json::json!(top_p));
        }
        if let Some(max_tokens) = max_tokens {
            body.insert("max_tokens".to_string(), serde_json::json!(max_tokens));
        }

        let url = format!("{}/v1/chat/completions", lease.base_url().trim_end_matches('/'));
        let timeout_secs = self.resolve_timeout_secs(parameters);
        let body = serde_json::Value::Object(body);

        let upstream = tokio::time::timeout(
            Duration::from_secs(timeout_secs),
            self.post_chat(&url, &body, &lease),
        )
        .await
        .map_err(|_| {
            InferenceError::InferenceTimeout(format!(
                "Inference for model '{}' timed out after {}s",
                self.config.id, timeout_secs
            ))
        })??;

        Ok(self.map_chat_response(upstream)?)
    }

    async fn post_chat(
        &self,
        url: &str,
        body: &serde_json::Value,
        lease: &WorkerLease,
    ) -> Result<serde_json::Value, InferenceError> {
        let response = match self.client.post(url).json(body).send().await {
            Ok(response) => response,
            Err(e) => {
                lease.report_failure().await;
                return Err(InferenceError::BackendError(format!(
                    "Failed to reach llama-server at {}: {}",
                    url, e
                )));
            }
        };

        let status = response.status();
        if !status.is_success() {
            let text = response.text().await.unwrap_or_default();
            return Err(InferenceError::BackendError(format!(
                "llama-server returned {}: {}",
                status, text
            )));
        }

        match response.json().await {
            Ok(upstream) => Ok(upstream),
            Err(e) if e.is_body() => {
                // Body read failure = connection dropped mid-response (worker died).
                lease.report_failure().await;
                Err(InferenceError::BackendError(format!(
                    "Connection to llama-server dropped while reading response: {}",
                    e
                )))
            }
            Err(e) => Err(InferenceError::BackendError(format!(
                "Failed to decode llama-server response: {}",
                e
            ))),
        }
    }

    fn resolve_timeout_secs(&self, parameters: &HashMap<String, serde_json::Value>) -> u64 {
        parameters
            .get("timeout_secs")
            .and_then(|v| v.as_u64())
            .unwrap_or(self.config.inference_timeout_secs)
    }

    async fn infer_embedding(
        &self,
        input: serde_json::Value,
        parameters: &HashMap<String, serde_json::Value>,
    ) -> Result<EmbeddingResponse, InferenceError> {
        // Validate before launch so a bad embedding input does not start a worker.
        let raw_input = input
            .get("input")
            .cloned()
            .unwrap_or(serde_json::Value::Null);
        let embedding_input = parse_embedding_input(&raw_input)?;
        let lease = self.supervisor.acquire().await?;

        // Same permit + timeout policy as infer_chat; post_chat owns stale-handle reset.
        let _permit = self
            .semaphore
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| InferenceError::BackendError("Inference semaphore closed".to_string()))?;

        let mut body = serde_json::Map::new();
        body.insert("model".to_string(), serde_json::json!(self.config.id));
        body.insert("input".to_string(), embedding_input);

        let url = format!("{}/v1/embeddings", lease.base_url().trim_end_matches('/'));
        let timeout_secs = self.resolve_timeout_secs(parameters);
        let body = serde_json::Value::Object(body);

        let upstream = tokio::time::timeout(
            Duration::from_secs(timeout_secs),
            self.post_chat(&url, &body, &lease),
        )
        .await
        .map_err(|_| {
            InferenceError::InferenceTimeout(format!(
                "Inference for model '{}' timed out after {}s",
                self.config.id, timeout_secs
            ))
        })??;

        Ok(self.map_embedding_response(upstream)?)
    }

    fn map_embedding_response(
        &self,
        upstream: serde_json::Value,
    ) -> Result<EmbeddingResponse, InferenceError> {
        let data = upstream
            .get("data")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                InferenceError::BackendError(
                    "llama-server embedding response missing 'data'".to_string(),
                )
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

        let usage = upstream
            .get("usage")
            .cloned()
            .unwrap_or_else(|| serde_json::json!({}));
        let usage = Usage {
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
        };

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
                InferenceError::BackendError("llama-server response missing 'choices'".to_string())
            })?;

        let mapped_choices: Vec<ChatChoice> = choices
            .iter()
            .enumerate()
            .map(|(index, choice)| {
                let message = choice.get("message").cloned().unwrap_or_else(|| serde_json::json!({}));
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

        let usage = upstream.get("usage").cloned().unwrap_or_else(|| serde_json::json!({}));
        let usage = Usage {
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
        };

        Ok(ChatResponse {
            id,
            object: "chat.completion".to_string(),
            created,
            model: self.config.id.clone(),
            choices: mapped_choices,
            usage,
        })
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
        "No messages or string input found. Provide 'messages' array or a string 'input'.".to_string(),
    ))
}

fn now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs()
}

#[async_trait]
impl ModelBackend for GgufBackend {
    async fn infer(
        &self,
        request: InferenceRequest,
    ) -> Result<InferenceResponse, InferenceError> {
        let capability = self.determine_capability(&request.input)?;

        match capability {
            Capability::Chat => {
                let response = self.infer_chat(request.input, &request.parameters).await?;
                Ok(InferenceResponse::Chat(response))
            }
            Capability::Embedding => {
                let response = self.infer_embedding(request.input, &request.parameters).await?;
                Ok(InferenceResponse::Embedding(response))
            }
            _ => Err(InferenceError::CapabilityNotSupported(capability.to_string())),
        }
    }

    fn get_model_info(&self) -> crate::backends::ModelInfo {
        crate::backends::ModelInfo {
            id: self.config.id.clone(),
            name: self.config.name.clone(),
            backend: BackendType::Gguf,
            capabilities: self.config.capabilities.clone(),
            metadata: self.config.metadata.clone(),
        }
    }

    fn capabilities(&self) -> Vec<Capability> {
        self.config.capabilities.clone()
    }

    async fn warmup(&self) -> Result<(), InferenceError> {
        info!("Warming up GGUF backend for model: {}", self.config.id);
        self.supervisor.warmup().await
    }

    async fn shutdown(&self) -> Result<(), InferenceError> {
        self.supervisor.shutdown().await;
        Ok(())
    }
}

impl GgufBackend {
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
            Ok(self.config.capabilities.first().cloned().unwrap_or(Capability::Chat))
        }
    }
}
