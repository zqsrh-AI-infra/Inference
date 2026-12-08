use std::sync::Arc;

use async_trait::async_trait;
use tracing::info;

use crate::backends::{BackendType, ModelBackend};
use crate::config::ModelConfig;
use crate::inference::{
    Capability, ChatChoice, ChatMessage, ChatResponse, InferenceError, InferenceRequest,
    InferenceResponse, Usage,
};

use super::launcher::{ProcessWorkerLauncher, WorkerHandle, WorkerLauncher};

pub struct GgufBackend {
    config: ModelConfig,
    launcher: Arc<dyn WorkerLauncher>,
    worker: tokio::sync::Mutex<Option<Box<dyn WorkerHandle>>>,
    client: reqwest::Client,
}

impl GgufBackend {
    pub fn new(config: &ModelConfig) -> Result<Self, InferenceError> {
        Self::new_with_launcher(config, Arc::new(ProcessWorkerLauncher::new()))
    }

    pub fn new_with_launcher(
        config: &ModelConfig,
        launcher: Arc<dyn WorkerLauncher>,
    ) -> Result<Self, InferenceError> {
        Ok(Self {
            config: config.clone(),
            launcher,
            worker: tokio::sync::Mutex::new(None),
            client: reqwest::Client::new(),
        })
    }

    async fn ensure_worker(&self) -> Result<String, InferenceError> {
        let mut guard = self.worker.lock().await;
        if let Some(handle) = guard.as_ref() {
            return Ok(handle.base_url().to_string());
        }

        if !self.config.path.exists() {
            return Err(InferenceError::BackendError(format!(
                "Model file not found: {:?}",
                self.config.path
            )));
        }

        info!("Launching llama-server for model: {}", self.config.id);
        let handle = self.launcher.launch(&self.config).await?;
        let base_url = handle.base_url().to_string();
        *guard = Some(handle);
        Ok(base_url)
    }

    async fn infer_chat(&self, input: serde_json::Value) -> Result<ChatResponse, InferenceError> {
        let base_url = self.ensure_worker().await?;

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

        let url = format!("{}/v1/chat/completions", base_url.trim_end_matches('/'));
        let response = self
            .client
            .post(&url)
            .json(&serde_json::Value::Object(body))
            .send()
            .await
            .map_err(|e| {
                InferenceError::BackendError(format!(
                    "Failed to reach llama-server at {}: {}",
                    url, e
                ))
            })?;

        let status = response.status();
        if !status.is_success() {
            let text = response.text().await.unwrap_or_default();
            return Err(InferenceError::BackendError(format!(
                "llama-server returned {}: {}",
                status, text
            )));
        }

        let upstream: serde_json::Value = response.json().await.map_err(|e| {
            InferenceError::BackendError(format!("Failed to decode llama-server response: {}", e))
        })?;

        Ok(self.map_chat_response(upstream)?)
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
                let response = self.infer_chat(request.input).await?;
                Ok(InferenceResponse::Chat(response))
            }
            Capability::Embedding => Err(InferenceError::CapabilityNotSupported(
                "GGUF embeddings are not yet supported".to_string(),
            )),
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
        self.ensure_worker().await?;
        Ok(())
    }

    async fn shutdown(&self) -> Result<(), InferenceError> {
        let mut guard = self.worker.lock().await;
        if let Some(mut handle) = guard.take() {
            handle.terminate();
        }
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
