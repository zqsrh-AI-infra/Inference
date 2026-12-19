use inference_gateway::config::{
    AppConfig, LoadPolicy, ServerConfig, ModelConfig, LogFormat,
};
use inference_gateway::backends::BackendType;
use inference_gateway::inference::Capability;
use std::path::PathBuf;

#[cfg(test)]
mod app_config_tests {
    use super::*;

    #[test]
    fn test_app_config_default() {
        let config = AppConfig::default();

        assert_eq!(config.server.host, "0.0.0.0");
        assert_eq!(config.server.port, 8080);
        assert!(config.models.is_empty());
        assert_eq!(config.logging.level, "info");
    }

    #[test]
    fn test_app_config_serialization() {
        let config = AppConfig {
            server: ServerConfig {
                host: "127.0.0.1".to_string(),
                port: 3000,
                workers: 4,
                tls: None,
            },
            models: vec![],
            logging: inference_gateway::config::LoggingConfig {
                level: "debug".to_string(),
                format: LogFormat::Json,
            },
            default_model: None,
        };

        let json = serde_json::to_string(&config).unwrap();
        assert!(json.contains("127.0.0.1"));
        assert!(json.contains("3000"));
        assert!(json.contains("debug"));
        assert!(json.contains("json"));
    }

    #[test]
    fn test_app_config_deserialization() {
        let json = r#"{
            "server": {
                "host": "0.0.0.0",
                "port": 8080,
                "workers": 4
            },
            "models": [],
            "logging": {
                "level": "info",
                "format": "pretty"
            }
        }"#;

        let config: AppConfig = serde_json::from_str(json).unwrap();
        assert_eq!(config.server.host, "0.0.0.0");
        assert_eq!(config.server.port, 8080);
        assert_eq!(config.server.workers, 4);
        assert_eq!(config.logging.level, "info");
    }
}

#[cfg(test)]
mod server_config_tests {
    use super::*;

    #[test]
    fn test_server_config_default_workers() {
        let config = ServerConfig {
            host: "0.0.0.0".to_string(),
            port: 8080,
            workers: num_cpus::get(),
            tls: None,
        };

        assert!(config.workers > 0);
    }

    #[test]
    fn test_server_config_with_tls() {
        let config = ServerConfig {
            host: "0.0.0.0".to_string(),
            port: 8443,
            workers: 4,
            tls: Some(inference_gateway::config::TlsConfig {
                cert_path: PathBuf::from("/certs/cert.pem"),
                key_path: PathBuf::from("/certs/key.pem"),
            }),
        };

        assert!(config.tls.is_some());
        let tls = config.tls.unwrap();
        assert_eq!(tls.cert_path, PathBuf::from("/certs/cert.pem"));
    }
}

#[cfg(test)]
mod model_config_tests {
    use super::*;

    fn create_test_model_config() -> ModelConfig {
        ModelConfig {
            id: "test-model".to_string(),
            name: "Test Model".to_string(),
            backend: BackendType::Onnx,
            path: PathBuf::from("/models/test.onnx"),
            capabilities: vec![Capability::Chat, Capability::Embedding],
            metadata: Default::default(),
            device: inference_gateway::config::DeviceConfig {
                device_type: inference_gateway::config::DeviceType::Auto,
                device_ids: vec![],
            },
            batch_size: Some(32),
            max_sequence_length: Some(2048),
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

    #[test]
    fn test_model_config_serialization() {
        let config = create_test_model_config();
        let json = serde_json::to_string(&config).unwrap();

        assert!(json.contains("test-model"));
        assert!(json.contains("onnx"));
        assert!(json.contains("chat"));
        assert!(json.contains("embedding"));
    }

    #[test]
    fn test_model_config_deserialization() {
        let json = r#"{
            "id": "qwen-chat",
            "name": "Qwen Chat",
            "backend": "Onnx",
            "path": "/models/qwen.onnx",
            "capabilities": ["chat", "embedding"],
            "device": {"device_type": "auto", "device_ids": [0, 1]}
        }"#;

        let config: ModelConfig = serde_json::from_str(json).unwrap();
        assert_eq!(config.id, "qwen-chat");
        assert_eq!(config.backend, BackendType::Onnx);
        assert!(config.capabilities.contains(&Capability::Chat));
        assert!(config.capabilities.contains(&Capability::Embedding));
    }

    #[test]
    fn test_model_config_load_policy_defaults_to_lazy() {
        let json = r#"{
            "id": "qwen-chat",
            "name": "Qwen Chat",
            "backend": "Onnx",
            "path": "/models/qwen.onnx"
        }"#;

        let config: ModelConfig = serde_json::from_str(json).unwrap();
        assert_eq!(config.load_policy, LoadPolicy::Lazy);
    }

    #[test]
    fn test_model_config_optional_fields_default_to_none() {
        let json = r#"{
            "id": "qwen-chat",
            "name": "Qwen Chat",
            "backend": "Onnx",
            "path": "/models/qwen.onnx"
        }"#;

        let config: ModelConfig = serde_json::from_str(json).unwrap();
        assert_eq!(config.idle_ttl_secs, None);
        assert_eq!(config.llama_server_bin, None);
        assert_eq!(config.startup_timeout_secs, None);
        assert_eq!(config.gpu_layers, None);
        assert_eq!(config.mlx_server_bin, None);
        assert!(config.mlx_server_args.is_empty());
    }

    #[test]
    fn test_model_config_optional_fields_deserialize() {
        let json = r#"{
            "id": "qwen-chat",
            "name": "Qwen Chat",
            "backend": "Onnx",
            "path": "/models/qwen.onnx",
            "idle_ttl_secs": 120,
            "llama_server_bin": "/usr/local/bin/llama-server",
            "startup_timeout_secs": 30,
            "gpu_layers": 32
        }"#;

        let config: ModelConfig = serde_json::from_str(json).unwrap();
        assert_eq!(config.idle_ttl_secs, Some(120));
        assert_eq!(
            config.llama_server_bin,
            Some(PathBuf::from("/usr/local/bin/llama-server"))
        );
        assert_eq!(config.startup_timeout_secs, Some(30));
        assert_eq!(config.gpu_layers, Some(32));
    }

    #[test]
    fn test_model_config_yaml_with_optional_fields() {
        let yaml = r#"
id: "gguf-model"
name: "GGUF Model"
backend: "Gguf"
path: "/models/model.gguf"
capabilities:
  - chat
idle_ttl_secs: 300
llama_server_bin: "llama-server"
startup_timeout_secs: 45
gpu_layers: 42
"#;

        let config: ModelConfig = serde_yaml::from_str(yaml).unwrap();
        assert_eq!(config.load_policy, LoadPolicy::Lazy);
        assert_eq!(config.idle_ttl_secs, Some(300));
        assert_eq!(config.llama_server_bin, Some(PathBuf::from("llama-server")));
        assert_eq!(config.startup_timeout_secs, Some(45));
        assert_eq!(config.gpu_layers, Some(42));
    }

    #[test]
    fn test_mlx_backend_type_aliases() {
        for raw in ["\"Mlx\"", "\"mlx\"", "\"MLX\""] {
            let backend: BackendType = serde_json::from_str(raw).unwrap();
            assert_eq!(backend, BackendType::Mlx);
        }
    }

    #[test]
    fn test_model_config_yaml_with_mlx_fields() {
        let yaml = r#"
id: "mlx-model"
name: "MLX Model"
backend: "mlx"
path: "/models/mlx-model"
capabilities:
  - chat
mlx_server_bin: "/usr/local/bin/mlx_lm.server"
mlx_server_args:
  - "--max-tokens"
  - "1024"
"#;

        let config: ModelConfig = serde_yaml::from_str(yaml).unwrap();
        assert_eq!(config.backend, BackendType::Mlx);
        assert_eq!(config.load_policy, LoadPolicy::Lazy);
        assert_eq!(
            config.mlx_server_bin,
            Some(PathBuf::from("/usr/local/bin/mlx_lm.server"))
        );
        assert_eq!(
            config.mlx_server_args,
            vec!["--max-tokens".to_string(), "1024".to_string()]
        );
    }

    #[test]
    fn test_model_config_batch_size() {
        let mut config = create_test_model_config();
        config.batch_size = Some(64);
        assert_eq!(config.batch_size, Some(64));
    }

    #[test]
    fn test_model_config_max_sequence_length() {
        let mut config = create_test_model_config();
        config.max_sequence_length = Some(4096);
        assert_eq!(config.max_sequence_length, Some(4096));
    }
}

#[cfg(test)]
mod log_format_tests {
    use super::*;

    #[test]
    fn test_log_format_json() {
        let format = LogFormat::Json;
        let json = serde_json::to_string(&format).unwrap();
        assert_eq!(json, "\"json\"");
    }

    #[test]
    fn test_log_format_pretty() {
        let format = LogFormat::Pretty;
        let json = serde_json::to_string(&format).unwrap();
        assert_eq!(json, "\"pretty\"");
    }

    #[test]
    fn test_log_format_deserialization() {
        let json = r#""json""#;
        let format: LogFormat = serde_json::from_str(json).unwrap();
        assert_eq!(format, LogFormat::Json);

        let json = r#""pretty""#;
        let format: LogFormat = serde_json::from_str(json).unwrap();
        assert_eq!(format, LogFormat::Pretty);
    }
}

#[cfg(test)]
mod logging_config_tests {
    use inference_gateway::config::LoggingConfig;

    #[test]
    fn test_logging_config_default() {
        let config = LoggingConfig::default();
        assert_eq!(config.level, "info");
    }
}

#[cfg(test)]
mod default_model_resolution_tests {
    use super::*;

    fn config_with_models(default_model: Option<&str>) -> AppConfig {
        let mut config = AppConfig::default();
        config.models = vec![ModelConfig {
            id: "first-model".to_string(),
            name: "First Model".to_string(),
            backend: BackendType::Onnx,
            path: PathBuf::from("/models/first.onnx"),
            capabilities: vec![],
            metadata: Default::default(),
            device: inference_gateway::config::DeviceConfig::default(),
            batch_size: None,
            max_sequence_length: None,
            inference_timeout_secs: 300,
            use_gpu: false,
            max_concurrent_requests: None,
            load_policy: LoadPolicy::Lazy,
            idle_ttl_secs: None,
            llama_server_bin: None,
            startup_timeout_secs: None,
            gpu_layers: None,
            mlx_server_bin: None,
            mlx_server_args: vec![],
        }];
        config.default_model = default_model.map(str::to_string);
        config
    }

    #[test]
    fn test_no_implicit_fallback_to_first_model() {
        let config = config_with_models(None);
        assert_eq!(config.resolve_default_model_id(None, None), None);
    }

    #[test]
    fn test_cli_model_wins() {
        let config = config_with_models(Some("config-default"));
        assert_eq!(
            config.resolve_default_model_id(Some("cli-model"), Some("env-model")),
            Some("cli-model".to_string())
        );
    }

    #[test]
    fn test_env_model_wins_over_config_default() {
        let config = config_with_models(Some("config-default"));
        assert_eq!(
            config.resolve_default_model_id(None, Some("env-model")),
            Some("env-model".to_string())
        );
    }

    #[test]
    fn test_config_default_used() {
        let config = config_with_models(Some("config-default"));
        assert_eq!(
            config.resolve_default_model_id(None, None),
            Some("config-default".to_string())
        );
    }
}