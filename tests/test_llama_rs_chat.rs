use std::time::Instant;
use llama_rs::{Engine, EngineConfig};

const MODEL_PATH: &str = "/Users/z/.lmstudio/models/lmstudio-community/gemma-4-E4B-it-GGUF/gemma-4-E4B-it-Q4_K_M.gguf";

#[test]
fn test_llama_rs_chat_completion_time() {
    println!("\n========================================");
    println!("=== GGUF Model Direct Inference Test ===");
    println!("========================================");
    println!("Model path: {}", MODEL_PATH);

    let load_start = Instant::now();
    let engine_config = EngineConfig {
        model_path: MODEL_PATH.to_string(),
        tokenizer_path: None,
        temperature: 0.0,
        top_k: 40,
        top_p: 0.9,
        repeat_penalty: 1.1,
        max_tokens: 128,
        seed: Some(42),
        use_gpu: false,
        max_context_len: Some(2048),
        kv_cache_type: Default::default(),
    };

    let engine = Engine::load(engine_config).expect("Failed to load model");
    let load_time = load_start.elapsed();
    println!("\n[模型加载时间] {:.2}s", load_time.as_secs_f64());

    let template = engine.chat_template();
    println!("\n[Chat Template] {:?}", template);

    let user_input = "Hello, how are you?";
    let prompt = template.format_first_turn("You are a helpful assistant.", user_input);

    println!("\n[输入 Prompt]:\n{}", prompt);
    println!("[Max Tokens]: 128");

    let inference_start = Instant::now();
    let result = engine.generate(&prompt, 128);
    let inference_time = inference_start.elapsed();

    match result {
        Ok(response) => {
            println!("\n========================================");
            println!("[模型回复]: {}", response);
            println!("========================================");
            println!("\n[推理耗时] {:.2}s", inference_time.as_secs_f64());

            let chars_per_second = response.len() as f64 / inference_time.as_secs_f64();
            println!("[生成速度] {:.2} chars/s", chars_per_second);
        }
        Err(e) => {
            println!("\n[错误]: {:?}", e);
            panic!("Generation failed: {:?}", e);
        }
    }

    println!("\n========================================");
    println!("[总计] 加载: {:.2}s | 推理: {:.2}s", load_time.as_secs_f64(), inference_time.as_secs_f64());
    println!("========================================\n");
}