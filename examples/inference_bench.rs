//! Benchmark de generación CPU (KV cache y recomputación) frente a CUDA.
//!
//! `cargo run --release --example inference_bench --all-features`

use mini_gpt::{GenerationConfig, Result, SamplingStrategy, StopCondition, GPT};
use std::time::Instant;

const PROMPT_TOKENS: usize = 96;
const NEW_TOKENS: usize = 96;
const REPETITIONS: usize = 2;

fn reference_recompute(model: &GPT, prompt: &[u32], config: &GenerationConfig) -> Result<usize> {
    let mut context = prompt.to_vec();
    let mut generated = 0usize;
    for _ in 0..config.max_new_tokens {
        if context.len() > model.max_seq_len() {
            let excess = context.len() - model.max_seq_len();
            context.drain(..excess);
        }
        let logits = model.forward(&context, 1, context.len())?;
        let vocabulary = model.vocab_size();
        let start = (context.len() - 1) * vocabulary;
        let next = logits.data()[start..start + vocabulary]
            .iter()
            .enumerate()
            .max_by(|left, right| left.1.partial_cmp(right.1).unwrap())
            .map(|(index, _)| index as u32)
            .unwrap();
        context.push(next);
        generated += 1;
        if next == mini_gpt::tokenizer::END_ID {
            break;
        }
    }
    Ok(generated)
}

fn main() -> Result<()> {
    let model = GPT::new(1024, 256, 8, 6, 512, 256, 42, 1.0e-5)?;
    let prompt: Vec<u32> = (1..=PROMPT_TOKENS as u32).collect();
    let config = GenerationConfig {
        max_new_tokens: NEW_TOKENS,
        strategy: SamplingStrategy::Greedy,
        stop_condition: StopCondition::EndOfConversation,
        ..GenerationConfig::default()
    };

    let _ = model.generate(&prompt, &config)?;
    let start = Instant::now();
    let mut cached_tokens = 0usize;
    for _ in 0..REPETITIONS {
        cached_tokens += model.generate(&prompt, &config)?.len();
    }
    let cached = start.elapsed();

    let _ = reference_recompute(&model, &prompt, &config)?;
    let start = Instant::now();
    let mut recomputed_tokens = 0usize;
    for _ in 0..REPETITIONS {
        recomputed_tokens += reference_recompute(&model, &prompt, &config)?;
    }
    let recomputed = start.elapsed();

    println!(
        "CPU KV cache:     {:8.1} tok/s ({:?}, {} tokens)",
        cached_tokens as f64 / cached.as_secs_f64(),
        cached,
        cached_tokens
    );
    println!(
        "CPU recomputando: {:8.1} tok/s ({:?}, {} tokens)",
        recomputed_tokens as f64 / recomputed.as_secs_f64(),
        recomputed,
        recomputed_tokens
    );

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        use mini_gpt::cuda::tensor::CudaBackend;
        use mini_gpt::cuda::{CudaGPT, CudaRuntime};
        let runtime = CudaRuntime::discover()?;
        println!(
            "GPU: {} ({}), driver {}",
            runtime.device(0)?.name,
            runtime.device(0)?.architecture(),
            runtime.device(0)?.driver_version_string()
        );
        let backend = CudaBackend::new(&runtime, 0)?;
        let models = [
            ("FP32", CudaGPT::from_cpu(&backend, &model)?),
            (
                "BF16",
                CudaGPT::from_cpu_with_precision(&backend, &model, true)?,
            ),
        ];
        for (label, gpu_model) in models {
            let mut cache = gpu_model.new_kv_cache(&backend, 1)?;
            let context = prompt.clone();
            let _ = gpu_model.forward_cached(&backend, &context, 1, context.len(), &mut cache)?;
            // Evita medir trabajo CUDA que siga encolado fuera del intervalo.
            backend.synchronize()?;
            let decode_start = Instant::now();
            for _ in 0..32 {
                let _ = gpu_model.forward_cached(&backend, &[1], 1, 1, &mut cache)?;
            }
            backend.synchronize()?;
            let decode = decode_start.elapsed();
            println!(
                "CUDA {label} decode: {:8.1} tok/s ({:?} para 32 tokens, sin sampling)",
                32.0 / decode.as_secs_f64(),
                decode
            );
            let _ = gpu_model.generate(&backend, &prompt, &config)?;
            let start = Instant::now();
            let mut gpu_tokens = 0usize;
            for _ in 0..REPETITIONS {
                gpu_tokens += gpu_model.generate(&backend, &prompt, &config)?.len();
            }
            let gpu = start.elapsed();
            println!(
                "CUDA {label} KV cache: {:8.1} tok/s ({:?}, {} tokens)",
                gpu_tokens as f64 / gpu.as_secs_f64(),
                gpu,
                gpu_tokens
            );
        }
    }

    Ok(())
}
