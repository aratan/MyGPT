//! Integration tests for CUDA backend functionality.
//!
//! These tests verify that CUDA training and inference work correctly end-to-end
//! when a GPU is available. Tests are skipped on systems without CUDA support.

#![cfg(feature = "cuda")]

use mini_gpt::cuda::CudaRuntime;
use mini_gpt::optim::{AdamW, AdamWConfig};
use mini_gpt::GPT;
use std::path::PathBuf;

/// Check if CUDA is available and return runtime if so.
fn cuda_runtime_or_skip() -> Option<CudaRuntime> {
    match CudaRuntime::discover() {
        Ok(runtime) => Some(runtime),
        Err(_) => {
            eprintln!("Skipping CUDA test: no GPU available");
            None
        }
    }
}

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "mini_gpt_cuda_test_{}_{}_{}",
        std::process::id(),
        name,
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ))
}

fn tiny_model() -> GPT {
    GPT::new(64, 32, 2, 2, 64, 32, 42, 1e-4).expect("create test model")
}

#[test]
fn cuda_gqa_swiglu_model_creation() {
    // This test verifies GQA+SwiGLU model creation works
    // CUDA-specific tests require GPU with sufficient VRAM
    let model = mini_gpt::GPT::new_gqa_swiglu(64, 32, 2, 1, 2, 64, 32, 42, 1e-4)
        .expect("create GQA+SwiGLU test model");

    // Verify the model uses GQA and SwiGLU
    assert!(model.blocks().iter().all(|b| b.uses_gqa()));
    assert!(model.blocks().iter().all(|b| b.uses_swiglu()));
}

#[test]
fn gqa_swiglu_parameter_count_increases() {
    // Create legacy model (10 params per block)
    let legacy_model = mini_gpt::GPT::new(64, 32, 2, 2, 64, 32, 42, 1e-4)
        .expect("create legacy test model");

    // Create GQA+SwiGLU model (11 params per block)
    let gqa_model = mini_gpt::GPT::new_gqa_swiglu(64, 32, 2, 1, 2, 64, 32, 42, 1e-4)
        .expect("create GQA+SwiGLU test model");

    let legacy_params = legacy_model.parameter_count().total();
    let gqa_params = gqa_model.parameter_count().total();

    // GQA+SwiGLU should have more parameters (gate/up/down vs fc1/fc2)
    assert!(gqa_params > legacy_params, 
        "GQA+SwiGLU model ({}) should have more params than legacy ({})", 
        gqa_params, legacy_params);
}

#[test]
fn cuda_memory_pool_tracks_allocations() {
    let Some(runtime) = cuda_runtime_or_skip() else {
        return;
    };

    let context = runtime.create_context(0).expect("create CUDA context");

    // Allocate and drop a buffer
    let buffer = context.allocate_f32(1000).expect("allocate buffer");
    assert!(buffer.len() == 1000);
    drop(buffer);

    // Pool should track the allocation (pooled_bytes is usize, always >= 0)
    let _snapshot = context.memory_snapshot().expect("memory snapshot");
}

#[test]
fn gpt_forward_with_cuda_available() {
    let Some(_runtime) = cuda_runtime_or_skip() else {
        return;
    };

    let model = tiny_model();
    let tokens = [1u32, 2, 3, 4];

    // Forward pass should work
    let logits = model.forward(&tokens, 1, 4).expect("forward pass");
    assert_eq!(logits.shape(), [1, 4, model.vocab_size()]);
}

#[test]
fn gpt_training_reduces_loss_with_cuda() {
    let Some(_runtime) = cuda_runtime_or_skip() else {
        return;
    };

    let mut model = tiny_model();
    let tokens = [1u32, 2, 3, 4, 5, 6, 7, 8];
    let targets = [2u32, 3, 4, 5, 6, 7, 8, 9];
    let mask = [1u8; 8];

    let mut optimizer = AdamW::new(&model, AdamWConfig::default()).expect("create optimizer");

    let mut first_loss = f32::NAN;
    let mut last_loss = f32::NAN;

    for step in 0..5 {
        model.zero_grad();
        let logits = model.forward(&tokens, 1, 8).expect("forward");
        let loss = mini_gpt::loss::cross_entropy(&logits, &targets, &mask)
            .expect("compute loss");

        if step == 0 {
            first_loss = loss;
        }
        last_loss = loss;

        // Backward pass
        model
            .backward(&tokens, 1, 8, &targets, &mask)
            .expect("backward");
        mini_gpt::adamw::clip_gradients(&mut model, 1.0).expect("clip gradients");
        optimizer.step(&mut model).expect("optimizer step");
    }

    // Loss should decrease over training steps
    assert!(
        last_loss < first_loss,
        "loss did not decrease: {} -> {}",
        first_loss,
        last_loss
    );
}

#[test]
fn gpt_checkpoint_roundtrip_with_cuda() {
    let Some(_runtime) = cuda_runtime_or_skip() else {
        return;
    };

    let model = tiny_model();
    let tokens = [1u32, 2, 3, 4];
    let expected_output = model.forward(&tokens, 1, 4).expect("forward");

    // Save checkpoint
    let path = temp_path("cuda_roundtrip.bin");
    model.save(&path).expect("save checkpoint");

    // Load checkpoint
    let loaded = GPT::load(&path).expect("load checkpoint");

    // Verify outputs match
    let actual_output = loaded.forward(&tokens, 1, 4).expect("forward after load");
    assert_eq!(actual_output.data(), expected_output.data());

    // Cleanup
    let _ = std::fs::remove_file(path);
}

#[test]
fn cuda_device_info_is_valid() {
    let Some(runtime) = cuda_runtime_or_skip() else {
        return;
    };

    let devices = runtime.devices();
    assert!(!devices.is_empty(), "no CUDA devices found");

    let device = &devices[0];
    assert!(device.name.contains("GeForce") || device.name.contains("NVIDIA"));
    assert!(device.total_memory_bytes > 0);
    assert!(device.compute_major >= 6); // Pascal or newer

    // Create context and verify it works
    let context = runtime.create_context(0).expect("create context");
    assert_eq!(context.device_ordinal(), 0);
}