//! Benchmark reproducible CPU del baseline TTC frente a Prelude/Core/Coda.
//!
//! Ejecutar con: cargo run --release --example looped_transformer_bench

use mini_gpt::adamw::{AdamW, AdamWConfig};
use mini_gpt::muon::{MuonAdamW, MuonAdamWConfig};
use mini_gpt::{GPT, LoopedTopology, TestTimeConfig};
use std::hint::black_box;
use std::time::Instant;

fn measure_training<F>(
    model: &mut GPT,
    token_ids: &[u32],
    targets: &[u32],
    mask: &[u8],
    label: &str,
    mut step: F,
) where
    F: FnMut(&mut GPT) -> mini_gpt::Result<f32>,
{
    let initial_logits = model
        .forward(token_ids, BATCH_SIZE, SEQ_LEN)
        .expect("initial training benchmark forward");
    let initial_loss = mini_gpt::loss::cross_entropy(&initial_logits, targets, mask)
        .expect("initial training benchmark loss");

    for _ in 0..2 {
        black_box(step(model).expect("training benchmark warmup"));
    }

    const TRAIN_ROUNDS: usize = 3;
    const TRAIN_STEPS_PER_ROUND: usize = 5;
    let mut samples = Vec::with_capacity(TRAIN_ROUNDS);
    for _ in 0..TRAIN_ROUNDS {
        let started = Instant::now();
        for _ in 0..TRAIN_STEPS_PER_ROUND {
            black_box(step(model).expect("training benchmark step"));
        }
        samples.push(started.elapsed().as_secs_f64());
    }
    samples.sort_by(f64::total_cmp);
    let median_seconds = samples[samples.len() / 2];
    let final_logits = model
        .forward(token_ids, BATCH_SIZE, SEQ_LEN)
        .expect("final training benchmark forward");
    let final_loss = mini_gpt::loss::cross_entropy(&final_logits, targets, mask)
        .expect("final training benchmark loss");
    let steps = TRAIN_STEPS_PER_ROUND as f64;
    let tokens = (BATCH_SIZE * SEQ_LEN * TRAIN_STEPS_PER_ROUND) as f64;

    println!(
        "{label} training: cycles=5, steps/round={TRAIN_STEPS_PER_ROUND}, median_step={:.3}ms, tokens/s={:.1}, synthetic_batch_loss={initial_loss:.5}->{final_loss:.5}",
        median_seconds * 1000.0 / steps,
        tokens / median_seconds,
    );
}

const WARMUP_ITERATIONS: usize = 10;
const MEASURED_ROUNDS: usize = 5;
const MEASURED_ITERATIONS_PER_ROUND: usize = 100;
const BATCH_SIZE: usize = 1;
const SEQ_LEN: usize = 32;

fn measure(model: &GPT, token_ids: &[u32], label: &str, config: TestTimeConfig) {
    for _ in 0..WARMUP_ITERATIONS {
        black_box(
            model
                .forward_with_test_time(token_ids, BATCH_SIZE, SEQ_LEN, config)
                .expect("warmup forward"),
        );
    }

    let mut samples = Vec::with_capacity(MEASURED_ROUNDS);
    for _ in 0..MEASURED_ROUNDS {
        let started = Instant::now();
        for _ in 0..MEASURED_ITERATIONS_PER_ROUND {
            black_box(
                model
                    .forward_with_test_time(token_ids, BATCH_SIZE, SEQ_LEN, config)
                    .expect("measured forward"),
            );
        }
        samples.push(started.elapsed().as_secs_f64());
    }
    samples.sort_by(f64::total_cmp);
    let median_seconds = samples[samples.len() / 2];
    let minimum_seconds = samples[0];
    let maximum_seconds = samples[samples.len() - 1];
    let token_count = (BATCH_SIZE * SEQ_LEN * MEASURED_ITERATIONS_PER_ROUND) as f64;
    let applications = model
        .looped_topology()
        .logical_layer_applications(config.extra_cycles + 1)
        .expect("logical layer applications");

    println!(
        "{label}: topology={:?}, recurrent_cycles={}, block_applications/forward={}, rounds={}, iterations/round={}, median={:.3}ms, min={:.3}ms, max={:.3}ms, tokens/s(median)={:.1}",
        model.looped_topology(),
        config.extra_cycles + 1,
        applications,
        MEASURED_ROUNDS,
        MEASURED_ITERATIONS_PER_ROUND,
        median_seconds * 1000.0 / MEASURED_ITERATIONS_PER_ROUND as f64,
        minimum_seconds * 1000.0 / MEASURED_ITERATIONS_PER_ROUND as f64,
        maximum_seconds * 1000.0 / MEASURED_ITERATIONS_PER_ROUND as f64,
        token_count / median_seconds,
    );
}

fn tokens() -> Vec<u32> {
    (0..SEQ_LEN).map(|index| (index % 256) as u32).collect()
}

fn main() {
    let mut model = GPT::new(256, 64, 4, 4, 128, 64, 42, 1.0e-5)
        .expect("create benchmark model");
    let token_ids = tokens();
    let legacy = LoopedTopology::legacy(4).expect("legacy topology");
    let prelude_core_coda = LoopedTopology::new(1, 2, 1, 4)
        .expect("Prelude/Core/Coda topology");

    // Igualamos las aplicaciones lógicas de bloques: 4*3 = 1 + 2*5 + 1 = 12.
    model
        .set_looped_topology(legacy)
        .expect("set legacy topology");
    measure(
        &model,
        &token_ids,
        "legacy TTC",
        TestTimeConfig {
            extra_cycles: 2,
            halt_tolerance: 0.0,
        },
    );

    model
        .set_looped_topology(prelude_core_coda)
        .expect("set Prelude/Core/Coda topology");
    measure(
        &model,
        &token_ids,
        "Prelude/Core/Coda · legacy MHA+GELU",
        TestTimeConfig {
            extra_cycles: 4,
            halt_tolerance: 0.0,
        },
    );

    let mut advanced = GPT::new_gqa_swiglu(256, 64, 4, 2, 4, 128, 64, 42, 1.0e-5)
        .expect("create GQA+SwiGLU benchmark model");
    advanced
        .set_looped_topology(prelude_core_coda)
        .expect("set GQA+SwiGLU Prelude/Core/Coda topology");
    let attention = advanced.blocks()[0]
        .gqa_attention()
        .expect("GQA attention should be present");
    let kv_cache_bytes = advanced.blocks().len()
        * attention.num_kv_heads()
        * attention.head_dim()
        * advanced.max_seq_len()
        * 2
        * std::mem::size_of::<f32>();
    let adamw_state_bytes = AdamW::new(&advanced, AdamWConfig::default())
        .expect("create AdamW state")
        .to_bytes()
        .expect("serialize AdamW state")
        .len();
    let muon_state_bytes = MuonAdamW::new(&advanced, MuonAdamWConfig::default())
        .expect("create MuonAdamW state")
        .to_bytes()
        .expect("serialize MuonAdamW state")
        .len();
    println!(
        "GQA+SwiGLU footprint: active_trainable_parameters={}, model_checkpoint_bytes={}, kv_cache_capacity_bytes={}, AdamW_state_bytes={}, MuonAdamW_state_bytes={}",
        advanced.parameter_count().total(),
        advanced.to_bytes().expect("serialize GQA+SwiGLU model").len(),
        kv_cache_bytes,
        adamw_state_bytes,
        muon_state_bytes,
    );
    measure(
        &advanced,
        &token_ids,
        "Prelude/Core/Coda · GQA+SwiGLU",
        TestTimeConfig {
            extra_cycles: 4,
            halt_tolerance: 0.0,
        },
    );

    let targets: Vec<u32> = token_ids.iter().map(|token| (token + 1) % 256).collect();
    let mask = vec![1u8; SEQ_LEN];

    let mut adam_model = advanced.clone();
    let mut adam_optimizer = AdamW::new(&adam_model, AdamWConfig::default())
        .expect("create AdamW training benchmark");
    measure_training(
        &mut adam_model,
        &token_ids,
        &targets,
        &mask,
        "AdamW",
        |model| {
            model.zero_grad();
            let loss = model.backward_with_cycles(&token_ids, BATCH_SIZE, SEQ_LEN, &targets, &mask, 5)?;
            adam_optimizer.step(model)?;
            Ok(loss)
        },
    );

    let mut muon_model = advanced.clone();
    let mut muon_optimizer = MuonAdamW::new(&muon_model, MuonAdamWConfig::default())
        .expect("create MuonAdamW training benchmark");
    measure_training(
        &mut muon_model,
        &token_ids,
        &targets,
        &mask,
        "MuonAdamW",
        |model| {
            model.zero_grad();
            let loss = model.backward_with_cycles(&token_ids, BATCH_SIZE, SEQ_LEN, &targets, &mask, 5)?;
            muon_optimizer.step(model)?;
            Ok(loss)
        },
    );
}
