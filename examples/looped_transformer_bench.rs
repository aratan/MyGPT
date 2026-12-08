//! Benchmark reproducible CPU del baseline TTC frente a Prelude/Core/Coda.
//!
//! Ejecutar con: cargo run --release --example looped_transformer_bench

use mini_gpt::{GPT, LoopedTopology, TestTimeConfig};
use std::hint::black_box;
use std::time::Instant;

const WARMUP_ITERATIONS: usize = 10;
const MEASURED_ITERATIONS: usize = 100;
const BATCH_SIZE: usize = 1;
const SEQ_LEN: usize = 32;

fn measure(model: &GPT, token_ids: &[u32], label: &str, config: TestTimeConfig) {
    for _ in 0..WARMUP_ITERATIONS {
        black_box(
            model
                .forward_with_test_time(
                    token_ids,
                    BATCH_SIZE,
                    SEQ_LEN,
                    config,
                )
                .expect("warmup forward"),
        );
    }

    let started = Instant::now();
    for _ in 0..MEASURED_ITERATIONS {
        black_box(
            model
                .forward_with_test_time(
                    &tokens(),
                    BATCH_SIZE,
                    SEQ_LEN,
                    config,
                )
                .expect("measured forward"),
        );
    }
    let elapsed = started.elapsed();
    let token_count = (BATCH_SIZE * SEQ_LEN * MEASURED_ITERATIONS) as f64;
    let seconds = elapsed.as_secs_f64();
    let applications = model
        .looped_topology()
        .logical_layer_applications(config.extra_cycles + 1)
        .expect("logical layer applications");

    println!(
        "{label}: topology={:?}, recurrent_cycles={}, block_applications/forward={}, iterations={}, elapsed={:.3}s, mean={:.3}ms, tokens/s={:.1}",
        model.looped_topology(),
        config.extra_cycles + 1,
        applications,
        MEASURED_ITERATIONS,
        seconds,
        seconds * 1000.0 / MEASURED_ITERATIONS as f64,
        token_count / seconds,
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
        "Prelude/Core/Coda",
        TestTimeConfig {
            extra_cycles: 4,
            halt_tolerance: 0.0,
        },
    );
}
