use mini_gpt::checkpoint::CheckpointBundle;
use mini_gpt::muon::MuonAdamW;
use mini_gpt::{BpeTokenizer, GPT};
use std::path::{Path, PathBuf};
use std::process::Command;

fn unique_temp_dir() -> PathBuf {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("mini_gpt_cli_e2e_{}_{}", std::process::id(), nonce))
}

fn run_trainer(args: &[&str]) {
    let output = Command::new(env!("CARGO_BIN_EXE_gpt_train"))
        .args(args)
        .output()
        .expect("gpt_train process should start");
    assert!(
        output.status.success(),
        "gpt_train failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

fn read_muon_checkpoint(path: &Path) -> usize {
    let bundle = CheckpointBundle::load(path).expect("transactional checkpoint should load");
    let model = GPT::from_bytes(bundle.model()).expect("model should restore");
    let optimizer =
        MuonAdamW::from_bytes(bundle.optimizer(), &model).expect("Muon optimizer should restore");
    optimizer.step_count()
}

#[test]
fn gqa_swiglu_muon_training_checkpoint_and_resume_are_transactional() {
    let root = unique_temp_dir();
    std::fs::create_dir_all(&root).unwrap();

    let corpus_path = root.join("corpus.txt");
    let tokenizer_path = root.join("tokenizer.bpe");
    let corpus = "the quick brown fox jumps over the lazy dog. transformer training checkpoint resume.\n"
        .repeat(80);
    std::fs::write(&corpus_path, &corpus).unwrap();

    let mut tokenizer = BpeTokenizer::new(260).unwrap();
    tokenizer.train(corpus.as_bytes(), |_, _| {});
    tokenizer.save(&tokenizer_path).unwrap();

    let model_path = root.join("model.bin");
    let optimizer_path = root.join("optimizer.bin");
    let state_path = root.join("state.bin");
    let bundle_path = PathBuf::from(format!("{}.ckpt", model_path.display()));

    run_trainer(&[
        "--corpus", corpus_path.to_str().unwrap(),
        "--tokenizer", tokenizer_path.to_str().unwrap(),
        "--steps", "1",
        "--batch-size", "1",
        "--context-length", "4",
        "--device", "cpu",
        "--architecture", "gqa-swiglu",
        "--num-kv-heads", "1",
        "--embedding-dim", "8",
        "--num-heads", "2",
        "--num-layers", "1",
        "--mlp-hidden-dim", "12",
        "--max-seq-len", "8",
        "--optimizer-type", "muon-adamw",
        "--muon-ns-steps", "2",
        "--save-every", "1",
        "--eval-every", "0",
        "--no-monitor",
        "--output-model", model_path.to_str().unwrap(),
        "--output-optimizer", optimizer_path.to_str().unwrap(),
        "--output-state", state_path.to_str().unwrap(),
        "--overwrite",
    ]);
    assert_eq!(read_muon_checkpoint(&bundle_path), 1);

    let resumed_model = root.join("model_next.bin");
    let resumed_optimizer = root.join("optimizer_next.bin");
    let resumed_state = root.join("state_next.bin");
    let resumed_bundle = PathBuf::from(format!("{}.ckpt", resumed_model.display()));

    run_trainer(&[
        "--resume", model_path.to_str().unwrap(),
        "--tokenizer", tokenizer_path.to_str().unwrap(),
        "--steps", "1",
        "--batch-size", "1",
        "--context-length", "4",
        "--device", "cpu",
        "--eval-every", "0",
        "--no-monitor",
        "--output-model", resumed_model.to_str().unwrap(),
        "--output-optimizer", resumed_optimizer.to_str().unwrap(),
        "--output-state", resumed_state.to_str().unwrap(),
    ]);
    assert_eq!(read_muon_checkpoint(&resumed_bundle), 2);

    // La ejecución continua de dos pasos debe ser idéntica a guardar tras el
    // primero, cerrar el proceso y reanudar desde el bundle transaccional.
    let continuous_model = root.join("continuous.bin");
    let continuous_optimizer = root.join("continuous_optimizer.bin");
    let continuous_state = root.join("continuous_state.bin");
    let continuous_bundle = PathBuf::from(format!("{}.ckpt", continuous_model.display()));
    run_trainer(&[
        "--corpus", corpus_path.to_str().unwrap(),
        "--tokenizer", tokenizer_path.to_str().unwrap(),
        "--steps", "2",
        "--batch-size", "1",
        "--context-length", "4",
        "--device", "cpu",
        "--architecture", "gqa-swiglu",
        "--num-kv-heads", "1",
        "--embedding-dim", "8",
        "--num-heads", "2",
        "--num-layers", "1",
        "--mlp-hidden-dim", "12",
        "--max-seq-len", "8",
        "--optimizer-type", "muon-adamw",
        "--muon-ns-steps", "2",
        "--save-every", "1",
        "--eval-every", "0",
        "--no-monitor",
        "--output-model", continuous_model.to_str().unwrap(),
        "--output-optimizer", continuous_optimizer.to_str().unwrap(),
        "--output-state", continuous_state.to_str().unwrap(),
        "--overwrite",
    ]);

    let resumed = CheckpointBundle::load(&resumed_bundle).unwrap();
    let continuous = CheckpointBundle::load(&continuous_bundle).unwrap();
    assert_eq!(resumed.model(), continuous.model(), "resumed model differs from continuous training");
    assert_eq!(resumed.optimizer(), continuous.optimizer(), "resumed optimizer differs from continuous training");
    assert_eq!(resumed.state(), continuous.state(), "resumed DataLoader state differs from continuous training");

    std::fs::remove_dir_all(root).unwrap();
}
