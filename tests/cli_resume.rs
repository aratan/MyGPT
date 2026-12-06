use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

struct TestDirectory(PathBuf);

impl TestDirectory {
    fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock before UNIX epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "mygpt-cli-resume-{}-{nonce}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).expect("create test directory");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TestDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn run(command: &mut Command, description: &str) {
    let output = command
        .output()
        .unwrap_or_else(|error| panic!("{description}: could not start process: {error}"));
    assert!(
        output.status.success(),
        "{description} failed ({}):\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn cli_resumes_from_bundle_without_legacy_sidecars() {
    let temp = TestDirectory::new();
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let corpus = root.join("data/conversations.txt");
    let tokenizer = temp.path().join("tokenizer.bpe");
    let model = temp.path().join("model.bin");
    let optimizer = temp.path().join("model_adamw.bin");
    let state = temp.path().join("model.bin.data");
    let bundle = temp.path().join("model.bin.ckpt");

    run(
        Command::new(env!("CARGO_BIN_EXE_tokenizer_train"))
            .args([
                "--corpus",
                corpus.to_str().unwrap(),
                "--vocab-size",
                "300",
                "--output",
                tokenizer.to_str().unwrap(),
                "--overwrite",
            ]),
        "tokenizer training",
    );

    run(
        Command::new(env!("CARGO_BIN_EXE_gpt_train"))
            .args([
                "--corpus",
                corpus.to_str().unwrap(),
                "--tokenizer",
                tokenizer.to_str().unwrap(),
                "--steps",
                "2",
                "--batch-size",
                "1",
                "--context-length",
                "8",
                "--embedding-dim",
                "16",
                "--num-heads",
                "2",
                "--num-layers",
                "1",
                "--mlp-hidden-dim",
                "32",
                "--max-seq-len",
                "8",
                "--device",
                "cpu",
                "--save-every",
                "1",
                "--eval-every",
                "0",
                "--no-monitor",
                "--output-model",
                model.to_str().unwrap(),
                "--output-optimizer",
                optimizer.to_str().unwrap(),
                "--output-state",
                state.to_str().unwrap(),
            ]),
        "initial CPU training",
    );

    assert!(bundle.is_file(), "training did not publish the checkpoint bundle");
    assert!(model.is_file(), "training did not publish the model mirror");
    assert!(optimizer.is_file(), "training did not publish the AdamW mirror");
    assert!(state.is_file(), "training did not publish the loader-state mirror");

    // The bundle must be sufficient on its own; resume must not silently fall
    // back to legacy files or try to parse the bundle as a MINIGPTM model.
    std::fs::remove_file(&model).unwrap();
    std::fs::remove_file(&optimizer).unwrap();
    std::fs::remove_file(&state).unwrap();

    let next_model = temp.path().join("model_next.bin");
    let next_optimizer = temp.path().join("model_next_adamw.bin");
    let next_state = temp.path().join("model_next.bin.data");
    let next_bundle = temp.path().join("model_next.bin.ckpt");

    run(
        Command::new(env!("CARGO_BIN_EXE_gpt_train"))
            .args([
                "--resume",
                bundle.to_str().unwrap(),
                "--steps",
                "1",
                "--batch-size",
                "1",
                "--context-length",
                "8",
                "--device",
                "cpu",
                "--save-every",
                "1",
                "--eval-every",
                "0",
                "--no-monitor",
                "--output-model",
                next_model.to_str().unwrap(),
                "--output-optimizer",
                next_optimizer.to_str().unwrap(),
                "--output-state",
                next_state.to_str().unwrap(),
            ]),
        "resume from bundle path",
    );

    assert!(
        next_bundle.is_file(),
        "resume did not publish the next checkpoint bundle"
    );
    assert!(next_model.is_file(), "resume did not publish the next model");
    assert!(
        next_optimizer.is_file(),
        "resume did not publish the next AdamW state"
    );
    assert!(
        next_state.is_file(),
        "resume did not publish the next loader state"
    );

    run(
        Command::new(env!("CARGO_BIN_EXE_gpt_chat")).args([
            "--model",
            next_model.to_str().unwrap(),
            "--tokenizer",
            tokenizer.to_str().unwrap(),
            "--device",
            "cpu",
            "--mode",
            "completion",
            "--prompt",
            "hola",
            "--max-tokens",
            "2",
        ]),
        "CPU inference from resumed model",
    );
}
