use mini_gpt::data::{sample_corpus_utf8, sample_utf8_reader};
use mini_gpt::import::jsonl::JsonlTextReader;
use std::io::Cursor;
use std::path::PathBuf;

fn temporary_path(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "mini_gpt_sample_{label}_{}_{}.txt",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ))
}

#[test]
fn small_corpus_is_read_whole() {
    let path = temporary_path("small");
    std::fs::write(&path, "Uno. Dos. Tres.\n").unwrap();
    let sample = sample_corpus_utf8(&path, 1024).unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(sample.text, "Uno. Dos. Tres.\n");
    assert_eq!(sample.chunks, 1);
    assert_eq!(sample.sample_bytes, sample.text.len());
}

#[test]
fn large_corpus_sample_is_bounded_deterministic_and_utf8() {
    let path = temporary_path("large");
    let mut corpus = String::new();
    while corpus.len() < 200 * 1024 {
        corpus.push_str("Había una niña llamada Lily. ");
    }
    std::fs::write(&path, &corpus).unwrap();

    let first = sample_corpus_utf8(&path, 64 * 1024).unwrap();
    let second = sample_corpus_utf8(&path, 64 * 1024).unwrap();
    let _ = std::fs::remove_file(&path);

    assert!(first.sample_bytes <= 64 * 1024);
    assert!(first.text.starts_with("Había una niña"));
    assert_eq!(first.text, second.text);
    assert_eq!(first.sha256, second.sha256);
    assert_eq!(first.chunks, second.chunks);
    assert_eq!(first.chunks, 64);
    assert_eq!(first.source_bytes, corpus.len() as u64);
    assert_eq!(first.sample_bytes, first.text.len());
    assert!(first.text.chars().any(|character| character == 'í'));
}

#[test]
fn invalid_utf8_is_rejected() {
    let path = temporary_path("invalid");
    std::fs::write(&path, [0xff, 0xfe, 0xfd]).unwrap();
    let result = sample_corpus_utf8(&path, 1024);
    let _ = std::fs::remove_file(&path);
    assert!(result.is_err());
}

#[test]
fn zero_budget_is_rejected() {
    let path = temporary_path("zero");
    std::fs::write(&path, "texto").unwrap();
    let result = sample_corpus_utf8(&path, 0);
    let _ = std::fs::remove_file(&path);
    assert!(result.is_err());
}


#[test]
fn jsonl_projected_stream_sampling_is_bounded_deterministic_and_utf8() {
    let source = format!("{{\"text\":\"{}\"}}\n", "á".repeat(100_000));
    let source_bytes = source.len() as u64;
    let mut open = || {
        JsonlTextReader::new(Cursor::new(source.as_bytes()), "train", "/text")
    };
    let first = sample_utf8_reader(&mut open, source_bytes, 64 * 1024, "fixture.jsonl").unwrap();
    let second = sample_utf8_reader(&mut open, source_bytes, 64 * 1024, "fixture.jsonl").unwrap();

    assert!(first.sample_bytes <= 64 * 1024);
    assert_eq!(first.source_bytes, source_bytes);
    assert_eq!(first.chunks, 64);
    assert_eq!(first.text, second.text);
    assert_eq!(first.sha256, second.sha256);
    assert!(first.text.contains('á'));
}

#[test]
fn tokenizer_train_accepts_nested_jsonl_and_bounded_sampling() {
    use std::process::Command;

    let dir = temporary_path("tokenizer_jsonl");
    std::fs::create_dir_all(&dir).unwrap();
    let train = dir.join("train.jsonl");
    let validation = dir.join("validation.jsonl");
    let output = dir.join("tokenizer.bpe");
    let train_text = "á".repeat(100_000);
    let validation_text = "validación independiente".repeat(20);
    let train_record = format!(
        "{{\"message\":{{\"content\":{}}}}}\n",
        serde_json::to_string(&train_text).unwrap()
    );
    let validation_record = format!(
        "{{\"message\":{{\"content\":{}}}}}\n",
        serde_json::to_string(&validation_text).unwrap()
    );
    std::fs::write(&train, train_record).unwrap();
    std::fs::write(&validation, validation_record).unwrap();

    let missing_selector = Command::new(env!("CARGO_BIN_EXE_tokenizer_train"))
        .args([
            "--train-corpus",
            train.to_str().unwrap(),
            "--validation-corpus",
            validation.to_str().unwrap(),
            "--vocab-size",
            "260",
            "--output",
            output.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!missing_selector.status.success());
    assert!(String::from_utf8_lossy(&missing_selector.stderr).contains("--jsonl-text-field"));

    let result = Command::new(env!("CARGO_BIN_EXE_tokenizer_train"))
        .args([
            "--train-corpus",
            train.to_str().unwrap(),
            "--validation-corpus",
            validation.to_str().unwrap(),
            "--jsonl-text-field",
            "/message/content",
            "--max-train-bytes",
            "65536",
            "--vocab-size",
            "260",
            "--output",
            output.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        result.status.success(),
        "tokenizer_train failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(output.exists());
    assert!(String::from_utf8_lossy(&result.stdout).contains("Muestra determinista"));
    let _ = std::fs::remove_dir_all(&dir);
}
