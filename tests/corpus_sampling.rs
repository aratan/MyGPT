use mini_gpt::data::sample_corpus_utf8;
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
