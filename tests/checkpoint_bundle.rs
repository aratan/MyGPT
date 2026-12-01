use mini_gpt::adamw::{AdamW, AdamWConfig};
use mini_gpt::checkpoint::CheckpointBundle;
use mini_gpt::data::DataLoaderState;
use mini_gpt::training_state::{LoaderState, MemoryFingerprint, TrainingState};
use mini_gpt::GPT;

fn sample_state() -> TrainingState {
    TrainingState {
        corpus_path: "train.txt".to_string(),
        validation_corpus_path: "valid.txt".to_string(),
        tokenizer_path: "tokenizer.bpe".to_string(),
        epoch: 2,
        processed_tokens: 4096,
        memory_fingerprint: Some(MemoryFingerprint {
            training_sha256: [1u8; 32],
            validation_sha256: [2u8; 32],
            tokenizer_sha256: [3u8; 32],
        }),
        loaders: LoaderState::Memory(DataLoaderState {
            training_order: vec![3, 1, 0, 2],
            validation_order: vec![1, 0],
            training_cursor: 2,
            validation_cursor: 1,
            generator_state: "11,22,33,44".to_string(),
        }),
    }
}

#[test]
fn bundle_restores_the_three_artifacts_consistently() {
    let model = GPT::new(32, 8, 2, 2, 16, 8, 2026, 1.0e-5).unwrap();
    let optimizer = AdamW::new(
        &model,
        AdamWConfig {
            learning_rate: 1.0e-3,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1.0e-8,
            weight_decay: 0.01,
        },
    )
    .unwrap();
    let state = sample_state();

    let path = std::env::temp_dir().join(format!(
        "mini_gpt_bundle_{}_{}.ckpt",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let bundle = CheckpointBundle::new(
        model.to_bytes().unwrap(),
        optimizer.to_bytes().unwrap(),
        state.to_bytes(),
    );
    bundle.save(&path).unwrap();

    let loaded = CheckpointBundle::load(&path).unwrap();
    let _ = std::fs::remove_file(&path);

    let restored_model = GPT::from_bytes(loaded.model()).unwrap();
    let restored_optimizer = AdamW::from_bytes(loaded.optimizer(), &restored_model).unwrap();
    let restored_state = TrainingState::from_bytes(loaded.state()).unwrap();

    let tokens = [1u32, 4, 7, 2, 9];
    assert_eq!(
        restored_model.forward(&tokens, 1, tokens.len()).unwrap().data(),
        model.forward(&tokens, 1, tokens.len()).unwrap().data()
    );
    assert_eq!(
        restored_optimizer.to_bytes().unwrap(),
        optimizer.to_bytes().unwrap()
    );
    assert_eq!(restored_state, state);
}

#[test]
fn bundle_load_rejects_corrupted_section_checksum() {
    let model = GPT::new(32, 8, 2, 2, 16, 8, 2026, 1.0e-5).unwrap();
    let optimizer = AdamW::new(&model, AdamWConfig::default()).unwrap();
    let state = sample_state();
    let bundle = CheckpointBundle::new(
        model.to_bytes().unwrap(),
        optimizer.to_bytes().unwrap(),
        state.to_bytes(),
    );

    let path = std::env::temp_dir().join(format!(
        "mini_gpt_corrupt_bundle_{}_{}.ckpt",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    bundle.save(&path).unwrap();

    let mut bytes = std::fs::read(&path).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0x80;
    std::fs::write(&path, bytes).unwrap();

    let error = CheckpointBundle::load(&path).unwrap_err();
    assert!(
        error.to_string().contains("checksum"),
        "unexpected error: {error}"
    );
    std::fs::remove_file(path).unwrap();
}

#[test]
fn rejected_empty_bundle_does_not_replace_existing_checkpoint() {
    let path = std::env::temp_dir().join(format!(
        "mini_gpt_preserve_bundle_{}_{}.ckpt",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let original = CheckpointBundle::new(vec![1, 2, 3], vec![4, 5], vec![6, 7]);
    original.save(&path).unwrap();
    let original_bytes = std::fs::read(&path).unwrap();

    let invalid = CheckpointBundle::new(Vec::new(), vec![8], vec![9]);
    assert!(invalid.save(&path).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), original_bytes);

    std::fs::remove_file(path).unwrap();
}

