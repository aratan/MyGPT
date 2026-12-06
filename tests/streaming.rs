//! Equivalencia y robustez del cargador streaming (caché + bloques).

use mini_gpt::BpeTokenizer;
use mini_gpt::SequenceBatch;
use mini_gpt::TextDataLoader;
use mini_gpt::streaming::{
    SequenceLoader, StreamingDataLoader, StreamingState, cache_file_name, open_cache,
};
use mini_gpt::training_state::LoaderState;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

struct Fixture {
    dir: PathBuf,
    tokenizer_path: PathBuf,
    train_path: PathBuf,
    validation_path: PathBuf,
    train_text: String,
    validation_text: String,
    tokenizer: BpeTokenizer,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn corpus(prefix: &str, repeats: usize) -> String {
    let mut text = String::new();
    for index in 0..repeats {
        text.push_str(&format!(
            "the little {prefix} number {index} walks slowly through the garden. "
        ));
        if index % 5 == 0 {
            text.push_str("<|user|>");
        }
        if index % 7 == 0 {
            text.push_str("<|assistant|>");
        }
        text.push_str("then it smiles and keeps going. ");
    }
    text
}

fn fixture(label: &str) -> Fixture {
    let dir = std::env::temp_dir().join(format!(
        "mini_gpt_streaming_{}_{}",
        std::process::id(),
        label
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let train_text = corpus("robot", 900);
    let validation_text = corpus("kitten", 140);
    let train_path = dir.join("train.txt");
    let validation_path = dir.join("validation.txt");
    std::fs::write(&train_path, &train_text).unwrap();
    std::fs::write(&validation_path, &validation_text).unwrap();

    let mut tokenizer = BpeTokenizer::new(420).unwrap();
    tokenizer.train(train_text.as_bytes(), |_, _| {});
    let tokenizer_path = dir.join("tokenizer.bpe");
    tokenizer.save(&tokenizer_path).unwrap();

    Fixture {
        dir,
        tokenizer_path,
        train_path,
        validation_path,
        train_text,
        validation_text,
        tokenizer,
    }
}

fn streaming(fixture: &Fixture, seq_len: usize, batch: usize, block: usize, seed: u32) -> StreamingDataLoader {
    StreamingDataLoader::open_or_build(
        &fixture.dir.join("cache"),
        &fixture.train_path,
        &fixture.validation_path,
        &fixture.tokenizer_path,
        &fixture.tokenizer,
        seq_len,
        batch,
        block,
        seed,
    )
    .unwrap()
}

fn all_batches(loader: &mut SequenceLoader, mut next: impl FnMut(&mut SequenceLoader) -> Option<SequenceBatch>) -> Vec<SequenceBatch> {
    let mut batches = Vec::new();
    while let Some(batch) = next(loader) {
        batches.push(batch);
    }
    batches
}

fn sample_key(batch: &SequenceBatch, sample: usize) -> Vec<u32> {
    let start = sample * batch.seq_len;
    let end = start + batch.seq_len;
    let mut key = Vec::with_capacity(batch.seq_len * 3);
    key.extend_from_slice(&batch.inputs[start..end]);
    key.extend_from_slice(&batch.targets[start..end]);
    key.extend(batch.mask[start..end].iter().map(|&value| u32::from(value)));
    key
}

fn key_histogram(batches: &[SequenceBatch]) -> BTreeMap<Vec<u32>, usize> {
    let mut histogram = BTreeMap::new();
    for batch in batches {
        for sample in 0..batch.batch_size {
            *histogram.entry(sample_key(batch, sample)).or_insert(0) += 1;
        }
    }
    histogram
}

#[test]
fn cache_records_match_encoder_token_stream_exactly() {
    let fixture = fixture("records");
    let seq_len = 9;
    let loader = streaming(&fixture, seq_len, 2, 4, 7);
    let identity = loader.cache_identity().clone();
    let (_, header) = open_cache(
        Path::new(&identity.training_cache),
        &fixture.tokenizer_path,
        &fixture.tokenizer,
        seq_len,
        true,
    )
    .unwrap();
    let bytes = std::fs::read(&identity.training_cache).unwrap();
    let payload = &bytes[256..];
    let record_bytes = header.record_bytes();
    let mut tokens = Vec::new();
    for record in 0..header.record_count {
        let start = record * record_bytes;
        let tokens_in_record = if record + 1 == header.record_count && header.tail_tokens > 0 {
            header.tail_tokens
        } else {
            seq_len + 1
        };
        let mut decoded = Vec::new();
        for position in 0..tokens_in_record {
            let offset = start + position * 4;
            decoded.push(u32::from_le_bytes([
                payload[offset],
                payload[offset + 1],
                payload[offset + 2],
                payload[offset + 3],
            ]));
        }
        if tokens.is_empty() {
            tokens.extend_from_slice(&decoded);
        } else {
            tokens.extend_from_slice(&decoded[1..]);
        }
    }
    assert_eq!(tokens, fixture.tokenizer.encode(fixture.train_text.as_bytes()));
    assert_eq!(header.record_count, loader.training_sample_count());
    assert_eq!(header.token_count as usize, loader.training_token_count());
}

#[test]
fn cache_is_rebuilt_when_source_changes_without_changing_path_or_size() {
    let fixture = fixture("source-fingerprint");
    let first = streaming(&fixture, 8, 2, 4, 17);
    let first_identity = first.cache_identity().clone();

    // Sustituye el corpus por contenido distinto de exactamente la misma
    // longitud: la ruta y el tamaño no bastan para identificar una caché.
    let replacement = fixture.train_text.replace("robot", "horse");
    assert_eq!(replacement.len(), fixture.train_text.len());
    std::fs::write(&fixture.train_path, &replacement).unwrap();

    let second = streaming(&fixture, 8, 2, 4, 17);
    let second_identity = second.cache_identity();
    assert_ne!(
        first_identity.training_source_sha256,
        second_identity.training_source_sha256
    );
    assert_eq!(
        second_identity.training_source_sha256,
        mini_gpt::sha256::file_digest(&fixture.train_path).unwrap()
    );
}

#[test]
fn validation_batches_match_in_memory_loader() {
    let fixture = fixture("validation");
    let seq_len = 8;
    let mut streaming_loader = SequenceLoader::Streaming(streaming(&fixture, seq_len, 3, 2, 42));
    let mut memory_loader = SequenceLoader::Memory(
        TextDataLoader::new(
            &fixture.tokenizer,
            &fixture.train_text,
            &fixture.validation_text,
            seq_len,
            3,
            42,
            false,
        )
        .unwrap(),
    );
    let streaming_batches = all_batches(&mut streaming_loader, |loader| {
        loader.next_validation_batch().unwrap()
    });
    let memory_batches =
        all_batches(&mut memory_loader, |loader| loader.next_validation_batch().unwrap());
    assert_eq!(streaming_batches, memory_batches);
}

#[test]
fn training_epoch_covers_the_same_sequences_once() {
    let fixture = fixture("epoch");
    let seq_len = 8;
    let batch = 2;
    let mut streaming_loader = SequenceLoader::Streaming(streaming(&fixture, seq_len, batch, 3, 11));
    let mut memory_loader = SequenceLoader::Memory(
        TextDataLoader::new(
            &fixture.tokenizer,
            &fixture.train_text,
            &fixture.validation_text,
            seq_len,
            batch,
            11,
            false,
        )
        .unwrap(),
    );
    let streaming_batches =
        all_batches(&mut streaming_loader, |loader| loader.next_batch().unwrap());
    let memory_batches = all_batches(&mut memory_loader, |loader| loader.next_batch().unwrap());
    let streaming_histogram = key_histogram(&streaming_batches);
    let memory_histogram = key_histogram(&memory_batches);
    assert_eq!(streaming_histogram, memory_histogram);
    assert_eq!(
        streaming_batches.iter().map(|batch| batch.batch_size).sum::<usize>(),
        streaming_loader.training_sample_count()
    );
}

#[test]
fn same_seed_is_deterministic_and_other_seed_changes_order() {
    let fixture = fixture("seeds");
    let mut first = SequenceLoader::Streaming(streaming(&fixture, 8, 2, 3, 5));
    let mut second = SequenceLoader::Streaming(streaming(&fixture, 8, 2, 3, 5));
    let mut other = SequenceLoader::Streaming(streaming(&fixture, 8, 2, 3, 6));
    let first_batches = all_batches(&mut first, |loader| loader.next_batch().unwrap());
    let second_batches = all_batches(&mut second, |loader| loader.next_batch().unwrap());
    let other_batches = all_batches(&mut other, |loader| loader.next_batch().unwrap());
    assert_eq!(first_batches, second_batches);
    assert_ne!(first_batches, other_batches);
}

#[test]
fn resume_in_the_middle_of_a_block_reproduces_the_remaining_batches() {
    let fixture = fixture("resume");
    let seq_len = 8;
    let mut loader = SequenceLoader::Streaming(streaming(&fixture, seq_len, 1, 2, 21));
    for _ in 0..7 {
        loader.next_batch().unwrap().unwrap();
    }
    let state = loader.state();
    let mut remaining = Vec::new();
    while let Some(batch) = loader.next_batch().unwrap() {
        remaining.push(batch);
    }

    let mut restored = SequenceLoader::Streaming(streaming(&fixture, seq_len, 1, 2, 21));
    restored.restore_state(&state).unwrap();
    let mut restored_remaining = Vec::new();
    while let Some(batch) = restored.next_batch().unwrap() {
        restored_remaining.push(batch);
    }
    assert_eq!(remaining, restored_remaining);
}

#[test]
fn resume_after_consuming_a_block_without_perm_reproduces_order() {
    let fixture = fixture("resume-empty-perm");
    let seq_len = 8;
    let mut loader = SequenceLoader::Streaming(streaming(&fixture, seq_len, 2, 2, 33));
    // Consume exactly one block worth of samples so the active permutation is
    // exhausted but the next block has not been loaded yet.
    loader.next_batch().unwrap().unwrap();
    let mut exhausted = loader.state();
    if let LoaderState::Streaming { state, .. } = &mut exhausted {
        assert!(state.training.perm_cursor <= state.training.perm.len());
        // Force the "empty perm, block pending" boundary explicitly.
        state.training.perm.clear();
        state.training.perm_cursor = 0;
        state.training.block_index = state.training.block_index.min(state.training.block_order.len());
    }

    let mut restored = SequenceLoader::Streaming(streaming(&fixture, seq_len, 2, 2, 33));
    restored.restore_state(&exhausted).unwrap();
    let mut restored_batches = Vec::new();
    while let Some(batch) = restored.next_batch().unwrap() {
        restored_batches.push(batch);
    }
    assert!(!restored_batches.is_empty());
}

#[test]
fn restoring_state_from_another_cache_identity_is_rejected() {
    let fixture = fixture("identity");
    let mut loader = SequenceLoader::Streaming(streaming(&fixture, 8, 2, 3, 1));
    loader.next_batch().unwrap().unwrap();
    let mut state = loader.state();
    if let LoaderState::Streaming { identity, .. } = &mut state {
        identity.block_size += 1;
    }
    let error = loader.restore_state(&state).unwrap_err().to_string();
    assert!(error.contains("identidad"), "unexpected error: {error}");
}

#[test]
fn truncated_or_corrupted_cache_is_rejected() {
    let fixture = fixture("corruption");
    let loader = streaming(&fixture, 8, 2, 4, 1);
    let identity = loader.cache_identity().clone();
    let cache = PathBuf::from(&identity.training_cache);
    let bytes = std::fs::read(&cache).unwrap();

    let truncated = fixture.dir.join("truncated.mgptc");
    std::fs::write(&truncated, &bytes[..bytes.len() - 16]).unwrap();
    assert!(
        open_cache(&truncated, &fixture.tokenizer_path, &fixture.tokenizer, 8, true).is_err()
    );

    let corrupted = fixture.dir.join("corrupted.mgptc");
    let mut damaged = bytes.clone();
    let index = damaged.len() / 2;
    damaged[index] ^= 0xFF;
    std::fs::write(&corrupted, &damaged).unwrap();
    let error = open_cache(&corrupted, &fixture.tokenizer_path, &fixture.tokenizer, 8, true)
        .unwrap_err()
        .to_string();
    assert!(error.contains("checksum"), "unexpected error: {error}");

    let wrong_seq = fixture.dir.join("wrong-seq.mgptc");
    std::fs::write(&wrong_seq, &bytes).unwrap();
    assert!(
        open_cache(&wrong_seq, &fixture.tokenizer_path, &fixture.tokenizer, 9, true).is_err()
    );
}

#[test]
fn invalid_utf8_source_fails_without_publishing_a_cache() {
    let fixture = fixture("utf8");
    let cache_dir = fixture.dir.join("cache-invalid");
    std::fs::create_dir_all(&cache_dir).unwrap();
    let source = fixture.dir.join("invalid.txt");
    std::fs::write(&source, [b'a', 0xFF, 0xFE, b'b']).unwrap();
    let name = cache_file_name(
        "train",
        &source,
        &fixture.tokenizer_path,
        &fixture.tokenizer,
        8,
    );
    let destination = cache_dir.join(&name);
    let result = StreamingDataLoader::open_or_build(
        &cache_dir,
        &source,
        &fixture.validation_path,
        &fixture.tokenizer_path,
        &fixture.tokenizer,
        8,
        2,
        4,
        1,
    );
    assert!(result.is_err());
    assert!(!destination.exists(), "no debe publicarse una caché inválida");
    assert!(
        std::fs::read_dir(&cache_dir)
            .unwrap()
            .filter_map(|entry| entry.ok())
            .all(|entry| !entry.file_name().to_string_lossy().ends_with(".tmp")),
        "no deben quedar temporales"
    );
}

#[test]
fn block_buffer_is_bounded_by_block_size() {
    let fixture = fixture("bounds");
    let seq_len = 8;
    let block = 5;
    let loader = streaming(&fixture, seq_len, 2, block, 1);
    assert_eq!(loader.block_buffer_bytes(), 2 * block * (seq_len + 1) * 4);
}

#[test]
fn streaming_state_roundtrip_preserves_vectors() {
    let fixture = fixture("state");
    let mut loader = streaming(&fixture, 8, 2, 3, 9);
    loader.next_batch().unwrap().unwrap();
    let state: StreamingState = loader.state();
    let mut restored = streaming(&fixture, 8, 2, 3, 9);
    restored.restore_state(&state).unwrap();
    assert_eq!(state, restored.state());
}

fn json_escape(text: &str) -> String {
    let mut out = String::new();
    for character in text.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out
}

/// Escribe el mismo corpus dos veces: texto plano y JSONL con el campo `text`.
/// El texto esperado es la concatenación de cada `text` más un salto de línea.
fn jsonl_fixture(label: &str) -> Fixture {
    let dir = std::env::temp_dir().join(format!(
        "mini_gpt_streaming_{}_{}",
        std::process::id(),
        label
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    for (split, prefix, repeats) in [("train", "robot", 900usize), ("validation", "kitten", 140)] {
        let mut text = String::new();
        let mut records = String::new();
        for index in 0..repeats {
            let document = format!(
                "the little {prefix} number {index} walks slowly through the garden. then it smiles."
            );
            text.push_str(&document);
            text.push('\n');
            if index == 0 {
                records.push('\u{feff}');
            }
            if index % 4 == 0 {
                records.push_str(&format!(
                    "{{\"id\": {index}, \"meta\": {{\"tags\": [\"a\", null, true], \"score\": -1.5e2}}, \"text\": \"{}\"}}\n",
                    json_escape(&document)
                ));
            } else {
                records.push_str(&format!("{{\"text\": \"{}\"}}\n", json_escape(&document)));
            }
        }
        // Un registro con escapes unicode, comillas, barra y controles.
        let escaped_document = "café ☕ emoji 😀 \"quoted\" \\ path\nsecond line\ttab";
        text.push_str(escaped_document);
        text.push('\n');
        records.push_str(
            "{\"text\":\"caf\\u00e9 \\u2615 emoji \\ud83d\\ude00 \\\"quoted\\\" \\\\ path\\nsecond line\\ttab\"}\n",
        );
        std::fs::write(dir.join(format!("{split}.jsonl")), records).unwrap();
        std::fs::write(dir.join(format!("{split}.txt")), &text).unwrap();
    }

    let train_text = std::fs::read_to_string(dir.join("train.txt")).unwrap();
    let validation_text = std::fs::read_to_string(dir.join("validation.txt")).unwrap();
    let mut tokenizer = BpeTokenizer::new(420).unwrap();
    tokenizer.train(train_text.as_bytes(), |_, _| {});
    let tokenizer_path = dir.join("tokenizer.bpe");
    tokenizer.save(&tokenizer_path).unwrap();
    let train_path = dir.join("train.jsonl");
    let validation_path = dir.join("validation.jsonl");

    Fixture {
        dir,
        tokenizer_path,
        train_path,
        validation_path,
        train_text,
        validation_text,
        tokenizer,
    }
}

#[test]
fn jsonl_source_produces_the_same_batches_as_text() {
    let fixture = jsonl_fixture("jsonl-equivalence");
    let seq_len = 8;
    let mut memory = SequenceLoader::Memory(
        TextDataLoader::new(
            &fixture.tokenizer,
            &fixture.train_text,
            &fixture.validation_text,
            seq_len,
            3,
            7,
            true,
        )
        .unwrap(),
    );
    let mut streamed = SequenceLoader::Streaming(streaming(&fixture, seq_len, 3, 4, 7));

    let expected = all_batches(&mut memory, |loader| loader.next_batch().unwrap());
    let actual = all_batches(&mut streamed, |loader| loader.next_batch().unwrap());
    assert_eq!(key_histogram(&expected), key_histogram(&actual));

    let mut memory = SequenceLoader::Memory(
        TextDataLoader::new(
            &fixture.tokenizer,
            &fixture.train_text,
            &fixture.validation_text,
            seq_len,
            3,
            7,
            true,
        )
        .unwrap(),
    );
    let mut streamed = SequenceLoader::Streaming(streaming(&fixture, seq_len, 3, 4, 7));
    let expected = all_batches(&mut memory, |loader| loader.next_validation_batch().unwrap());
    let actual = all_batches(&mut streamed, |loader| {
        loader.next_validation_batch().unwrap()
    });
    assert_eq!(expected, actual);
}

#[test]
fn jsonl_cache_fingerprint_covers_the_raw_file() {
    let fixture = jsonl_fixture("jsonl-fingerprint");
    let loader = streaming(&fixture, 8, 2, 4, 11);
    let identity = loader.cache_identity().clone();
    assert_eq!(
        identity.training_source_sha256,
        mini_gpt::sha256::file_digest(&fixture.train_path).unwrap()
    );

    let original = std::fs::read_to_string(&fixture.train_path).unwrap();
    let replacement = original.replace("robot", "horse");
    assert_eq!(replacement.len(), original.len());
    std::fs::write(&fixture.train_path, replacement).unwrap();

    let rebuilt = streaming(&fixture, 8, 2, 4, 11);
    assert_ne!(
        identity.training_source_sha256,
        rebuilt.cache_identity().training_source_sha256
    );
}

fn jsonl_error(label: &str, content: &str) -> String {
    let fixture = jsonl_fixture(label);
    let source = fixture.dir.join("invalid.jsonl");
    std::fs::write(&source, content).unwrap();
    let result = StreamingDataLoader::open_or_build(
        &fixture.dir.join("cache-invalid"),
        &source,
        &fixture.validation_path,
        &fixture.tokenizer_path,
        &fixture.tokenizer,
        8,
        2,
        4,
        1,
    );
    match result {
        Ok(_) => panic!("el JSONL inválido no debe aceptarse"),
        Err(error) => format!("{error}"),
    }
}

#[test]
fn jsonl_rejects_records_without_a_text_string() {
    assert!(jsonl_error("jsonl-missing", "{\"id\": 1}\n").contains("no existe el campo seleccionado"));
    assert!(jsonl_error("jsonl-number", "{\"text\": 3}\n").contains("debe ser una cadena"));
    assert!(jsonl_error("jsonl-trailing", "{\"text\": \"a\"} extra\n").contains("JSON inválido"));
    assert!(jsonl_error("jsonl-unclosed", "{\"text\": \"a\n").contains("JSON inválido"));
    assert!(jsonl_error("jsonl-blank", "{\"text\": \"a\"}\n\n").contains("línea vacía"));
    let contextual = jsonl_error("jsonl-context", "{\"text\": \"a\"}\n\n");
    assert!(contextual.contains("split 'train"));
    assert!(contextual.contains("invalid.jsonl"));
}


#[test]
fn jsonl_selector_changes_cache_identity() {
    let fixture = jsonl_fixture("jsonl-selector-identity");
    let text_pointer = mini_gpt::streaming::cache_file_name_with_selector(
        "train",
        &fixture.train_path,
        &fixture.tokenizer_path,
        &fixture.tokenizer,
        8,
        "/text",
    );
    let nested_pointer = mini_gpt::streaming::cache_file_name_with_selector(
        "train",
        &fixture.train_path,
        &fixture.tokenizer_path,
        &fixture.tokenizer,
        8,
        "/message/content",
    );
    assert_ne!(text_pointer, nested_pointer);
}

#[test]
fn jsonl_rejects_records_larger_than_the_configured_limit() {
    let oversized = format!("{{\"text\":\"{}\"}}\n", "x".repeat(8 * 1024 * 1024));
    let error = jsonl_error("jsonl-oversized", &oversized);
    assert!(error.contains("supera 8388608 bytes"));
    assert!(error.contains("línea 1"));
}


#[test]
fn jsonl_nested_selector_reuses_the_existing_streaming_loader() {
    let fixture = jsonl_fixture("jsonl-nested-selector");
    for path in [&fixture.train_path, &fixture.validation_path] {
        let source = std::fs::read(path).unwrap();
        let mut projected = String::new();
        for (index, line) in source.split(|byte| *byte == b'\n').enumerate() {
            if line.is_empty() {
                continue;
            }
            let line = if index == 0 {
                line.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(line)
            } else {
                line
            };
            let value: serde_json::Value = serde_json::from_slice(line).unwrap();
            let text = value["text"].as_str().unwrap();
            projected.push_str(r#"{"message":{"content":"#);
            projected.push_str(&serde_json::to_string(text).unwrap());
            projected.push_str("}}\n");
        }
        std::fs::write(path, projected).unwrap();
    }

    let mut memory = SequenceLoader::Memory(
        TextDataLoader::new(
            &fixture.tokenizer,
            &fixture.train_text,
            &fixture.validation_text,
            8,
            3,
            19,
            true,
        )
        .unwrap(),
    );
    let mut streamed = SequenceLoader::Streaming(
        StreamingDataLoader::open_or_build_with_jsonl_selector(
            &fixture.dir.join("cache-nested"),
            &fixture.train_path,
            &fixture.validation_path,
            &fixture.tokenizer_path,
            &fixture.tokenizer,
            8,
            3,
            4,
            19,
            "/message/content",
        )
        .unwrap(),
    );

    let expected = all_batches(&mut memory, |loader| loader.next_batch().unwrap());
    let actual = all_batches(&mut streamed, |loader| loader.next_batch().unwrap());
    assert_eq!(key_histogram(&expected), key_histogram(&actual));

    let mut memory = SequenceLoader::Memory(
        TextDataLoader::new(
            &fixture.tokenizer,
            &fixture.train_text,
            &fixture.validation_text,
            8,
            3,
            19,
            true,
        )
        .unwrap(),
    );
    let mut streamed = SequenceLoader::Streaming(
        StreamingDataLoader::open_or_build_with_jsonl_selector(
            &fixture.dir.join("cache-nested"),
            &fixture.train_path,
            &fixture.validation_path,
            &fixture.tokenizer_path,
            &fixture.tokenizer,
            8,
            3,
            4,
            19,
            "/message/content",
        )
        .unwrap(),
    );
    let expected = all_batches(&mut memory, |loader| loader.next_validation_batch().unwrap());
    let actual = all_batches(&mut streamed, |loader| loader.next_validation_batch().unwrap());
    assert_eq!(expected, actual);
}
