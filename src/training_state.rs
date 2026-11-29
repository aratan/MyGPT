//! Persistencia legible del estado de entrenamiento (`*.data`).
//!
//! Versión 1: un único corpus legacy.
//! Versión 2: splits oficiales train/validation.
//! Versión 3: añade el cargador streaming (caché tokenizada + bloques); la
//! versión 1 y 2 se siguen leyendo y siempre se interpretan como cargador en
//! memoria, nunca como streaming.

use crate::data::DataLoaderState;
use crate::error::{Error, Result};
use crate::serialize::write_atomic;
use crate::sha256;
use crate::streaming::{CacheIdentity, SplitStreamState, StreamingState};
use std::path::Path;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoaderState {
    Memory(DataLoaderState),
    Streaming {
        identity: Box<CacheIdentity>,
        state: Box<StreamingState>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrainingState {
    pub corpus_path: String,
    /// Ruta del split oficial de validación; vacío para checkpoints legacy v1.
    pub validation_corpus_path: String,
    pub tokenizer_path: String,
    pub epoch: usize,
    pub processed_tokens: usize,
    pub loaders: LoaderState,
}

fn encode_training_state(state: &TrainingState) -> Vec<u8> {
    let mut output = String::new();
    output.push_str("MINI_GPT_TRAINING_STATE 3\n");
    output.push_str(&format!("corpus {}\n", quote(&state.corpus_path)));
    output.push_str(&format!(
        "validation_corpus {}\n",
        quote(&state.validation_corpus_path)
    ));
    output.push_str(&format!("tokenizer {}\n", quote(&state.tokenizer_path)));
    output.push_str(&format!("epoch {}\n", state.epoch));
    output.push_str(&format!("processed_tokens {}\n", state.processed_tokens));
    match &state.loaders {
        LoaderState::Memory(data) => {
            output.push_str("loader memory\n");
            output.push_str(&format!("generator {}\n", quote(&data.generator_state)));
            output.push_str(&format!("training_cursor {}\n", data.training_cursor));
            output.push_str(&format!("validation_cursor {}\n", data.validation_cursor));
            push_list(&mut output, "training_order", &data.training_order);
            push_list(&mut output, "validation_order", &data.validation_order);
        }
        LoaderState::Streaming { identity, state } => {
            output.push_str("loader streaming\n");
            output.push_str(&format!(
                "cache_training {}\n",
                quote(&identity.training_cache)
            ));
            output.push_str(&format!(
                "cache_validation {}\n",
                quote(&identity.validation_cache)
            ));
            output.push_str(&format!("cache_seq_len {}\n", identity.seq_len));
            output.push_str(&format!("cache_block_size {}\n", identity.block_size));
            output.push_str(&format!(
                "cache_training_records {}\n",
                identity.training_records
            ));
            output.push_str(&format!(
                "cache_validation_records {}\n",
                identity.validation_records
            ));
            output.push_str(&format!(
                "cache_training_sha {}\n",
                sha256::hex(&identity.training_source_sha256)
            ));
            output.push_str(&format!(
                "cache_validation_sha {}\n",
                sha256::hex(&identity.validation_source_sha256)
            ));
            output.push_str(&format!(
                "cache_tokenizer_sha {}\n",
                sha256::hex(&identity.tokenizer_sha256)
            ));
            push_stream(&mut output, "train", &state.training);
            push_stream(&mut output, "validation", &state.validation);
        }
    }
    output.into_bytes()
}

pub fn save_training_state(path: &Path, state: &TrainingState) -> Result<()> {
    write_atomic(path, &state.to_bytes())
}

impl TrainingState {
    pub fn to_bytes(&self) -> Vec<u8> {
        encode_training_state(self)
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        let text = std::str::from_utf8(data)
            .map_err(|error| Error::new(format!("Invalid training state encoding: {error}")))?;
        parse_training_state(text)
    }
}

fn push_list(output: &mut String, key: &str, values: &[usize]) {
    output.push_str(key);
    for &value in values {
        output.push(' ');
        output.push_str(&value.to_string());
    }
    output.push('\n');
}

fn push_stream(output: &mut String, prefix: &str, state: &SplitStreamState) {
    push_list(output, &format!("{prefix}_block_order"), &state.block_order);
    output.push_str(&format!("{prefix}_block_index {}\n", state.block_index));
    push_list(output, &format!("{prefix}_perm"), &state.perm);
    output.push_str(&format!(
        "{prefix}_perm_cursor {}\n",
        state.perm_cursor
    ));
    output.push_str(&format!(
        "{prefix}_rng {}\n",
        quote(&format!(
            "{},{},{},{}",
            state.rng[0], state.rng[1], state.rng[2], state.rng[3]
        ))
    ));
}

pub fn load_training_state(path: &Path) -> Result<TrainingState> {
    let content = std::fs::read_to_string(path).map_err(|error| {
        Error::new(format!(
            "Cannot open training state {}: {error}",
            path.display()
        ))
    })?;
    parse_training_state(&content)
}

fn parse_training_state(content: &str) -> Result<TrainingState> {
    let mut lines = content.lines();
    let header = lines
        .next()
        .ok_or_else(|| Error::new("Invalid training state header"))?;
    let version = match header.trim() {
        "MINI_GPT_TRAINING_STATE 1" => 1,
        "MINI_GPT_TRAINING_STATE 2" => 2,
        "MINI_GPT_TRAINING_STATE 3" => 3,
        _ => return Err(Error::new("Invalid training state header")),
    };

    let corpus_path = parse_quoted(next_line(&mut lines, "corpus")?, "corpus")?;
    let validation_corpus_path = if version >= 2 {
        parse_quoted(
            next_line(&mut lines, "validation_corpus")?,
            "validation_corpus",
        )?
    } else {
        String::new()
    };
    let tokenizer_path = parse_quoted(next_line(&mut lines, "tokenizer")?, "tokenizer")?;
    let epoch = parse_number(next_line(&mut lines, "epoch")?, "epoch")?;
    let processed_tokens = parse_number(
        next_line(&mut lines, "processed_tokens")?,
        "processed_tokens",
    )?;

    let loaders = if version >= 3 {
        parse_loader(&mut lines)?
    } else {
        LoaderState::Memory(parse_memory_loader(&mut lines)?)
    };

    Ok(TrainingState {
        corpus_path,
        validation_corpus_path,
        tokenizer_path,
        epoch,
        processed_tokens,
        loaders,
    })
}

fn parse_loader<'a>(lines: &mut impl Iterator<Item = &'a str>) -> Result<LoaderState> {
    let kind = next_line(lines, "loader")?;
    match kind {
        "memory" => Ok(LoaderState::Memory(parse_memory_loader(lines)?)),
        "streaming" => {
            let training_cache =
                parse_quoted(next_line(lines, "cache_training")?, "cache_training")?;
            let validation_cache = parse_quoted(
                next_line(lines, "cache_validation")?,
                "cache_validation",
            )?;
            let seq_len = parse_number(next_line(lines, "cache_seq_len")?, "cache_seq_len")?;
            let block_size = parse_number(
                next_line(lines, "cache_block_size")?,
                "cache_block_size",
            )?;
            let training_records = parse_number(
                next_line(lines, "cache_training_records")?,
                "cache_training_records",
            )?;
            let validation_records = parse_number(
                next_line(lines, "cache_validation_records")?,
                "cache_validation_records",
            )?;
            let training_source_sha256 = parse_hash(
                next_line(lines, "cache_training_sha")?,
                "cache_training_sha",
            )?;
            let validation_source_sha256 = parse_hash(
                next_line(lines, "cache_validation_sha")?,
                "cache_validation_sha",
            )?;
            let tokenizer_sha256 = parse_hash(
                next_line(lines, "cache_tokenizer_sha")?,
                "cache_tokenizer_sha",
            )?;
            let training = parse_stream(lines, "train")?;
            let validation = parse_stream(lines, "validation")?;
            Ok(LoaderState::Streaming {
                identity: Box::new(CacheIdentity {
                    training_cache,
                    validation_cache,
                    seq_len,
                    block_size,
                    training_records,
                    validation_records,
                    training_source_sha256,
                    validation_source_sha256,
                    tokenizer_sha256,
                }),
                state: Box::new(StreamingState {
                    training,
                    validation,
                }),
            })
        }
        other => Err(Error::new(format!(
            "Tipo de cargador desconocido en el estado: {other}"
        ))),
    }
}

fn parse_memory_loader<'a>(lines: &mut impl Iterator<Item = &'a str>) -> Result<DataLoaderState> {
    let generator_state = parse_quoted(next_line(lines, "generator")?, "generator")?;
    let training_cursor = parse_number(
        next_line(lines, "training_cursor")?,
        "training_cursor",
    )?;
    let validation_cursor = parse_number(
        next_line(lines, "validation_cursor")?,
        "validation_cursor",
    )?;
    let training_order = parse_list(next_line(lines, "training_order")?, "training_order")?;
    let validation_order = parse_list(
        next_line(lines, "validation_order")?,
        "validation_order",
    )?;
    Ok(DataLoaderState {
        training_order,
        validation_order,
        training_cursor,
        validation_cursor,
        generator_state,
    })
}

fn parse_stream<'a>(
    lines: &mut impl Iterator<Item = &'a str>,
    prefix: &str,
) -> Result<SplitStreamState> {
    let block_order = parse_list(
        next_line(lines, &format!("{prefix}_block_order"))?,
        &format!("{prefix}_block_order"),
    )?;
    let block_index = parse_number(
        next_line(lines, &format!("{prefix}_block_index"))?,
        &format!("{prefix}_block_index"),
    )?;
    let perm = parse_list(
        next_line(lines, &format!("{prefix}_perm"))?,
        &format!("{prefix}_perm"),
    )?;
    let perm_cursor = parse_number(
        next_line(lines, &format!("{prefix}_perm_cursor"))?,
        &format!("{prefix}_perm_cursor"),
    )?;
    let rng_text = parse_quoted(
        next_line(lines, &format!("{prefix}_rng"))?,
        &format!("{prefix}_rng"),
    )?;
    let rng = parse_rng(&rng_text)?;
    Ok(SplitStreamState {
        block_order,
        block_index,
        perm,
        perm_cursor,
        rng,
    })
}

fn next_line<'a>(lines: &mut impl Iterator<Item = &'a str>, key: &str) -> Result<&'a str> {
    let line = lines
        .next()
        .ok_or_else(|| Error::new(format!("Missing {key} in training state")))?;
    if !line.starts_with(key) {
        return Err(Error::new(format!("Missing {key} in training state")));
    }
    Ok(line[key.len()..].trim())
}

fn parse_quoted(value: &str, key: &str) -> Result<String> {
    let bytes = value.as_bytes();
    if bytes.len() < 2 || bytes[0] != b'"' || bytes[bytes.len() - 1] != b'"' {
        return Err(Error::new(format!("Invalid quoted value for {key}")));
    }
    let inner = &value[1..value.len() - 1];
    let mut output = String::with_capacity(inner.len());
    let mut escaped = false;
    for character in inner.chars() {
        if escaped {
            output.push(character);
            escaped = false;
        } else if character == '\\' {
            escaped = true;
        } else {
            output.push(character);
        }
    }
    Ok(output)
}

fn parse_number(value: &str, key: &str) -> Result<usize> {
    value
        .parse::<usize>()
        .map_err(|_| Error::new(format!("Invalid number for {key}: {value}")))
}

fn parse_hash(value: &str, key: &str) -> Result<[u8; 32]> {
    sha256::parse_hex(value).ok_or_else(|| Error::new(format!("Invalid SHA-256 for {key}")))
}

fn parse_rng(value: &str) -> Result<[u64; 4]> {
    let parts: Vec<&str> = value.split(',').collect();
    if parts.len() != 4 {
        return Err(Error::new("Invalid streaming generator state"));
    }
    let mut state = [0u64; 4];
    for (slot, part) in state.iter_mut().zip(parts) {
        *slot = part
            .parse::<u64>()
            .map_err(|_| Error::new("Invalid streaming generator state"))?;
    }
    if state.iter().all(|&word| word == 0) {
        return Err(Error::new("Invalid streaming generator state"));
    }
    Ok(state)
}

fn parse_list(value: &str, key: &str) -> Result<Vec<usize>> {
    let mut result = Vec::new();
    for item in value.split_whitespace() {
        result.push(
            item.parse::<usize>()
                .map_err(|_| Error::new(format!("Invalid index in {key}: {item}")))?,
        );
    }
    Ok(result)
}

fn quote(value: &str) -> String {
    let mut output = String::with_capacity(value.len() + 2);
    output.push('"');
    for character in value.chars() {
        if character == '"' || character == '\\' {
            output.push('\\');
        }
        output.push(character);
    }
    output.push('"');
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_state() -> TrainingState {
        TrainingState {
            corpus_path: "train.txt".to_string(),
            validation_corpus_path: "valid.txt".to_string(),
            tokenizer_path: "tokenizer.bpe".to_string(),
            epoch: 3,
            processed_tokens: 128,
            loaders: LoaderState::Memory(DataLoaderState {
                training_order: vec![1, 0],
                validation_order: vec![0],
                training_cursor: 1,
                validation_cursor: 0,
                generator_state: "1,2,3,4".to_string(),
            }),
        }
    }

    fn sample_streaming_state() -> TrainingState {
        TrainingState {
            corpus_path: "train.txt".to_string(),
            validation_corpus_path: "valid.txt".to_string(),
            tokenizer_path: "tokenizer.bpe".to_string(),
            epoch: 2,
            processed_tokens: 64,
            loaders: LoaderState::Streaming {
                identity: Box::new(CacheIdentity {
                    training_cache: "cache/train.mgptc".to_string(),
                    validation_cache: "cache/validation.mgptc".to_string(),
                    seq_len: 128,
                    block_size: 4096,
                    training_records: 10_000,
                    validation_records: 100,
                    training_source_sha256: [1u8; 32],
                    validation_source_sha256: [2u8; 32],
                    tokenizer_sha256: [3u8; 32],
                }),
                state: Box::new(StreamingState {
                    training: SplitStreamState {
                        block_order: vec![0, 1, 2],
                        block_index: 1,
                        perm: vec![5, 2, 0],
                        perm_cursor: 2,
                        rng: [7, 8, 9, 10],
                    },
                    validation: SplitStreamState {
                        block_order: vec![0],
                        block_index: 0,
                        perm: vec![],
                        perm_cursor: 0,
                        rng: [11, 12, 13, 14],
                    },
                }),
            },
        }
    }

    fn temp_path(label: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "mini_gpt_training_state_{}_{}.data",
            std::process::id(),
            label
        ))
    }

    #[test]
    fn version_three_roundtrips_memory_loader() {
        let path = temp_path("v3_memory");
        let expected = sample_state();
        save_training_state(&path, &expected).unwrap();
        let actual = load_training_state(&path).unwrap();
        assert_eq!(actual, expected);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn version_three_roundtrips_streaming_loader() {
        let path = temp_path("v3_streaming");
        let expected = sample_streaming_state();
        save_training_state(&path, &expected).unwrap();
        let actual = load_training_state(&path).unwrap();
        assert_eq!(actual, expected);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn version_two_remains_readable_as_memory_loader() {
        let path = temp_path("v2");
        let legacy = concat!(
            "MINI_GPT_TRAINING_STATE 2\n",
            "corpus \"train.txt\"\n",
            "validation_corpus \"valid.txt\"\n",
            "tokenizer \"tokenizer.bpe\"\n",
            "epoch 3\n",
            "processed_tokens 128\n",
            "generator \"1,2,3,4\"\n",
            "training_cursor 1\n",
            "validation_cursor 0\n",
            "training_order 1 0\n",
            "validation_order 0\n"
        );
        std::fs::write(&path, legacy).unwrap();
        let state = load_training_state(&path).unwrap();
        assert_eq!(state.corpus_path, "train.txt");
        assert_eq!(state.validation_corpus_path, "valid.txt");
        assert_eq!(state.epoch, 3);
        match state.loaders {
            LoaderState::Memory(data) => {
                assert_eq!(data.training_order, vec![1, 0]);
                assert_eq!(data.training_cursor, 1);
            }
            _ => panic!("v2 must load as memory loader"),
        }
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn version_one_remains_readable_as_legacy_single_corpus() {
        let path = temp_path("v1");
        let legacy = concat!(
            "MINI_GPT_TRAINING_STATE 1\n",
            "corpus \"legacy.txt\"\n",
            "tokenizer \"tokenizer.bpe\"\n",
            "epoch 2\n",
            "processed_tokens 64\n",
            "generator \"1,2,3,4\"\n",
            "training_cursor 1\n",
            "validation_cursor 0\n",
            "training_order 0 1\n",
            "validation_order 0\n"
        );
        std::fs::write(&path, legacy).unwrap();
        let state = load_training_state(&path).unwrap();
        assert_eq!(state.corpus_path, "legacy.txt");
        assert!(state.validation_corpus_path.is_empty());
        assert_eq!(state.epoch, 2);
        match state.loaders {
            LoaderState::Memory(_) => {}
            _ => panic!("v1 must load as memory loader"),
        }
        let _ = std::fs::remove_file(path);
    }
}
