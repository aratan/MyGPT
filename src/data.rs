//! Corpus, UTF-8, separación train/validation y batches de secuencias.

use crate::error::{Error, Result};
use crate::rng::Rng;
use crate::sha256;
use crate::tokenizer::BpeTokenizer;
use std::collections::HashSet;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CorpusSplit {
    pub training: String,
    pub validation: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DataLoaderState {
    pub training_order: Vec<usize>,
    pub validation_order: Vec<usize>,
    pub training_cursor: usize,
    pub validation_cursor: usize,
    pub generator_state: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SequenceBatch {
    pub inputs: Vec<u32>,
    pub targets: Vec<u32>,
    pub mask: Vec<u8>,
    pub batch_size: usize,
    pub seq_len: usize,
    pub real_tokens: usize,
}

pub fn utf8_codepoint_count(text: &str) -> usize {
    text.chars().count()
}

/// Separa el corpus por puntos de código (no parte caracteres multibyte).
pub fn split_corpus_utf8(text: &str, validation_ratio: f64) -> Result<CorpusSplit> {
    if !validation_ratio.is_finite() || validation_ratio <= 0.0 || validation_ratio >= 1.0 {
        return Err(Error::new("Validation ratio must be between zero and one"));
    }
    let count = utf8_codepoint_count(text);
    let training_count = (count as f64 * (1.0 - validation_ratio)) as usize;
    if training_count == 0 || training_count == count {
        return Err(Error::new("Both corpus splits must be non-empty"));
    }
    let fallback_offset = text
        .char_indices()
        .nth(training_count)
        .map(|(offset, _)| offset)
        .unwrap_or(text.len());
    // Preferir un límite de línea para no partir una conversación entre
    // train y validation. Si el texto no tiene saltos de línea, se conserva
    // el corte por puntos de código.
    let mut byte_offset = text[fallback_offset..]
        .find('\n')
        .map(|offset| fallback_offset + offset + 1)
        .or_else(|| text[..fallback_offset].rfind('\n').map(|offset| offset + 1))
        .filter(|&offset| offset > 0 && offset < text.len())
        .unwrap_or(fallback_offset);
    // En corpus con etiquetas, cortar siempre al inicio de una conversación.
    if text.contains("<|user|>") {
        if let Some(relative) = text[byte_offset..].find("<|user|>") {
            byte_offset += relative;
        } else if let Some(previous) = text[..byte_offset].rfind("<|user|>") {
            byte_offset = previous;
        }
    }
    Ok(CorpusSplit {
        training: text[..byte_offset].to_string(),
        validation: text[byte_offset..].to_string(),
    })
}

/// Resultado de auditar y limpiar duplicados entre train y validation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LeakageReport {
    pub training_records: usize,
    pub training_unique_records: usize,
    pub validation_records: usize,
    pub validation_unique_records: usize,
    pub removed_validation_records: usize,
}

/// Deduplica líneas completas de un corpus antes de dividirlo en train y
/// validation. Devuelve el texto limpio y el número de líneas repetidas
/// eliminadas.
pub fn deduplicate_corpus_lines(text: &str) -> (String, usize) {
    let mut seen: HashSet<&str> = HashSet::new();
    let mut cleaned = String::with_capacity(text.len());
    let mut removed = 0usize;
    for line in text.lines() {
        let trimmed = line.trim();
        if !trimmed.is_empty() && !seen.insert(trimmed) {
            removed += 1;
            continue;
        }
        cleaned.push_str(line);
        cleaned.push('\n');
    }
    (cleaned, removed)
}

/// Elimina de validation las líneas idénticas (normalizadas por espacios
/// externos) que ya aparecen en train. Así una métrica de validación no se
/// infla por copias exactas del conjunto de entrenamiento.
pub fn remove_validation_leakage(
    training: &str,
    validation: &str,
) -> Result<(String, LeakageReport)> {
    let training_lines: Vec<&str> = training
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    let training_set: HashSet<&str> = training_lines.iter().copied().collect();
    let validation_lines: Vec<&str> = validation
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    let validation_unique: HashSet<&str> = validation_lines.iter().copied().collect();
    let mut cleaned = String::with_capacity(validation.len());
    let mut kept = 0usize;
    let mut removed = 0usize;
    for line in validation.lines() {
        let trimmed = line.trim();
        if !trimmed.is_empty() && training_set.contains(trimmed) {
            removed += 1;
            continue;
        }
        cleaned.push_str(line);
        cleaned.push('\n');
        if !trimmed.is_empty() {
            kept += 1;
        }
    }
    if kept == 0 {
        return Err(Error::new(
            "Validation queda vacío tras eliminar registros duplicados de train",
        ));
    }
    Ok((
        cleaned,
        LeakageReport {
            training_records: training_lines.len(),
            training_unique_records: training_set.len(),
            validation_records: validation_lines.len(),
            validation_unique_records: validation_unique.len(),
            removed_validation_records: removed,
        },
    ))
}

/// Rechaza que train y validation apunten al mismo archivo (incluidos symlinks).
/// Evita una fuga accidental del split oficial por reutilizar una única ruta.
pub fn ensure_distinct_corpora(training: &Path, validation: &Path) -> Result<()> {
    let training = std::fs::canonicalize(training).map_err(|error| {
        Error::new(format!("Cannot resolve training corpus path: {error}"))
    })?;
    let validation = std::fs::canonicalize(validation).map_err(|error| {
        Error::new(format!("Cannot resolve validation corpus path: {error}"))
    })?;
    if training == validation {
        return Err(Error::new(
            "Train y validation deben ser archivos distintos; se detectó la misma ruta",
        ));
    }

    // canonicalize resuelve symlinks, pero no identifica hardlinks. En Unix,
    // comparar dispositivo e inode detecta también dos nombres para el mismo
    // archivo físico. En otras plataformas se conserva la comprobación portable
    // de rutas canónicas anterior.
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;

        let training_metadata = std::fs::metadata(&training).map_err(|error| {
            Error::new(format!("Cannot inspect training corpus: {error}"))
        })?;
        let validation_metadata = std::fs::metadata(&validation).map_err(|error| {
            Error::new(format!("Cannot inspect validation corpus: {error}"))
        })?;

        if training_metadata.dev() == validation_metadata.dev()
            && training_metadata.ino() == validation_metadata.ino()
        {
            return Err(Error::new(
                "Train y validation no pueden ser hardlinks del mismo archivo físico",
            ));
        }
    }

    Ok(())
}

pub fn read_utf8_file(path: &Path) -> Result<String> {
    let bytes = std::fs::read(path)
        .map_err(|error| Error::new(format!("Cannot open corpus {}: {error}", path.display())))?;
    String::from_utf8(bytes)
        .map_err(|_| Error::new(format!("El corpus no es UTF-8 válido: {}", path.display())))
}

/// Muestra determinista de un corpus grande para entrenar BPE con RAM acotada.
///
/// Los bytes se toman en bloques equiespaciados, en orden, sin superar
/// `max_bytes` (salvo los bytes incompletos que se descartan en los bordes
/// UTF-8). La selección depende solo del tamaño del archivo y del presupuesto.
#[derive(Clone, Debug)]
pub struct SampledCorpus {
    pub text: String,
    pub source_bytes: u64,
    pub sample_bytes: usize,
    pub chunks: usize,
    pub chunk_bytes: usize,
    pub stride_bytes: u64,
    pub sha256: [u8; 32],
}

pub fn sample_corpus_utf8(path: &Path, max_bytes: usize) -> Result<SampledCorpus> {
    if max_bytes == 0 {
        return Err(Error::new("El presupuesto de muestra debe ser positivo"));
    }
    let mut file = std::fs::File::open(path)
        .map_err(|error| Error::new(format!("Cannot open corpus {}: {error}", path.display())))?;
    let source_bytes = file
        .metadata()
        .map_err(|error| Error::new(format!("Cannot inspect corpus {}: {error}", path.display())))?
        .len();
    let mut hasher = sha256::Sha256::new();
    let mut text = String::with_capacity(max_bytes.min(source_bytes as usize));

    if source_bytes <= max_bytes as u64 {
        let mut bytes = Vec::with_capacity(source_bytes as usize);
        file.read_to_end(&mut bytes)
            .map_err(|error| Error::new(format!("Cannot read corpus: {error}")))?;
        let decoded = String::from_utf8(bytes)
            .map_err(|_| Error::new(format!("El corpus no es UTF-8 válido: {}", path.display())))?;
        hasher.update(decoded.as_bytes());
        let sample_bytes = decoded.len();
        text.push_str(&decoded);
        return Ok(SampledCorpus {
            text,
            source_bytes,
            sample_bytes,
            chunks: 1,
            chunk_bytes: sample_bytes,
            stride_bytes: 0,
            sha256: hasher.finish(),
        });
    }

    let target_chunks = 64usize;
    let chunk_bytes = (max_bytes / target_chunks).max(1);
    let max_chunks = ((source_bytes as usize) / chunk_bytes.saturating_mul(2)).max(1);
    let chunks = target_chunks.min(max_chunks).max(1);
    let stride_bytes = if chunks > 1 {
        (source_bytes - chunk_bytes as u64) / (chunks as u64 - 1)
    } else {
        0
    };
    let mut buffer = vec![0u8; chunk_bytes];
    for index in 0..chunks {
        let offset = if chunks == 1 {
            0
        } else {
            (source_bytes - chunk_bytes as u64) * index as u64 / (chunks as u64 - 1)
        };
        file.seek(SeekFrom::Start(offset))
            .map_err(|error| Error::new(format!("Cannot seek corpus: {error}")))?;
        let mut filled = 0usize;
        while filled < buffer.len() {
            let read = file
                .read(&mut buffer[filled..])
                .map_err(|error| Error::new(format!("Cannot read corpus: {error}")))?;
            if read == 0 {
                break;
            }
            filled += read;
        }
        let window = &buffer[..filled];
        let start = window
            .iter()
            .position(|byte| byte & 0xC0 != 0x80)
            .unwrap_or(window.len());
        let fragment = match std::str::from_utf8(&window[start..]) {
            Ok(fragment) => fragment,
            Err(error) if start + error.valid_up_to() + 3 >= window.len() => {
                // Solo se descarta un carácter UTF-8 incompleto al final del bloque.
                std::str::from_utf8(&window[start..start + error.valid_up_to()]).unwrap_or("")
            }
            Err(_) => {
                return Err(Error::new(format!(
                    "El corpus no es UTF-8 válido: {}",
                    path.display()
                )))
            }
        };
        if !fragment.is_empty() {
            hasher.update(fragment.as_bytes());
            text.push_str(fragment);
        }
    }
    Ok(SampledCorpus {
        sample_bytes: text.len(),
        text,
        source_bytes,
        chunks,
        chunk_bytes,
        stride_bytes,
        sha256: hasher.finish(),
    })
}

/// Muestra determinista de un flujo UTF-8 reabrible, como texto proyectado
/// desde JSONL. La primera pasada cuenta los bytes normalizados; la segunda
/// extrae ventanas equiespaciadas sin materializar el corpus completo.
pub fn sample_utf8_reader<F, R>(
    mut open_reader: F,
    source_bytes: u64,
    max_bytes: usize,
    source_label: &str,
) -> Result<SampledCorpus>
where
    F: FnMut() -> std::io::Result<R>,
    R: Read,
{
    if max_bytes == 0 {
        return Err(Error::new("El presupuesto de muestra debe ser positivo"));
    }

    let mut counter = open_reader()
        .map_err(|error| Error::new(format!("Cannot open {source_label}: {error}")))?;
    let mut projected_bytes = 0u64;
    let mut discard = [0u8; 64 * 1024];
    loop {
        let read = counter
            .read(&mut discard)
            .map_err(|error| Error::new(format!("Cannot read {source_label}: {error}")))?;
        if read == 0 {
            break;
        }
        projected_bytes = projected_bytes.saturating_add(read as u64);
    }

    let mut hasher = sha256::Sha256::new();
    let mut text = String::with_capacity(max_bytes.min(projected_bytes as usize));
    if projected_bytes <= max_bytes as u64 {
        let mut reader = open_reader()
            .map_err(|error| Error::new(format!("Cannot reopen {source_label}: {error}")))?;
        let mut bytes = Vec::with_capacity(projected_bytes as usize);
        reader
            .read_to_end(&mut bytes)
            .map_err(|error| Error::new(format!("Cannot read {source_label}: {error}")))?;
        let decoded = String::from_utf8(bytes)
            .map_err(|_| Error::new(format!("El flujo no es UTF-8 válido: {source_label}")))?;
        hasher.update(decoded.as_bytes());
        let sample_bytes = decoded.len();
        text.push_str(&decoded);
        return Ok(SampledCorpus {
            text,
            source_bytes,
            sample_bytes,
            chunks: 1,
            chunk_bytes: sample_bytes,
            stride_bytes: 0,
            sha256: hasher.finish(),
        });
    }

    let target_chunks = 64usize;
    let chunk_bytes = (max_bytes / target_chunks).max(1);
    let projected_len = usize::try_from(projected_bytes).unwrap_or(usize::MAX);
    let max_chunks = (projected_len / chunk_bytes.saturating_mul(2)).max(1);
    let chunks = target_chunks.min(max_chunks).max(1);
    let stride_bytes = if chunks > 1 {
        (projected_bytes - chunk_bytes as u64) / (chunks as u64 - 1)
    } else {
        0
    };

    let mut reader = open_reader()
        .map_err(|error| Error::new(format!("Cannot reopen {source_label}: {error}")))?;
    let mut position = 0u64;
    let mut buffer = vec![0u8; chunk_bytes];
    for index in 0..chunks {
        let offset = if chunks == 1 {
            0
        } else {
            (projected_bytes - chunk_bytes as u64) * index as u64 / (chunks as u64 - 1)
        };
        while position < offset {
            let remaining = (offset - position).min(discard.len() as u64) as usize;
            let read = reader
                .read(&mut discard[..remaining])
                .map_err(|error| Error::new(format!("Cannot seek {source_label}: {error}")))?;
            if read == 0 {
                break;
            }
            position += read as u64;
        }

        let mut filled = 0usize;
        while filled < buffer.len() {
            let read = reader
                .read(&mut buffer[filled..])
                .map_err(|error| Error::new(format!("Cannot read {source_label}: {error}")))?;
            if read == 0 {
                break;
            }
            filled += read;
            position += read as u64;
        }

        let window = &buffer[..filled];
        let start = window
            .iter()
            .position(|byte| byte & 0xC0 != 0x80)
            .unwrap_or(window.len());
        let fragment = match std::str::from_utf8(&window[start..]) {
            Ok(fragment) => fragment,
            Err(error) if start + error.valid_up_to() + 3 >= window.len() => {
                std::str::from_utf8(&window[start..start + error.valid_up_to()]).unwrap_or("")
            }
            Err(_) => {
                return Err(Error::new(format!(
                    "El flujo no es UTF-8 válido: {source_label}"
                )))
            }
        };
        if !fragment.is_empty() {
            hasher.update(fragment.as_bytes());
            text.push_str(fragment);
        }
    }

    Ok(SampledCorpus {
        sample_bytes: text.len(),
        text,
        source_bytes,
        chunks,
        chunk_bytes,
        stride_bytes,
        sha256: hasher.finish(),
    })
}


#[derive(Clone, Copy, Debug)]
struct Sequence {
    offset: usize,
    length: usize,
}

#[derive(Clone, Debug)]
pub struct TextDataLoader {
    seq_len: usize,
    batch_size: usize,
    training_tokens: Vec<u32>,
    validation_tokens: Vec<u32>,
    training_sequences: Vec<Sequence>,
    validation_sequences: Vec<Sequence>,
    training_order: Vec<usize>,
    validation_order: Vec<usize>,
    training_cursor: usize,
    validation_cursor: usize,
    training_dropped_tokens: usize,
    validation_dropped_tokens: usize,
    shuffle_training: bool,
    rng: Rng,
}

impl TextDataLoader {
    pub fn new(
        tokenizer: &BpeTokenizer,
        training_text: &str,
        validation_text: &str,
        seq_len: usize,
        batch_size: usize,
        seed: u32,
        shuffle_training: bool,
    ) -> Result<Self> {
        if seq_len == 0 || batch_size == 0 {
            return Err(Error::new(
                "Sequence and batch sizes must be greater than zero",
            ));
        }
        let training_tokens = tokenizer.encode(training_text.as_bytes());
        let validation_tokens = tokenizer.encode(validation_text.as_bytes());
        let (training_sequences, training_dropped_tokens) =
            make_sequences(&training_tokens, seq_len);
        let (validation_sequences, validation_dropped_tokens) =
            make_sequences(&validation_tokens, seq_len);
        let training_order = (0..training_sequences.len()).collect();
        let validation_order = (0..validation_sequences.len()).collect();
        let mut loader = Self {
            seq_len,
            batch_size,
            training_tokens,
            validation_tokens,
            training_sequences,
            validation_sequences,
            training_order,
            validation_order,
            training_cursor: 0,
            validation_cursor: 0,
            training_dropped_tokens,
            validation_dropped_tokens,
            shuffle_training,
            rng: Rng::new(seed),
        };
        loader.reset_epoch();
        loader.reset_validation();
        Ok(loader)
    }

    pub fn reset_epoch(&mut self) {
        self.training_cursor = 0;
        if self.shuffle_training {
            shuffle(&mut self.training_order, &mut self.rng);
        }
    }

    pub fn reset_validation(&mut self) {
        self.validation_cursor = 0;
    }

    pub fn next_batch(&mut self) -> Option<SequenceBatch> {
        make_batch(
            &self.training_sequences,
            &self.training_tokens,
            &self.training_order,
            &mut self.training_cursor,
            self.seq_len,
            self.batch_size,
        )
    }

    pub fn next_validation_batch(&mut self) -> Option<SequenceBatch> {
        make_batch(
            &self.validation_sequences,
            &self.validation_tokens,
            &self.validation_order,
            &mut self.validation_cursor,
            self.seq_len,
            self.batch_size,
        )
    }

    pub fn state(&self) -> DataLoaderState {
        let state = self.rng.state();
        DataLoaderState {
            training_order: self.training_order.clone(),
            validation_order: self.validation_order.clone(),
            training_cursor: self.training_cursor,
            validation_cursor: self.validation_cursor,
            generator_state: format!("{},{},{},{}", state[0], state[1], state[2], state[3]),
        }
    }

    pub fn restore_state(&mut self, state: &DataLoaderState) -> Result<()> {
        let valid_order = |order: &[usize], expected: usize| {
            if order.len() != expected {
                return false;
            }
            let mut seen = vec![false; expected];
            for &index in order {
                if index >= expected || seen[index] {
                    return false;
                }
                seen[index] = true;
            }
            true
        };
        if !valid_order(&state.training_order, self.training_sequences.len())
            || !valid_order(&state.validation_order, self.validation_sequences.len())
            || state.training_cursor > self.training_order.len()
            || state.validation_cursor > self.validation_order.len()
        {
            return Err(Error::new(
                "DataLoader state is incompatible with the current dataset",
            ));
        }

        let parts: Vec<&str> = state.generator_state.split(',').collect();
        if parts.len() != 4 {
            return Err(Error::new("Invalid DataLoader generator state"));
        }
        let mut rng_state = [0u64; 4];
        for (slot, part) in rng_state.iter_mut().zip(parts) {
            *slot = part
                .parse::<u64>()
                .map_err(|_| Error::new("Invalid DataLoader generator state"))?;
        }
        if rng_state.iter().all(|&word| word == 0) {
            return Err(Error::new("Invalid DataLoader generator state"));
        }
        self.rng.restore_state(rng_state);
        self.training_order = state.training_order.clone();
        self.validation_order = state.validation_order.clone();
        self.training_cursor = state.training_cursor;
        self.validation_cursor = state.validation_cursor;
        Ok(())
    }

    pub fn training_sample_count(&self) -> usize {
        self.training_sequences.len()
    }

    pub fn validation_sample_count(&self) -> usize {
        self.validation_sequences.len()
    }

    pub fn training_token_count(&self) -> usize {
        self.training_tokens.len()
    }

    pub fn validation_token_count(&self) -> usize {
        self.validation_tokens.len()
    }

    pub fn training_dropped_tokens(&self) -> usize {
        self.training_dropped_tokens
    }

    pub fn validation_dropped_tokens(&self) -> usize {
        self.validation_dropped_tokens
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn batch_size(&self) -> usize {
        self.batch_size
    }
}

fn make_sequences(tokens: &[u32], seq_len: usize) -> (Vec<Sequence>, usize) {
    let starts: Vec<usize> = tokens
        .iter()
        .enumerate()
        .filter_map(|(index, &token)| (token == crate::tokenizer::USER_ID).then_some(index))
        .collect();
    if !starts.is_empty() {
        // Cada conversación empieza en la posición 0 para que el prompt de
        // inferencia quede alineado con las posiciones absolutas aprendidas.
        let mut sequences = Vec::new();
        let mut dropped_tokens = 0usize;
        for (index, &start) in starts.iter().enumerate() {
            let limit = starts.get(index + 1).copied().unwrap_or(tokens.len());
            let end = tokens[start..limit]
                .iter()
                .rposition(|&token| token == crate::tokenizer::EOT_ID)
                .map(|relative| start + relative + 1)
                .unwrap_or(limit);
            let mut offset = start;
            while offset + 1 < end {
                let length = seq_len.min(end - 1 - offset);
                sequences.push(Sequence { offset, length });
                offset += length;
            }
            dropped_tokens += limit.saturating_sub(end);
        }
        return (sequences, dropped_tokens);
    }
    let mut sequences = Vec::new();
    let mut dropped_tokens = 0usize;
    let mut offset = 0usize;
    while offset + 1 < tokens.len() {
        let length = seq_len.min(tokens.len() - 1 - offset);
        sequences.push(Sequence { offset, length });
        offset += length;
    }
    if sequences.is_empty() && tokens.len() == 1 {
        dropped_tokens = 1;
    }
    (sequences, dropped_tokens)
}

fn make_batch(
    sequences: &[Sequence],
    tokens: &[u32],
    order: &[usize],
    cursor: &mut usize,
    seq_len: usize,
    batch_size: usize,
) -> Option<SequenceBatch> {
    if *cursor >= order.len() {
        return None;
    }
    let batch_size = batch_size.min(order.len() - *cursor);
    let capacity = batch_size * seq_len;
    let mut batch = SequenceBatch {
        inputs: vec![0; capacity],
        targets: vec![0; capacity],
        mask: vec![0; capacity],
        batch_size,
        seq_len,
        real_tokens: 0,
    };

    for sample in 0..batch_size {
        let sequence = sequences[order[*cursor + sample]];
        for position in 0..sequence.length {
            let destination = sample * seq_len + position;
            batch.inputs[destination] = tokens[sequence.offset + position];
            batch.targets[destination] = tokens[sequence.offset + position + 1];
            batch.mask[destination] = 1;
        }
        batch.real_tokens += sequence.length;
    }
    *cursor += batch_size;
    Some(batch)
}

fn shuffle(values: &mut [usize], rng: &mut Rng) {
    for index in (1..values.len()).rev() {
        let other = rng.below(index + 1);
        values.swap(index, other);
    }
}
