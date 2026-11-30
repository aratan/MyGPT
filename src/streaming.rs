//! Caché tokenizada por split y cargador por bloques con RAM acotada.
//!
//! Etapa B: `build_cache` codifica una fuente UTF-8 en streaming con
//! `BpeTokenizer::encode_reader` y publica atómicamente un archivo versionado
//! con registros fijos de `seq_len + 1` IDs u32 little-endian.
//!
//! Etapa C: `StreamingDataLoader` lee un bloque contiguo de registros a la vez,
//! lo baraja en memoria y construye `SequenceBatch` idénticos a
//! `TextDataLoader`. La RAM queda acotada por el bloque activo, no por el
//! corpus ni por el número total de secuencias.

use crate::data::{SequenceBatch, TextDataLoader};
use crate::error::{Error, Result};
use crate::rng::Rng;
use crate::serialize::AtomicFile;
use crate::sha256::{self, Sha256};
use crate::tokenizer::BpeTokenizer;
use crate::training_state::LoaderState;
use std::borrow::Cow;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const CACHE_MAGIC: &[u8; 8] = b"MGPTTC01";
pub const CACHE_VERSION: u32 = 1;
pub const CACHE_HEADER_SIZE: usize = 256;
pub const DEFAULT_BLOCK_SIZE: usize = 4096;

/// Cabecera autodescriptiva de una caché tokenizada.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheHeader {
    pub seq_len: usize,
    pub vocab_size: usize,
    pub record_count: usize,
    /// IDs codificados (incluye el token extra que se solapa entre registros).
    pub token_count: u64,
    /// Tokens descartados cuando el split no alcanza para una secuencia.
    pub dropped_tokens: usize,
    pub source_bytes: u64,
    pub source_sha256: [u8; 32],
    pub tokenizer_sha256: [u8; 32],
    pub payload_sha256: [u8; 32],
    /// Tokens válidos del último registro; 0 si todos los registros son plenos.
    pub tail_tokens: usize,
}

impl CacheHeader {
    pub fn record_bytes(&self) -> usize {
        (self.seq_len + 1) * 4
    }

    pub fn payload_bytes(&self) -> u64 {
        self.record_count as u64 * self.record_bytes() as u64
    }
}

/// Identidad suficiente para invalidar estados de entrenamiento.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheIdentity {
    pub training_cache: String,
    pub validation_cache: String,
    pub seq_len: usize,
    pub block_size: usize,
    pub training_records: usize,
    pub validation_records: usize,
    pub training_source_sha256: [u8; 32],
    pub validation_source_sha256: [u8; 32],
    pub tokenizer_sha256: [u8; 32],
}

/// Estado reanudable de un split en modo streaming.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitStreamState {
    pub block_order: Vec<usize>,
    pub block_index: usize,
    pub perm: Vec<usize>,
    pub perm_cursor: usize,
    pub rng: [u64; 4],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamingState {
    pub training: SplitStreamState,
    pub validation: SplitStreamState,
}

/// Deriva el nombre de caché de la fuente, el tokenizador y la longitud de
/// secuencia. Mantener determinismo permite reutilizarla entre ejecuciones.
pub fn cache_file_name(
    label: &str,
    source_path: &Path,
    tokenizer_path: &Path,
    tokenizer: &BpeTokenizer,
    seq_len: usize,
) -> String {
    let canonical = std::fs::canonicalize(source_path)
        .unwrap_or_else(|_| source_path.to_path_buf())
        .to_string_lossy()
        .to_string();
    let canonical_tokenizer = std::fs::canonicalize(tokenizer_path)
        .unwrap_or_else(|_| tokenizer_path.to_path_buf())
        .to_string_lossy()
        .to_string();
    let mut hasher = Sha256::new();
    hasher.update(label.as_bytes());
    hasher.update(b"\0");
    hasher.update(canonical.as_bytes());
    hasher.update(b"\0");
    hasher.update(canonical_tokenizer.as_bytes());
    hasher.update(b"\0");
    hasher.update(&(seq_len as u64).to_le_bytes());
    hasher.update(&(tokenizer.vocab_size() as u64).to_le_bytes());
    let digest = hasher.finish_hex();
    format!("{label}-{}.mgptc", &digest[..16])
}

const SOURCE_CHUNK_BYTES: usize = 64 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SourceFormat {
    Text,
    Jsonl,
}

/// JSONL se reconoce por extensión (`.jsonl` o `.json`). El formato no cambia
/// la caché ni el cargador: solo cómo se extrae el texto de la fuente.
pub fn is_jsonl_source(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|extension| extension.to_str())
            .map(|extension| extension.to_ascii_lowercase())
            .as_deref(),
        Some("jsonl") | Some("json")
    )
}

fn source_format(path: &Path) -> SourceFormat {
    if is_jsonl_source(path) {
        SourceFormat::Jsonl
    } else {
        SourceFormat::Text
    }
}

/// Stream de entrada que calcula SHA-256 y valida UTF-8 de forma incremental.
///
/// El hash y el contador de bytes se calculan siempre sobre los bytes crudos de
/// la fuente, de modo que una caché JSONL se invalida igual que una de texto.
/// Para JSONL, el flujo emitido al tokenizador son los valores `text` de cada
/// registro, separados por un salto de línea.
struct SourceReader<'a> {
    file: File,
    hasher: Sha256,
    bytes: u64,
    utf8_carry: Vec<u8>,
    progress: &'a mut dyn FnMut(u64),
    next_progress: u64,
    format: SourceFormat,
    raw: Vec<u8>,
    line: Vec<u8>,
    line_number: usize,
    output: Vec<u8>,
    output_cursor: usize,
    finished: bool,
}

impl<'a> SourceReader<'a> {
    fn new(file: File, progress: &'a mut dyn FnMut(u64), format: SourceFormat) -> Self {
        Self {
            file,
            hasher: Sha256::new(),
            bytes: 0,
            utf8_carry: Vec::with_capacity(4),
            progress,
            next_progress: 64 * 1024 * 1024,
            format,
            raw: vec![0u8; SOURCE_CHUNK_BYTES],
            line: Vec::new(),
            line_number: 0,
            output: Vec::new(),
            output_cursor: 0,
            finished: false,
        }
    }

    fn digest(&self) -> [u8; 32] {
        self.hasher.clone().finish()
    }

    fn validate_pending(&mut self, count: usize) -> std::io::Result<()> {
        let mut combined = Vec::with_capacity(self.utf8_carry.len() + count);
        combined.extend_from_slice(&self.utf8_carry);
        combined.extend_from_slice(&self.raw[..count]);
        match std::str::from_utf8(&combined) {
            Ok(_) => self.utf8_carry.clear(),
            Err(error) if error.error_len().is_none() => {
                let valid = error.valid_up_to();
                self.utf8_carry.clear();
                self.utf8_carry.extend_from_slice(&combined[valid..]);
            }
            Err(error) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("la fuente no es UTF-8 válido en el byte {error}"),
                ))
            }
        }
        Ok(())
    }

    /// Lee el siguiente fragmento de la fuente y lo traduce al flujo de texto.
    fn fill(&mut self) -> std::io::Result<bool> {
        let count = {
            let Self { file, raw, .. } = self;
            file.read(raw)?
        };
        if count == 0 {
            self.finished = true;
            if !self.utf8_carry.is_empty() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "la fuente termina con una secuencia UTF-8 incompleta",
                ));
            }
            if self.format == SourceFormat::Jsonl && !self.line.is_empty() {
                let line: Vec<u8> = std::mem::take(&mut self.line);
                self.push_jsonl_line(&line)?;
            }
            return Ok(false);
        }
        self.validate_pending(count)?;
        self.hasher.update(&self.raw[..count]);
        self.bytes += count as u64;
        if self.bytes >= self.next_progress {
            (self.progress)(self.bytes);
            self.next_progress += 64 * 1024 * 1024;
        }
        match self.format {
            SourceFormat::Text => self.output.extend_from_slice(&self.raw[..count]),
            SourceFormat::Jsonl => self.decode_jsonl_chunk(count)?,
        }
        Ok(true)
    }

    fn decode_jsonl_chunk(&mut self, count: usize) -> std::io::Result<()> {
        self.line.extend_from_slice(&self.raw[..count]);
        while let Some(offset) = self.line.iter().position(|&byte| byte == b'\n') {
            let text = decode_jsonl_record(&self.line[..offset], self.line_number + 1)?;
            self.line_number += 1;
            if let Some(text) = text {
                self.output.extend_from_slice(text.as_bytes());
                self.output.push(b'\n');
            }
            self.line.drain(..=offset);
        }
        Ok(())
    }

    fn push_jsonl_line(&mut self, line: &[u8]) -> std::io::Result<()> {
        let text = decode_jsonl_record(line, self.line_number + 1)?;
        self.line_number += 1;
        if let Some(text) = text {
            self.output.extend_from_slice(text.as_bytes());
            self.output.push(b'\n');
        }
        Ok(())
    }
}

impl Read for SourceReader<'_> {
    fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
        if output.is_empty() {
            return Ok(0);
        }
        loop {
            if self.output_cursor < self.output.len() {
                let available = self.output.len() - self.output_cursor;
                let count = available.min(output.len());
                output[..count]
                    .copy_from_slice(&self.output[self.output_cursor..self.output_cursor + count]);
                self.output_cursor += count;
                if self.output_cursor == self.output.len() {
                    self.output.clear();
                    self.output_cursor = 0;
                }
                return Ok(count);
            }
            if self.finished {
                return Ok(0);
            }
            self.fill()?;
        }
    }
}

const JSON_MAX_DEPTH: usize = 64;

/// Extrae el campo `text` de un registro JSONL. Las claves y valores
/// desconocidos se validan y se descartan; el registro debe ser un objeto JSON
/// con un único campo `text` de tipo cadena.
fn decode_jsonl_record(line: &[u8], line_number: usize) -> std::io::Result<Option<Cow<'_, str>>> {
    let line = line.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(line);
    let line = std::str::from_utf8(line).map_err(|error| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("JSONL línea {line_number}: no es UTF-8 válido ({error})"),
        )
    })?;
    if line.trim().is_empty() {
        return Ok(None);
    }
    jsonl_text_field(line).map(Some).map_err(|reason| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("JSONL línea {line_number}: {reason}"),
        )
    })
}

fn jsonl_text_field(line: &str) -> std::result::Result<Cow<'_, str>, String> {
    let mut parser = JsonParser {
        bytes: line.as_bytes(),
        pos: 0,
    };
    parser.skip_whitespace();
    if parser.peek() != Some(b'{') {
        return parser.error("se esperaba un objeto JSON");
    }
    parser.pos += 1;
    let mut text: Option<Cow<'_, str>> = None;
    parser.skip_whitespace();
    if parser.peek() == Some(b'}') {
        parser.pos += 1;
    } else {
        loop {
            let key = parser.parse_string()?;
            parser.skip_whitespace();
            if parser.peek() != Some(b':') {
                return parser.error("se esperaba ':' después de una clave");
            }
            parser.pos += 1;
            parser.skip_whitespace();
            if key == "text" {
                if text.is_some() {
                    return parser.error("el campo 'text' está duplicado");
                }
                if parser.peek() != Some(b'"') {
                    return parser.error("el campo 'text' debe ser una cadena");
                }
                text = Some(parser.parse_string()?);
            } else {
                parser.skip_value(0)?;
            }
            parser.skip_whitespace();
            match parser.peek() {
                Some(b',') => {
                    parser.pos += 1;
                    parser.skip_whitespace();
                }
                Some(b'}') => {
                    parser.pos += 1;
                    break;
                }
                _ => return parser.error("se esperaba ',' o '}' en el objeto"),
            }
        }
    }
    parser.skip_whitespace();
    if parser.pos != parser.bytes.len() {
        return parser.error("hay contenido después del objeto JSON");
    }
    text.ok_or_else(|| "falta el campo 'text'".to_string())
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn error<T>(&self, message: &str) -> std::result::Result<T, String> {
        Err(format!("{message} (columna {})", self.pos + 1))
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let byte = self.peek()?;
        self.pos += 1;
        Some(byte)
    }

    fn skip_whitespace(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.pos += 1;
        }
    }

    fn parse_string(&mut self) -> std::result::Result<Cow<'a, str>, String> {
        let bytes: &'a [u8] = self.bytes;
        self.skip_whitespace();
        if self.peek() != Some(b'"') {
            return self.error("se esperaba una cadena");
        }
        self.pos += 1;
        let start = self.pos;
        let mut segment = self.pos;
        let mut decoded: Option<Vec<u8>> = None;
        loop {
            let Some(byte) = self.peek() else {
                return self.error("cadena sin cerrar");
            };
            match byte {
                b'"' => {
                    let end = self.pos;
                    self.pos += 1;
                    if let Some(mut buffer) = decoded {
                        buffer.extend_from_slice(&bytes[segment..end]);
                        let value = String::from_utf8(buffer)
                            .map_err(|_| "la cadena no es UTF-8 válido".to_string())?;
                        return Ok(Cow::Owned(value));
                    }
                    let value = std::str::from_utf8(&bytes[start..end])
                        .map_err(|_| "la cadena no es UTF-8 válido".to_string())?;
                    return Ok(Cow::Borrowed(value));
                }
                b'\\' => {
                    let buffer = decoded.get_or_insert_with(Vec::new);
                    buffer.extend_from_slice(&bytes[segment..self.pos]);
                    self.pos += 1;
                    let escape = self.bump().ok_or_else(|| "escape incompleto".to_string())?;
                    let character = match escape {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => self.parse_unicode_escape()?,
                        _ => return self.error("escape desconocido"),
                    };
                    let mut utf8 = [0u8; 4];
                    buffer.extend_from_slice(character.encode_utf8(&mut utf8).as_bytes());
                    segment = self.pos;
                }
                byte if byte < 0x20 => {
                    return self.error("carácter de control sin escapar en la cadena")
                }
                _ => self.pos += 1,
            }
        }
    }

    fn parse_hex4(&mut self) -> std::result::Result<u32, String> {
        if self.pos + 4 > self.bytes.len() {
            return self.error("escape unicode incompleto");
        }
        let mut value = 0u32;
        for _ in 0..4 {
            let digit = (self.bytes[self.pos] as char)
                .to_digit(16)
                .ok_or_else(|| "escape unicode inválido".to_string())?;
            value = value * 16 + digit;
            self.pos += 1;
        }
        Ok(value)
    }

    fn parse_unicode_escape(&mut self) -> std::result::Result<char, String> {
        let first = self.parse_hex4()?;
        let code = if (0xD800..0xDC00).contains(&first) {
            if self.bytes.get(self.pos) != Some(&b'\\')
                || self.bytes.get(self.pos + 1) != Some(&b'u')
            {
                return self.error("sustituto alto sin pareja");
            }
            self.pos += 2;
            let second = self.parse_hex4()?;
            if !(0xDC00..0xE000).contains(&second) {
                return self.error("pareja de sustitutos inválida");
            }
            0x10000 + ((first - 0xD800) << 10) + (second - 0xDC00)
        } else if (0xDC00..0xE000).contains(&first) {
            return self.error("sustituto bajo sin pareja");
        } else {
            first
        };
        char::from_u32(code).ok_or_else(|| "código unicode inválido".to_string())
    }

    fn skip_value(&mut self, depth: usize) -> std::result::Result<(), String> {
        if depth > JSON_MAX_DEPTH {
            return self.error("anidamiento JSON demasiado profundo");
        }
        self.skip_whitespace();
        match self.peek() {
            Some(b'"') => {
                self.parse_string()?;
                Ok(())
            }
            Some(b'{') => {
                self.pos += 1;
                self.skip_whitespace();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.parse_string()?;
                    self.skip_whitespace();
                    if self.peek() != Some(b':') {
                        return self.error("se esperaba ':' en el objeto");
                    }
                    self.pos += 1;
                    self.skip_whitespace();
                    self.skip_value(depth + 1)?;
                    self.skip_whitespace();
                    match self.peek() {
                        Some(b',') => {
                            self.pos += 1;
                            self.skip_whitespace();
                        }
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return self.error("se esperaba ',' o '}' en el objeto"),
                    }
                }
            }
            Some(b'[') => {
                self.pos += 1;
                self.skip_whitespace();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value(depth + 1)?;
                    self.skip_whitespace();
                    match self.peek() {
                        Some(b',') => {
                            self.pos += 1;
                            self.skip_whitespace();
                        }
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return self.error("se esperaba ',' o ']' en el array"),
                    }
                }
            }
            Some(b't') => self.literal(b"true"),
            Some(b'f') => self.literal(b"false"),
            Some(b'n') => self.literal(b"null"),
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ => self.error("valor JSON inválido"),
        }
    }

    fn literal(&mut self, expected: &[u8]) -> std::result::Result<(), String> {
        if self.bytes.get(self.pos..self.pos + expected.len()) == Some(expected) {
            self.pos += expected.len();
            Ok(())
        } else {
            self.error("literal JSON inválido")
        }
    }

    fn number(&mut self) -> std::result::Result<(), String> {
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let digits_start = self.pos;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.pos == digits_start {
            return self.error("número JSON inválido");
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            let fraction_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == fraction_start {
                return self.error("número JSON inválido");
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exponent_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == exponent_start {
                return self.error("número JSON inválido");
            }
        }
        Ok(())
    }
}

/// Sink que convierte IDs little-endian en registros contiguos.
struct RecordSink<'a> {
    file: &'a mut File,
    seq_len: usize,
    record: Vec<u32>,
    filled: usize,
    pending: [u8; 4],
    pending_len: usize,
    record_count: usize,
    token_count: u64,
    hasher: Sha256,
    byte_buffer: Vec<u8>,
}

impl<'a> RecordSink<'a> {
    fn new(file: &'a mut File, seq_len: usize) -> Self {
        Self {
            file,
            seq_len,
            record: vec![0u32; seq_len + 1],
            filled: 0,
            pending: [0; 4],
            pending_len: 0,
            record_count: 0,
            token_count: 0,
            hasher: Sha256::new(),
            byte_buffer: Vec::new(),
        }
    }

    fn push_token(&mut self, token: u32) -> std::io::Result<()> {
        self.token_count += 1;
        self.record[self.filled] = token;
        self.filled += 1;
        if self.filled == self.seq_len + 1 {
            self.write_record(self.seq_len + 1)?;
            self.record[0] = self.record[self.seq_len];
            self.filled = 1;
        }
        Ok(())
    }

    fn write_record(&mut self, tokens: usize) -> std::io::Result<()> {
        self.byte_buffer.clear();
        self.byte_buffer.reserve((self.seq_len + 1) * 4);
        for index in 0..tokens {
            self.byte_buffer
                .extend_from_slice(&self.record[index].to_le_bytes());
        }
        for _ in tokens..self.seq_len + 1 {
            self.byte_buffer.extend_from_slice(&0u32.to_le_bytes());
        }
        self.hasher.update(&self.byte_buffer);
        self.file.write_all(&self.byte_buffer)?;
        self.record_count += 1;
        Ok(())
    }

    /// Cierra el último registro parcial. Devuelve (registros, tokens, tail).
    fn finish(mut self) -> std::io::Result<(usize, u64, usize, [u8; 32])> {
        let mut tail = 0;
        if self.token_count > 1 && self.filled > 1 {
            tail = self.filled;
            self.write_record(self.filled)?;
        }
        Ok((
            self.record_count,
            self.token_count,
            tail,
            self.hasher.clone().finish(),
        ))
    }
}

impl Write for RecordSink<'_> {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        for &byte in data {
            self.pending[self.pending_len] = byte;
            self.pending_len += 1;
            if self.pending_len == 4 {
                let token = u32::from_le_bytes(self.pending);
                self.push_token(token)?;
                self.pending_len = 0;
            }
        }
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.file.flush()
    }
}

/// Construye la caché tokenizada de un split y la publica atómicamente.
pub fn build_cache(
    source_path: &Path,
    tokenizer_path: &Path,
    tokenizer: &BpeTokenizer,
    seq_len: usize,
    cache_path: &Path,
    progress: &mut dyn FnMut(u64),
) -> Result<CacheHeader> {
    if seq_len == 0 {
        return Err(Error::new("seq_len debe ser mayor que cero"));
    }
    let file = File::open(source_path).map_err(|error| {
        Error::new(format!(
            "No se puede abrir el corpus {}: {error}",
            source_path.display()
        ))
    })?;
    let mut reader = SourceReader::new(file, progress, source_format(source_path));
    let mut atomic = AtomicFile::new(cache_path)?;
    let start = Instant::now();
    {
        let file = atomic.file_mut();
        file.seek(SeekFrom::Start(CACHE_HEADER_SIZE as u64))
            .map_err(|error| Error::new(format!("No se puede posicionar la caché: {error}")))?;
        let mut sink = RecordSink::new(file, seq_len);
        tokenizer
            .encode_reader(&mut reader, &mut sink)
            .map_err(|error| Error::new(format!("Fallo al codificar la caché: {error}")))?;
        let (record_count, token_count, tail_tokens, payload_sha256) = sink
            .finish()
            .map_err(|error| Error::new(format!("Fallo al escribir la caché: {error}")))?;
        let source_sha256 = reader.digest();
        let header = CacheHeader {
            seq_len,
            vocab_size: tokenizer.vocab_size(),
            record_count,
            token_count,
            dropped_tokens: if token_count == 1 { 1 } else { 0 },
            source_bytes: reader.bytes,
            source_sha256,
            tokenizer_sha256: sha256::file_digest(tokenizer_path)?,
            payload_sha256,
            tail_tokens,
        };
        write_header(atomic.file_mut(), &header)?;
        atomic.commit()?;
        println!(
            "Caché creada: {} ({} registros, {} tokens, {:.2} MiB, {:.1}s)",
            cache_path.display(),
            header.record_count,
            header.token_count,
            header.payload_bytes() as f64 / (1024.0 * 1024.0),
            start.elapsed().as_secs_f64()
        );
        Ok(header)
    }
}

fn write_header(file: &mut File, header: &CacheHeader) -> Result<()> {
    let mut bytes = [0u8; CACHE_HEADER_SIZE];
    bytes[0..8].copy_from_slice(CACHE_MAGIC);
    bytes[8..12].copy_from_slice(&CACHE_VERSION.to_le_bytes());
    bytes[12..16].copy_from_slice(&(header.seq_len as u32).to_le_bytes());
    bytes[16..20].copy_from_slice(&(header.vocab_size as u32).to_le_bytes());
    bytes[20..24].copy_from_slice(&(header.tail_tokens as u32).to_le_bytes());
    bytes[28..32].copy_from_slice(&(header.record_bytes() as u32).to_le_bytes());
    bytes[32..40].copy_from_slice(&(header.record_count as u64).to_le_bytes());
    bytes[40..48].copy_from_slice(&header.token_count.to_le_bytes());
    bytes[48..56].copy_from_slice(&(header.dropped_tokens as u64).to_le_bytes());
    bytes[56..64].copy_from_slice(&header.source_bytes.to_le_bytes());
    bytes[64..96].copy_from_slice(&header.source_sha256);
    bytes[96..128].copy_from_slice(&header.tokenizer_sha256);
    bytes[128..160].copy_from_slice(&header.payload_sha256);
    file.seek(SeekFrom::Start(0))
        .map_err(|error| Error::new(format!("No se puede escribir la cabecera: {error}")))?;
    file.write_all(&bytes)
        .map_err(|error| Error::new(format!("No se puede escribir la cabecera: {error}")))
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn read_u64(bytes: &[u8], offset: usize) -> u64 {
    let mut value = [0u8; 8];
    value.copy_from_slice(&bytes[offset..offset + 8]);
    u64::from_le_bytes(value)
}

fn read_hash(bytes: &[u8], offset: usize) -> [u8; 32] {
    let mut value = [0u8; 32];
    value.copy_from_slice(&bytes[offset..offset + 32]);
    value
}

/// Abre y valida una caché existente, incluido el checksum del payload.
pub fn open_cache(
    cache_path: &Path,
    tokenizer_path: &Path,
    tokenizer: &BpeTokenizer,
    seq_len: usize,
    verify_payload: bool,
) -> Result<(File, CacheHeader)> {
    let mut file = File::open(cache_path).map_err(|error| {
        Error::new(format!(
            "No se puede abrir la caché {}: {error}",
            cache_path.display()
        ))
    })?;
    let length = file
        .metadata()
        .map_err(|error| Error::new(format!("No se puede leer la caché: {error}")))?
        .len();
    if length < CACHE_HEADER_SIZE as u64 {
        return Err(Error::new("La caché está truncada: falta la cabecera"));
    }
    let mut header_bytes = [0u8; CACHE_HEADER_SIZE];
    file.read_exact(&mut header_bytes)
        .map_err(|error| Error::new(format!("No se puede leer la cabecera: {error}")))?;
    if &header_bytes[0..8] != CACHE_MAGIC {
        return Err(Error::new("La caché tiene un magic desconocido"));
    }
    if read_u32(&header_bytes, 8) != CACHE_VERSION {
        return Err(Error::new("La caché tiene una versión desconocida"));
    }
    let header = CacheHeader {
        seq_len: read_u32(&header_bytes, 12) as usize,
        vocab_size: read_u32(&header_bytes, 16) as usize,
        tail_tokens: read_u32(&header_bytes, 20) as usize,
        record_count: read_u64(&header_bytes, 32) as usize,
        token_count: read_u64(&header_bytes, 40),
        dropped_tokens: read_u64(&header_bytes, 48) as usize,
        source_bytes: read_u64(&header_bytes, 56),
        source_sha256: read_hash(&header_bytes, 64),
        tokenizer_sha256: read_hash(&header_bytes, 96),
        payload_sha256: read_hash(&header_bytes, 128),
    };
    if header.seq_len != seq_len {
        return Err(Error::new(format!(
            "La caché se construyó con seq_len {} y se pidió {seq_len}",
            header.seq_len
        )));
    }
    if header.vocab_size != tokenizer.vocab_size() {
        return Err(Error::new("El vocabulario de la caché no coincide"));
    }
    if read_u32(&header_bytes, 28) as usize != header.record_bytes() {
        return Err(Error::new("La caché declara un tamaño de registro inconsistente"));
    }
    if header.tail_tokens > header.seq_len + 1 {
        return Err(Error::new("La caché declara un tail inválido"));
    }
    let expected = CACHE_HEADER_SIZE as u64 + header.payload_bytes();
    if length != expected {
        return Err(Error::new(format!(
            "La caché tiene {length} bytes y se esperaban {expected}; puede estar truncada"
        )));
    }
    if header.tokenizer_sha256 != sha256::file_digest(tokenizer_path)? {
        return Err(Error::new(
            "La caché se construyó con otro tokenizador; reconstrúyela",
        ));
    }
    if verify_payload {
        file.seek(SeekFrom::Start(CACHE_HEADER_SIZE as u64))
            .map_err(|error| Error::new(format!("No se puede posicionar la caché: {error}")))?;
        let mut hasher = Sha256::new();
        let mut buffer = vec![0u8; 1024 * 1024];
        let mut remaining = header.payload_bytes();
        while remaining > 0 {
            let take = buffer.len().min(remaining as usize);
            file.read_exact(&mut buffer[..take])
                .map_err(|error| Error::new(format!("La caché está truncada: {error}")))?;
            hasher.update(&buffer[..take]);
            remaining -= take as u64;
        }
        if hasher.finish() != header.payload_sha256 {
            return Err(Error::new(
                "El checksum del payload no coincide; la caché está corrupta",
            ));
        }
    }
    Ok((file, header))
}

struct SplitStream {
    path: PathBuf,
    file: File,
    seq_len: usize,
    record_bytes: usize,
    record_count: usize,
    token_count: u64,
    dropped_tokens: usize,
    tail_tokens: usize,
    block_size: usize,
    block_count: usize,
    shuffle: bool,
    block_order: Vec<usize>,
    block_index: usize,
    buffer: Vec<u32>,
    buffer_records: usize,
    perm: Vec<usize>,
    perm_cursor: usize,
    rng: Rng,
    byte_buffer: Vec<u8>,
}

impl SplitStream {
    fn new(
        path: PathBuf,
        file: File,
        header: &CacheHeader,
        block_size: usize,
        seed: u32,
        shuffle: bool,
    ) -> Result<Self> {
        if header.seq_len == 0 {
            return Err(Error::new("La caché declara seq_len cero"));
        }
        let block_size = block_size.max(1);
        let block_count = if header.record_count == 0 {
            0
        } else {
            header.record_count.div_ceil(block_size)
        };
        let mut stream = Self {
            path,
            file,
            seq_len: header.seq_len,
            record_bytes: header.record_bytes(),
            record_count: header.record_count,
            token_count: header.token_count,
            dropped_tokens: header.dropped_tokens,
            tail_tokens: header.tail_tokens,
            block_size,
            block_count,
            shuffle,
            block_order: (0..block_count).collect(),
            block_index: 0,
            buffer: Vec::new(),
            buffer_records: 0,
            perm: Vec::new(),
            perm_cursor: 0,
            rng: Rng::new(seed),
            byte_buffer: Vec::new(),
        };
        stream.reset();
        Ok(stream)
    }

    fn reset(&mut self) {
        self.block_index = 0;
        self.perm.clear();
        self.perm_cursor = 0;
        self.buffer_records = 0;
        if self.shuffle {
            shuffle(&mut self.block_order, &mut self.rng);
        }
    }

    fn records_in_block(&self, block: usize) -> usize {
        let start = block * self.block_size;
        (self.record_count - start).min(self.block_size)
    }

    fn load_block(&mut self, block: usize) -> Result<()> {
        let records = self.records_in_block(block);
        let bytes = records * self.record_bytes;
        self.byte_buffer.resize(bytes, 0);
        self.file
            .seek(SeekFrom::Start(
                CACHE_HEADER_SIZE as u64
                    + block as u64 * self.block_size as u64 * self.record_bytes as u64,
            ))
            .map_err(|error| {
                Error::new(format!(
                    "No se puede posicionar {}: {error}",
                    self.path.display()
                ))
            })?;
        self.file.read_exact(&mut self.byte_buffer).map_err(|error| {
            Error::new(format!(
                "No se puede leer el bloque {block} de {}: {error}",
                self.path.display()
            ))
        })?;
        self.buffer.resize(records * (self.seq_len + 1), 0);
        for (index, chunk) in self.byte_buffer.chunks_exact(4).enumerate() {
            self.buffer[index] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        self.buffer_records = records;
        Ok(())
    }

    /// Devuelve (slot en el buffer, longitud de secuencia) del siguiente
    /// registro, cargando bloques adicionales cuando hace falta.
    fn next_record(&mut self) -> Result<Option<(usize, usize)>> {
        loop {
            if self.perm_cursor < self.perm.len() {
                let slot = self.perm[self.perm_cursor];
                self.perm_cursor += 1;
                let record_index = self.block_order[self.block_index - 1] * self.block_size + slot;
                let length = if record_index + 1 == self.record_count && self.tail_tokens > 0 {
                    self.tail_tokens - 1
                } else {
                    self.seq_len
                };
                return Ok(Some((slot, length)));
            }
            if self.block_index >= self.block_count {
                return Ok(None);
            }
            let block = self.block_order[self.block_index];
            self.load_block(block)?;
            self.block_index += 1;
            self.perm = (0..self.buffer_records).collect();
            if self.shuffle {
                shuffle(&mut self.perm, &mut self.rng);
            }
            self.perm_cursor = 0;
        }
    }

    fn next_batch(&mut self, batch_size: usize) -> Result<Option<SequenceBatch>> {
        if self.perm_cursor >= self.perm.len() && self.block_index >= self.block_count {
            return Ok(None);
        }
        let mut batch = SequenceBatch {
            inputs: vec![0; batch_size * self.seq_len],
            targets: vec![0; batch_size * self.seq_len],
            mask: vec![0; batch_size * self.seq_len],
            batch_size: 0,
            seq_len: self.seq_len,
            real_tokens: 0,
        };
        while batch.batch_size < batch_size {
            let Some((slot, length)) = self.next_record()? else {
                break;
            };
            let base = slot * (self.seq_len + 1);
            let destination_row = batch.batch_size * self.seq_len;
            for position in 0..length {
                batch.inputs[destination_row + position] = self.buffer[base + position];
                batch.targets[destination_row + position] = self.buffer[base + position + 1];
                batch.mask[destination_row + position] = 1;
            }
            batch.real_tokens += length;
            batch.batch_size += 1;
        }
        if batch.batch_size == 0 {
            Ok(None)
        } else {
            let used = batch.batch_size * self.seq_len;
            batch.inputs.truncate(used);
            batch.targets.truncate(used);
            batch.mask.truncate(used);
            Ok(Some(batch))
        }
    }

    fn state(&self) -> SplitStreamState {
        SplitStreamState {
            block_order: self.block_order.clone(),
            block_index: self.block_index,
            perm: self.perm.clone(),
            perm_cursor: self.perm_cursor,
            rng: self.rng.state(),
        }
    }

    fn restore(&mut self, state: &SplitStreamState) -> Result<()> {
        if state.block_order.len() != self.block_count
            || !is_permutation(&state.block_order, self.block_count)
            || state.block_index > self.block_count
            || state.perm_cursor > state.perm.len()
            || state.rng.iter().all(|&word| word == 0)
        {
            return Err(Error::new(
                "El estado streaming no es compatible con esta caché",
            ));
        }
        self.block_order = state.block_order.clone();
        self.block_index = state.block_index;
        self.perm = state.perm.clone();
        self.perm_cursor = state.perm_cursor;
        self.buffer_records = 0;
        self.rng.restore_state(state.rng);
        // `block_index` apunta al siguiente bloque a cargar, así que el bloque
        // activo de una permutación pendiente es `block_index - 1`. Si la
        // permutación está vacía, se cargará de forma perezosa con el RNG
        // restaurado al pedir el siguiente registro.
        if !self.perm.is_empty() {
            if self.block_index == 0 {
                return Err(Error::new(
                    "El estado streaming tiene una permutación sin bloque activo",
                ));
            }
            let block = self.block_order[self.block_index - 1];
            self.load_block(block)?;
            if !is_permutation(&self.perm, self.buffer_records) {
                return Err(Error::new(
                    "La permutación guardada no coincide con el bloque activo",
                ));
            }
        }
        Ok(())
    }
}

fn is_permutation(values: &[usize], expected: usize) -> bool {
    if values.len() != expected {
        return false;
    }
    let mut seen = vec![false; expected];
    for &value in values {
        if value >= expected || seen[value] {
            return false;
        }
        seen[value] = true;
    }
    true
}

fn shuffle(values: &mut [usize], rng: &mut Rng) {
    for index in (1..values.len()).rev() {
        let other = rng.below(index + 1);
        values.swap(index, other);
    }
}

/// Cargador de disco con acceso por bloques y RAM acotada.
pub struct StreamingDataLoader {
    seq_len: usize,
    batch_size: usize,
    training: SplitStream,
    validation: SplitStream,
    identity: CacheIdentity,
}

impl StreamingDataLoader {
    /// Abre las cachés de train/validation o las construye si faltan, están
    /// corruptas o fueron creadas con otro tokenizador/seq_len.
    pub fn open_or_build(
        cache_dir: &Path,
        training_source: &Path,
        validation_source: &Path,
        tokenizer_path: &Path,
        tokenizer: &BpeTokenizer,
        seq_len: usize,
        batch_size: usize,
        block_size: usize,
        seed: u32,
    ) -> Result<Self> {
        if seq_len == 0 || batch_size == 0 || block_size == 0 {
            return Err(Error::new(
                "seq_len, batch_size y block_size deben ser mayores que cero",
            ));
        }
        std::fs::create_dir_all(cache_dir).map_err(|error| {
            Error::new(format!(
                "No se puede crear el directorio de caché {}: {error}",
                cache_dir.display()
            ))
        })?;
        let tokenizer_sha256 = sha256::file_digest(tokenizer_path)?;
        let (training_path, training_header) = Self::prepare(
            cache_dir,
            "train",
            training_source,
            tokenizer_path,
            tokenizer,
            seq_len,
        )?;
        let (validation_path, validation_header) = Self::prepare(
            cache_dir,
            "validation",
            validation_source,
            tokenizer_path,
            tokenizer,
            seq_len,
        )?;
        let training_file = File::open(&training_path)
            .map_err(|error| Error::new(format!("No se puede abrir la caché: {error}")))?;
        let validation_file = File::open(&validation_path)
            .map_err(|error| Error::new(format!("No se puede abrir la caché: {error}")))?;
        let training = SplitStream::new(
            training_path.clone(),
            training_file,
            &training_header,
            block_size,
            seed,
            true,
        )?;
        let validation = SplitStream::new(
            validation_path.clone(),
            validation_file,
            &validation_header,
            block_size,
            seed ^ 0x5EED_5EED,
            false,
        )?;
        let identity = CacheIdentity {
            training_cache: training_path.to_string_lossy().to_string(),
            validation_cache: validation_path.to_string_lossy().to_string(),
            seq_len,
            block_size,
            training_records: training_header.record_count,
            validation_records: validation_header.record_count,
            training_source_sha256: training_header.source_sha256,
            validation_source_sha256: validation_header.source_sha256,
            tokenizer_sha256,
        };
        println!(
            "Cargador streaming: {} registros train + {} validation; bloque de {} registros (~{:.2} MiB)",
            training_header.record_count,
            validation_header.record_count,
            identity.block_size,
            (identity.block_size * (seq_len + 1) * 4) as f64 / (1024.0 * 1024.0)
        );
        Ok(Self {
            seq_len,
            batch_size,
            training,
            validation,
            identity,
        })
    }

    fn prepare(
        cache_dir: &Path,
        label: &str,
        source: &Path,
        tokenizer_path: &Path,
        tokenizer: &BpeTokenizer,
        seq_len: usize,
    ) -> Result<(PathBuf, CacheHeader)> {
        let name = cache_file_name(label, source, tokenizer_path, tokenizer, seq_len);
        let cache_path = cache_dir.join(name);
        if cache_path.exists() {
            match open_cache(&cache_path, tokenizer_path, tokenizer, seq_len, true) {
                Ok((_, header)) => {
                    let source_bytes = std::fs::metadata(source)
                        .map_err(|error| {
                            Error::new(format!(
                                "No se puede inspeccionar el corpus {}: {error}",
                                source.display()
                            ))
                        })?
                        .len();
                    // El nombre de caché depende de la ruta, no del contenido.
                    // Comparar también el fingerprint real evita reutilizar datos
                    // obsoletos cuando el corpus cambia conservando ruta y tamaño.
                    let source_matches = header.source_bytes == source_bytes
                        && header.source_sha256 == sha256::file_digest(source)?;
                    if source_matches {
                        println!(
                            "Caché reutilizada: {} ({} registros)",
                            cache_path.display(),
                            header.record_count
                        );
                        return Ok((cache_path, header));
                    }
                    println!(
                        "Caché obsoleta: el contenido de {} ha cambiado; se reconstruye",
                        source.display()
                    );
                }
                Err(error) => {
                    println!(
                        "Caché no reutilizable ({}); se reconstruye: {}",
                        error,
                        cache_path.display()
                    );
                }
            }
        }
        let mut last_report = 0u64;
        let mut progress = |bytes: u64| {
            if bytes >= last_report + 64 * 1024 * 1024 {
                last_report = bytes;
                println!("  codificados {:.1} MiB", bytes as f64 / (1024.0 * 1024.0));
            }
        };
        let header = build_cache(
            source,
            tokenizer_path,
            tokenizer,
            seq_len,
            &cache_path,
            &mut progress,
        )?;
        Ok((cache_path, header))
    }

    pub fn cache_identity(&self) -> &CacheIdentity {
        &self.identity
    }

    pub fn next_batch(&mut self) -> Result<Option<SequenceBatch>> {
        self.training.next_batch(self.batch_size)
    }

    pub fn next_validation_batch(&mut self) -> Result<Option<SequenceBatch>> {
        self.validation.next_batch(self.batch_size)
    }

    pub fn reset_epoch(&mut self) {
        self.training.reset();
    }

    pub fn reset_validation(&mut self) {
        self.validation.reset();
    }

    pub fn state(&self) -> StreamingState {
        StreamingState {
            training: self.training.state(),
            validation: self.validation.state(),
        }
    }

    pub fn restore_state(&mut self, state: &StreamingState) -> Result<()> {
        self.training.restore(&state.training)?;
        self.validation.restore(&state.validation)
    }

    pub fn training_sample_count(&self) -> usize {
        self.training.record_count
    }

    pub fn validation_sample_count(&self) -> usize {
        self.validation.record_count
    }

    pub fn training_token_count(&self) -> usize {
        self.training.token_count.min(usize::MAX as u64) as usize
    }

    pub fn validation_token_count(&self) -> usize {
        self.validation.token_count.min(usize::MAX as u64) as usize
    }

    pub fn training_dropped_tokens(&self) -> usize {
        self.training.dropped_tokens
    }

    pub fn validation_dropped_tokens(&self) -> usize {
        self.validation.dropped_tokens
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// Bytes del bloque activo por split (sin contar la permutación).
    pub fn block_buffer_bytes(&self) -> usize {
        2 * self.identity.block_size * (self.seq_len + 1) * 4
    }
}

/// Cargador unificado: memoria (legacy) o streaming desde caché en disco.
pub enum SequenceLoader {
    Memory(TextDataLoader),
    Streaming(StreamingDataLoader),
}

impl SequenceLoader {
    pub fn next_batch(&mut self) -> Result<Option<SequenceBatch>> {
        match self {
            Self::Memory(loader) => Ok(loader.next_batch()),
            Self::Streaming(loader) => loader.next_batch(),
        }
    }

    pub fn next_validation_batch(&mut self) -> Result<Option<SequenceBatch>> {
        match self {
            Self::Memory(loader) => Ok(loader.next_validation_batch()),
            Self::Streaming(loader) => loader.next_validation_batch(),
        }
    }

    pub fn reset_epoch(&mut self) {
        match self {
            Self::Memory(loader) => loader.reset_epoch(),
            Self::Streaming(loader) => loader.reset_epoch(),
        }
    }

    pub fn reset_validation(&mut self) {
        match self {
            Self::Memory(loader) => loader.reset_validation(),
            Self::Streaming(loader) => loader.reset_validation(),
        }
    }

    pub fn training_sample_count(&self) -> usize {
        match self {
            Self::Memory(loader) => loader.training_sample_count(),
            Self::Streaming(loader) => loader.training_sample_count(),
        }
    }

    pub fn validation_sample_count(&self) -> usize {
        match self {
            Self::Memory(loader) => loader.validation_sample_count(),
            Self::Streaming(loader) => loader.validation_sample_count(),
        }
    }

    pub fn training_token_count(&self) -> usize {
        match self {
            Self::Memory(loader) => loader.training_token_count(),
            Self::Streaming(loader) => loader.training_token_count(),
        }
    }

    pub fn validation_token_count(&self) -> usize {
        match self {
            Self::Memory(loader) => loader.validation_token_count(),
            Self::Streaming(loader) => loader.validation_token_count(),
        }
    }

    pub fn training_dropped_tokens(&self) -> usize {
        match self {
            Self::Memory(loader) => loader.training_dropped_tokens(),
            Self::Streaming(loader) => loader.training_dropped_tokens(),
        }
    }

    pub fn validation_dropped_tokens(&self) -> usize {
        match self {
            Self::Memory(loader) => loader.validation_dropped_tokens(),
            Self::Streaming(loader) => loader.validation_dropped_tokens(),
        }
    }

    pub fn state(&self) -> LoaderState {
        match self {
            Self::Memory(loader) => LoaderState::Memory(loader.state()),
            Self::Streaming(loader) => LoaderState::Streaming {
                identity: Box::new(loader.cache_identity().clone()),
                state: Box::new(loader.state()),
            },
        }
    }

    pub fn restore_state(&mut self, state: &LoaderState) -> Result<()> {
        match (self, state) {
            (Self::Memory(loader), LoaderState::Memory(state)) => loader.restore_state(state),
            (
                Self::Streaming(loader),
                LoaderState::Streaming {
                    identity,
                    state,
                },
            ) => {
                if **identity != *loader.cache_identity() {
                    return Err(Error::new(
                        "La identidad de la caché no coincide con el estado guardado",
                    ));
                }
                loader.restore_state(state)
            }
            _ => Err(Error::new(
                "El estado de datos guardado usa otro tipo de cargador",
            )),
        }
    }
}
