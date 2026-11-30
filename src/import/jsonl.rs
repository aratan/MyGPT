//! Lector JSON Lines incremental que proyecta un campo de texto a bytes UTF-8.
//!
//! El selector usa JSON Pointer (RFC 6901): por ejemplo `/text` o
//! `/message/content`. Cada registro produce el texto seleccionado seguido
//! de un único byte LF, también el último. Las líneas vacías y los registros
//! inválidos son errores; nunca se descartan silenciosamente.
//!
//! La memoria de trabajo queda limitada a una línea (máximo 8 MiB por defecto)
//! y al texto del campo seleccionado. La huella de los bytes de origen se
//! incorpora en la capa de caché, no aquí.

use std::io::{self, BufRead, Read};

use serde_json::Value;

/// Límite defensivo por registro JSONL (sin contar el LF delimitador).
pub const DEFAULT_MAX_LINE_BYTES: usize = 8 * 1024 * 1024;

pub struct JsonlTextReader<R> {
    reader: R,
    selector: Vec<String>,
    selector_display: String,
    split: String,
    line_number: u64,
    line: Vec<u8>,
    output: Vec<u8>,
    output_offset: usize,
    eof: bool,
    max_line_bytes: usize,
}

impl<R: BufRead> JsonlTextReader<R> {
    /// Crea un lector para un split y un JSON Pointer, por ejemplo `/text`.
    pub fn new(
        reader: R,
        split: impl Into<String>,
        selector: impl Into<String>,
    ) -> io::Result<Self> {
        Self::with_max_line_bytes(
            reader,
            split,
            selector,
            DEFAULT_MAX_LINE_BYTES,
        )
    }

    /// Variante configurable del límite, útil también para fixtures pequeños.
    pub fn with_max_line_bytes(
        reader: R,
        split: impl Into<String>,
        selector: impl Into<String>,
        max_line_bytes: usize,
    ) -> io::Result<Self> {
        let selector_display = selector.into();
        let selector = parse_pointer(&selector_display)?;
        if max_line_bytes == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "max_line_bytes debe ser mayor que cero",
            ));
        }
        Ok(Self {
            reader,
            selector,
            selector_display,
            split: split.into(),
            line_number: 0,
            line: Vec::with_capacity(8 * 1024),
            output: Vec::new(),
            output_offset: 0,
            eof: false,
            max_line_bytes,
        })
    }

    fn next_record(&mut self) -> io::Result<bool> {
        if self.eof {
            return Ok(false);
        }
        self.line.clear();
        let mut terminated = false;
        let current_line = self.line_number + 1;

        loop {
            let mut consumed = 0usize;
            let mut has_newline = false;
            let mut reached_eof = false;
            let mut too_long = false;
            {
                let available = self.reader.fill_buf()?;
                if available.is_empty() {
                    reached_eof = true;
                } else {
                    let newline = available.iter().position(|byte| *byte == b'\\n');
                    let take = newline.unwrap_or(available.len());
                    too_long = self.line.len().saturating_add(take) > self.max_line_bytes;
                    if !too_long {
                        self.line.extend_from_slice(&available[..take]);
                    }
                    consumed = take + usize::from(newline.is_some());
                    has_newline = newline.is_some();
                }
            }

            if too_long {
                return Err(self.record_error_at(
                    current_line,
                    io::ErrorKind::InvalidData,
                    format!(
                        "el registro supera el límite de {} bytes",
                        self.max_line_bytes
                    ),
                ));
            }
            if reached_eof {
                self.eof = true;
                break;
            }
            self.reader.consume(consumed);
            if has_newline {
                terminated = true;
                break;
            }
        }

        if self.line.is_empty() {
            if terminated {
                self.line_number += 1;
                return Err(self.record_error(
                    io::ErrorKind::InvalidData,
                    "línea JSONL vacía; no se omiten registros",
                ));
            }
            return Ok(false);
        }

        self.line_number += 1;
        if self.line.last() == Some(&b'\r') {
            self.line.pop();
        }
        if self.line.is_empty() {
            return Err(self.record_error(
                io::ErrorKind::InvalidData,
                "línea JSONL vacía; no se omiten registros",
            ));
        }

        let value: Value = serde_json::from_slice(&self.line).map_err(|error| {
            self.record_error(
                io::ErrorKind::InvalidData,
                format!("JSON inválido: {error}"),
            )
        })?;

        let selected = select_pointer(&value, &self.selector).ok_or_else(|| {
            self.record_error(
                io::ErrorKind::InvalidData,
                format!("no existe el campo seleccionado {}", self.selector_display),
            )
        })?;

        let text = selected.as_str().ok_or_else(|| {
            self.record_error(
                io::ErrorKind::InvalidData,
                format!(
                    "el campo {} debe ser una cadena JSON, no {}",
                    self.selector_display,
                    json_type(selected)
                ),
            )
        })?;

        self.output.clear();
        self.output.extend_from_slice(text.as_bytes());
        self.output.push(b'\n');
        self.output_offset = 0;
        Ok(true)
    }

    fn record_error(&self, kind: io::ErrorKind, message: impl AsRef<str>) -> io::Error {
        self.record_error_at(self.line_number.max(1), kind, message)
    }

    fn record_error_at(
        &self,
        line_number: u64,
        kind: io::ErrorKind,
        message: impl AsRef<str>,
    ) -> io::Error {
        io::Error::new(
            kind,
            format!(
                "split '{}', selector '{}', línea {}: {}",
                self.split,
                self.selector_display,
                line_number,
                message.as_ref()
            ),
        )
    }
}

impl<R: BufRead> Read for JsonlTextReader<R> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        if output.is_empty() {
            return Ok(0);
        }

        loop {
            if self.output_offset < self.output.len() {
                let available = &self.output[self.output_offset..];
                let count = available.len().min(output.len());
                output[..count].copy_from_slice(&available[..count]);
                self.output_offset += count;
                return Ok(count);
            }

            if !self.next_record()? {
                return Ok(0);
            }
        }
    }
}

fn parse_pointer(pointer: &str) -> io::Result<Vec<String>> {
    if pointer.is_empty() {
        return Ok(Vec::new());
    }
    if !pointer.starts_with('/') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "el selector debe ser un JSON Pointer RFC 6901 (p. ej. /text)",
        ));
    }

    pointer[1..]
        .split('/')
        .map(|segment| {
            let mut decoded = String::with_capacity(segment.len());
            let mut chars = segment.chars();
            while let Some(character) = chars.next() {
                if character != '~' {
                    decoded.push(character);
                    continue;
                }
                match chars.next() {
                    Some('0') => decoded.push('~'),
                    Some('1') => decoded.push('/'),
                    _ => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "escape '~' inválido en JSON Pointer",
                        ))
                    }
                }
            }
            Ok(decoded)
        })
        .collect()
}

fn select_pointer<'a>(value: &'a Value, segments: &[String]) -> Option<&'a Value> {
    segments.iter().try_fold(value, |current, segment| match current {
        Value::Object(object) => object.get(segment),
        Value::Array(array) => {
            if segment == "-" || (segment.len() > 1 && segment.starts_with('0')) {
                return None;
            }
            segment.parse::<usize>().ok().and_then(|index| array.get(index))
        }
        _ => None,
    })
}

fn json_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "booleano",
        Value::Number(_) => "número",
        Value::String(_) => "cadena",
        Value::Array(_) => "array",
        Value::Object(_) => "objeto",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn reader(input: &[u8], pointer: &str) -> JsonlTextReader<Cursor<&[u8]>> {
        JsonlTextReader::new(Cursor::new(input), "train", pointer).unwrap()
    }

    #[test]
    fn projects_nested_text_and_separates_records_with_lf() {
        let input = br#"{"message":{"content":"uno"}}
{"message":{"content":"dos"}}"#;
        let mut reader = reader(input, "/message/content");
        let mut output = String::new();
        reader.read_to_string(&mut output).unwrap();
        assert_eq!(output, "uno\ndos\n");
    }

    #[test]
    fn supports_array_indices_and_pointer_escaping() {
        let input = br#"{"items":[{"a/b~c":"valor"}]}"#;
        let mut reader = reader(input, "/items/0/a~1b~0c");
        let mut output = String::new();
        reader.read_to_string(&mut output).unwrap();
        assert_eq!(output, "valor\n");
    }

    #[test]
    fn accepts_crlf_and_final_line_without_newline() {
        let input = b"{\"text\":\"uno\"}\r\n{\"text\":\"dos\"}";
        let mut reader = reader(input, "/text");
        let mut output = String::new();
        reader.read_to_string(&mut output).unwrap();
        assert_eq!(output, "uno\ndos\n");
    }

    #[test]
    fn rejects_blank_lines_instead_of_skipping_records() {
        let input = b"{\"text\":\"uno\"}\n\n";
        let mut reader = reader(input, "/text");
        let mut output = Vec::new();
        let error = reader.read_to_end(&mut output).unwrap_err();
        assert!(error.to_string().contains("train"));
        assert!(error.to_string().contains("línea 2"));
    }

    #[test]
    fn reports_invalid_json_and_line_number() {
        let input = b"{\"text\":\"uno\"}\n{no-json}\n";
        let mut reader = reader(input, "/text");
        let mut output = Vec::new();
        let error = reader.read_to_end(&mut output).unwrap_err();
        assert!(error.to_string().contains("línea 2"));
        assert!(error.to_string().contains("JSON inválido"));
    }

    #[test]
    fn rejects_missing_or_non_string_selected_fields() {
        for input in [br#"{"other":"x"}"#.as_slice(), br#"{"text":42}"#.as_slice()] {
            let mut reader = reader(input, "/text");
            let mut output = Vec::new();
            assert_eq!(
                reader.read_to_end(&mut output).unwrap_err().kind(),
                io::ErrorKind::InvalidData
            );
        }
    }

    #[test]
    fn rejects_invalid_utf8_and_oversized_lines() {
        let mut invalid_utf8 = br#"{"text":""}"#.to_vec();
        invalid_utf8.insert(9, 0xff);
        let mut reader = reader(&invalid_utf8, "/text");
        let mut output = Vec::new();
        assert_eq!(
            reader.read_to_end(&mut output).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );

        let mut reader = JsonlTextReader::with_max_line_bytes(
            Cursor::new(br#"{"text":"long"}"#.as_slice()),
            "validation",
            "/text",
            4,
        )
        .unwrap();
        assert_eq!(
            reader.read_to_end(&mut output).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn rejects_invalid_json_pointer_at_construction() {
        assert!(JsonlTextReader::new(Cursor::new(b"{}"), "train", "text").is_err());
        assert!(JsonlTextReader::new(Cursor::new(b"{}"), "train", "/bad~2escape").is_err());
    }
}
