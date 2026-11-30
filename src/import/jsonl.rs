//! Proyección segura de registros JSONL a texto UTF-8.
//!
//! El selector usa JSON Pointer (RFC 6901), por ejemplo `/text` o
//! `/message/content`. Se valida un objeto por línea, sin cargar el archivo
//! completo. Las líneas vacías y los campos ausentes o no textuales son errores.

use std::io;

use serde_json::Value;

pub const DEFAULT_TEXT_POINTER: &str = "/text";
pub const MAX_LINE_BYTES: usize = 8 * 1024 * 1024;
pub const READER_VERSION: &str = "serde-jsonl-v1";

#[derive(Clone, Debug)]
pub struct JsonlTextSelector {
    pointer: String,
    segments: Vec<String>,
}

impl JsonlTextSelector {
    pub fn new(pointer: impl Into<String>) -> io::Result<Self> {
        let pointer = pointer.into();
        let segments = parse_pointer(&pointer)?;
        Ok(Self { pointer, segments })
    }

    pub fn pointer(&self) -> &str {
        &self.pointer
    }

    /// Extrae el campo configurado de una única línea JSONL.
    pub fn extract(
        &self,
        line: &[u8],
        split: &str,
        line_number: usize,
        first_record: bool,
    ) -> io::Result<String> {
        let mut line = line;
        if first_record {
            line = line.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(line);
        }
        if line.last() == Some(&b'\r') {
            line = &line[..line.len() - 1];
        }
        std::str::from_utf8(line).map_err(|error| {
            record_error(
                split,
                &self.pointer,
                line_number,
                format!("UTF-8 inválido: {error}"),
            )
        })?;
        if line.iter().all(|byte| byte.is_ascii_whitespace()) {
            return Err(record_error(
                split,
                &self.pointer,
                line_number,
                "línea vacía; no se omiten registros",
            ));
        }

        std::str::from_utf8(line).map_err(|error| {
            record_error(
                split,
                &self.pointer,
                line_number,
                format!("UTF-8 inválido: {error}"),
            )
        })?;
        let value: Value = serde_json::from_slice(line).map_err(|error| {
            record_error(
                split,
                &self.pointer,
                line_number,
                format!("JSON inválido: {error}"),
            )
        })?;
        if !value.is_object() {
            return Err(record_error(
                split,
                &self.pointer,
                line_number,
                "cada registro debe ser un objeto JSON",
            ));
        }
        let selected = select_pointer(&value, &self.segments).ok_or_else(|| {
            record_error(
                split,
                &self.pointer,
                line_number,
                format!("no existe el campo seleccionado {}", self.pointer),
            )
        })?;
        selected.as_str().map(str::to_owned).ok_or_else(|| {
            record_error(
                split,
                &self.pointer,
                line_number,
                format!(
                    "el campo {} debe ser una cadena JSON, no {}",
                    self.pointer,
                    json_type(selected)
                ),
            )
        })
    }
}

fn record_error(
    split: &str,
    pointer: &str,
    line_number: usize,
    message: impl AsRef<str>,
) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!(
            "split '{split}', selector '{pointer}', línea {line_number}: {}",
            message.as_ref()
        ),
    )
}

fn parse_pointer(pointer: &str) -> io::Result<Vec<String>> {
    if pointer.is_empty() {
        return Ok(Vec::new());
    }
    if !pointer.starts_with('/') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "el selector JSONL debe ser un JSON Pointer RFC 6901 (p. ej. /text)",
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
                        ));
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

    #[test]
    fn extracts_simple_and_nested_json_pointers() {
        let simple = JsonlTextSelector::new("/text").unwrap();
        assert_eq!(simple.extract(br#"{"text":"hola"}"#, "train", 1, true).unwrap(), "hola");
        let nested = JsonlTextSelector::new("/message/content").unwrap();
        assert_eq!(
            nested.extract(br#"{"message":{"content":"hola"}}"#, "validation", 4, false).unwrap(),
            "hola"
        );
    }

    #[test]
    fn decodes_pointer_escapes_and_array_indices() {
        let selector = JsonlTextSelector::new("/items/0/a~1b~0c").unwrap();
        assert_eq!(
            selector.extract(br#"{"items":[{"a/b~c":"ok"}]}"#, "train", 1, true).unwrap(),
            "ok"
        );
    }

    #[test]
    fn rejects_invalid_json_utf8_blank_lines_missing_fields_and_wrong_types() {
        let selector = JsonlTextSelector::new("/text").unwrap();
        assert!(selector.extract(b"{invalid}", "train", 7, false).unwrap_err().to_string().contains("línea 7"));
        assert!(selector.extract(&[0xff], "train", 8, false).unwrap_err().to_string().contains("UTF-8 inválido"));
        assert!(selector.extract(b"  ", "train", 9, false).unwrap_err().to_string().contains("línea vacía"));
        assert!(selector.extract(br#"{"other":"x"}"#, "train", 10, false).unwrap_err().to_string().contains("no existe"));
        assert!(selector.extract(br#"{"text":42}"#, "train", 11, false).unwrap_err().to_string().contains("debe ser una cadena"));
        assert!(selector.extract(br#"[{"text":"no es objeto"}]"#, "train", 12, false).unwrap_err().to_string().contains("debe ser un objeto JSON"));
    }

    #[test]
    fn accepts_utf8_bom_only_at_the_first_record_and_crlf() {
        let selector = JsonlTextSelector::new("/text").unwrap();
        let mut line = vec![0xEF, 0xBB, 0xBF];
        line.extend_from_slice(br#"{ "text": "uno" }"#);
        line.push(b'\r');
        assert_eq!(selector.extract(&line, "train", 1, true).unwrap(), "uno");
        assert!(selector.extract(&line, "train", 2, false).is_err());
    }

    #[test]
    fn rejects_invalid_pointer_syntax() {
        assert!(JsonlTextSelector::new("text").is_err());
        assert!(JsonlTextSelector::new("/bad~2escape").is_err());
    }
}
