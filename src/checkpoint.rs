//! Checkpoint transaccional de modelo, AdamW y estado del DataLoader.
//!
//! Los tres artefactos se escriben en un único fichero bundle con un solo
//! `rename` atómico. Los ficheros separados que espera el CLI se siguen
//! escribiendo como espejo de compatibilidad, pero la reanudación prefiere el
//! bundle: o contiene la generación completa anterior, o la nueva, nunca una
//! mezcla.

use crate::error::{Error, Result};
use crate::serialize::AtomicFile;
use crate::sha256::{self, Sha256};
use std::io::{Read, Write};
use std::path::Path;

const MAGIC: &[u8; 8] = b"MGPTCP01";
const VERSION: u32 = 1;
const SECTION_COUNT: usize = 3;
const HEADER_BYTES: usize = 8 + 4 + 4 + SECTION_COUNT * (8 + 32);

/// Bundle inmutable con las tres secciones de un checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckpointBundle {
    model: Vec<u8>,
    optimizer: Vec<u8>,
    state: Vec<u8>,
}

impl CheckpointBundle {
    pub fn new(model: Vec<u8>, optimizer: Vec<u8>, state: Vec<u8>) -> Self {
        Self {
            model,
            optimizer,
            state,
        }
    }

    pub fn model(&self) -> &[u8] {
        &self.model
    }

    pub fn optimizer(&self) -> &[u8] {
        &self.optimizer
    }

    pub fn state(&self) -> &[u8] {
        &self.state
    }

    /// Serializa cabecera + secciones en un único buffer.
    pub fn to_bytes(&self) -> Vec<u8> {
        let sections = [&self.model, &self.optimizer, &self.state];
        let payload_bytes: usize = sections.iter().map(|section| section.len()).sum();
        let mut output = Vec::with_capacity(HEADER_BYTES + payload_bytes);
        output.extend_from_slice(MAGIC);
        output.extend_from_slice(&VERSION.to_le_bytes());
        output.extend_from_slice(&0u32.to_le_bytes());
        for section in sections {
            output.extend_from_slice(&(section.len() as u64).to_le_bytes());
            output.extend_from_slice(&sha256::digest(section));
        }
        for section in sections {
            output.extend_from_slice(section);
        }
        output
    }

    /// Publica el bundle por streaming, sin construir una segunda copia
    /// contigua del checkpoint completo en RAM.
    pub fn save(&self, path: &Path) -> Result<()> {
        let sections = [&self.model, &self.optimizer, &self.state];
        if sections.iter().any(|section| section.is_empty()) {
            return Err(Error::new("Checkpoint bundle sections must not be empty"));
        }
        let mut header = Vec::with_capacity(HEADER_BYTES);
        header.extend_from_slice(MAGIC);
        header.extend_from_slice(&VERSION.to_le_bytes());
        header.extend_from_slice(&0u32.to_le_bytes());
        for section in sections {
            let length = u64::try_from(section.len())
                .map_err(|_| Error::new("Checkpoint section exceeds u64 range"))?;
            header.extend_from_slice(&length.to_le_bytes());
            header.extend_from_slice(&sha256::digest(section));
        }

        let mut atomic = AtomicFile::new(path)?;
        atomic.file_mut().write_all(&header).map_err(|error| {
            Error::new(format!("Cannot write checkpoint header: {error}"))
        })?;
        for section in sections {
            atomic.file_mut().write_all(section).map_err(|error| {
                Error::new(format!("Cannot write checkpoint section: {error}"))
            })?;
        }
        atomic.commit()
    }

    /// Carga las secciones una a una: evita mantener simultáneamente el fichero
    /// completo y las tres copias extraídas.
    pub fn load(path: &Path) -> Result<Self> {
        let mut file = std::fs::File::open(path)
            .map_err(|error| Error::new(format!("Cannot open {}: {error}", path.display())))?;
        let file_len = file.metadata()
            .map_err(|error| Error::new(format!("Cannot stat {}: {error}", path.display())))?
            .len();
        let mut header = [0u8; HEADER_BYTES];
        file.read_exact(&mut header)
            .map_err(|error| Error::new(format!("Checkpoint header is truncated: {error}")))?;
        let (lengths, checksums) = parse_header(&header)?;
        let payload_len = lengths.iter().try_fold(0u64, |total, length| {
            total.checked_add(*length as u64)
        }).ok_or_else(|| Error::new("Checkpoint bundle section sizes overflow"))?;
        let expected_len = (HEADER_BYTES as u64).checked_add(payload_len)
            .ok_or_else(|| Error::new("Checkpoint bundle total size overflows u64"))?;
        if file_len != expected_len {
            return Err(Error::new("Checkpoint bundle sizes do not match the file length"));
        }

        let mut sections: [Vec<u8>; SECTION_COUNT] = Default::default();
        for index in 0..SECTION_COUNT {
            if lengths[index] == 0 {
                return Err(Error::new("Checkpoint bundle contains an empty section"));
            }
            let mut section = vec![0u8; lengths[index]];
            file.read_exact(&mut section).map_err(|error| {
                Error::new(format!("Checkpoint section {index} is truncated: {error}"))
            })?;
            let mut hasher = Sha256::new();
            for chunk in section.chunks(64 * 1024) {
                hasher.update(chunk);
            }
            if hasher.finish() != checksums[index] {
                return Err(Error::new("Checkpoint bundle section checksum does not match"));
            }
            sections[index] = section;
        }
        let [model, optimizer, state] = sections;
        Ok(Self { model, optimizer, state })
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        if data.len() < HEADER_BYTES {
            return Err(Error::new("Checkpoint bundle is truncated"));
        }
        if &data[..MAGIC.len()] != MAGIC {
            return Err(Error::new("Invalid checkpoint bundle magic"));
        }
        let mut cursor = MAGIC.len();
        let version = read_u32(data, &mut cursor)?;
        if version != VERSION {
            return Err(Error::new(format!(
                "Unsupported checkpoint bundle version {version}"
            )));
        }
        let reserved = read_u32(data, &mut cursor)?;
        if reserved != 0 {
            return Err(Error::new("Invalid checkpoint bundle reserved field"));
        }
        let mut lengths = [0usize; SECTION_COUNT];
        let mut checksums = [[0u8; 32]; SECTION_COUNT];
        for index in 0..SECTION_COUNT {
            let length = read_u64(data, &mut cursor)?;
            let length = usize::try_from(length)
                .map_err(|_| Error::new("Checkpoint bundle section exceeds usize range"))?;
            lengths[index] = length;
            checksums[index].copy_from_slice(&data[cursor..cursor + 32]);
            cursor += 32;
        }
        let payload_bytes = lengths
            .iter()
            .try_fold(0usize, |total, &length| total.checked_add(length))
            .ok_or_else(|| Error::new("Checkpoint bundle section sizes overflow"))?;
        let expected_bytes = HEADER_BYTES
            .checked_add(payload_bytes)
            .ok_or_else(|| Error::new("Checkpoint bundle total size overflows usize"))?;
        if data.len() != expected_bytes {
            return Err(Error::new(
                "Checkpoint bundle sizes do not match the file length",
            ));
        }
        let mut sections: [Vec<u8>; SECTION_COUNT] = Default::default();
        for (index, section) in sections.iter_mut().enumerate() {
            let end = cursor + lengths[index];
            let payload = &data[cursor..end];
            if payload.is_empty() {
                return Err(Error::new("Checkpoint bundle contains an empty section"));
            }
            if sha256::digest(payload) != checksums[index] {
                return Err(Error::new(
                    "Checkpoint bundle section checksum does not match",
                ));
            }
            *section = payload.to_vec();
            cursor = end;
        }
        let [model, optimizer, state] = sections;
        Ok(Self {
            model,
            optimizer,
            state,
        })
    }
}

fn parse_header(header: &[u8; HEADER_BYTES]) -> Result<([usize; SECTION_COUNT], [[u8; 32]; SECTION_COUNT])> {
    if &header[..MAGIC.len()] != MAGIC {
        return Err(Error::new("Invalid checkpoint bundle magic"));
    }
    let mut cursor = MAGIC.len();
    let version = read_u32(header, &mut cursor)?;
    if version != VERSION {
        return Err(Error::new(format!("Unsupported checkpoint bundle version {version}")));
    }
    if read_u32(header, &mut cursor)? != 0 {
        return Err(Error::new("Invalid checkpoint bundle reserved field"));
    }
    let mut lengths = [0usize; SECTION_COUNT];
    let mut checksums = [[0u8; 32]; SECTION_COUNT];
    for index in 0..SECTION_COUNT {
        let length = read_u64(header, &mut cursor)?;
        lengths[index] = usize::try_from(length)
            .map_err(|_| Error::new("Checkpoint bundle section exceeds usize range"))?;
        let end = cursor.checked_add(32)
            .filter(|end| *end <= header.len())
            .ok_or_else(|| Error::new("Checkpoint header is truncated"))?;
        checksums[index].copy_from_slice(&header[cursor..end]);
        cursor = end;
    }
    Ok((lengths, checksums))
}

fn read_u32(data: &[u8], cursor: &mut usize) -> Result<u32> {
    let end = cursor
        .checked_add(4)
        .filter(|end| *end <= data.len())
        .ok_or_else(|| Error::new("Checkpoint bundle is truncated"))?;
    let mut bytes = [0u8; 4];
    bytes.copy_from_slice(&data[*cursor..end]);
    *cursor = end;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64(data: &[u8], cursor: &mut usize) -> Result<u64> {
    let end = cursor
        .checked_add(8)
        .filter(|end| *end <= data.len())
        .ok_or_else(|| Error::new("Checkpoint bundle is truncated"))?;
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&data[*cursor..end]);
    *cursor = end;
    Ok(u64::from_le_bytes(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bundle() -> CheckpointBundle {
        CheckpointBundle::new(vec![1, 2, 3], vec![4, 5], vec![6, 7, 8, 9])
    }

    #[test]
    fn bundle_roundtrips_all_sections() {
        let original = bundle();
        let encoded = original.to_bytes();
        let decoded = CheckpointBundle::from_bytes(&encoded).unwrap();
        assert_eq!(decoded, original);
        assert_eq!(decoded.model(), &[1, 2, 3]);
        assert_eq!(decoded.optimizer(), &[4, 5]);
        assert_eq!(decoded.state(), &[6, 7, 8, 9]);
    }

    #[test]
    fn streaming_save_matches_in_memory_encoding_and_loads() {
        let original = bundle();
        let path = std::env::temp_dir().join(format!(
            "mini_gpt_streaming_bundle_{}_{}.ckpt",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        original.save(&path).unwrap();
        let disk_bytes = std::fs::read(&path).unwrap();
        assert_eq!(disk_bytes, original.to_bytes());
        assert_eq!(CheckpointBundle::load(&path).unwrap(), original);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn failed_atomic_publish_preserves_existing_destination() {
        use std::io::Write;

        let root = std::env::temp_dir().join(format!(
            "mini_gpt_failed_publish_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&root).unwrap();

        // A non-empty directory at the destination makes rename fail after
        // the temporary checkpoint has been completely written and synced.
        let destination = root.join("checkpoint.ckpt");
        std::fs::create_dir(&destination).unwrap();
        let sentinel = destination.join("previous-generation");
        std::fs::write(&sentinel, b"previous-complete-generation").unwrap();

        let mut atomic = AtomicFile::new(&destination).unwrap();
        atomic
            .file_mut()
            .write_all(b"new-checkpoint-generation")
            .unwrap();
        assert!(atomic.commit().is_err());

        assert_eq!(
            std::fs::read(&sentinel).unwrap(),
            b"previous-complete-generation"
        );

        let file_name = destination.file_name().unwrap().to_string_lossy();
        let temporary_prefix = format!(".{file_name}.");
        let leftovers = std::fs::read_dir(&root)
            .unwrap()
            .filter_map(std::result::Result::ok)
            .filter(|entry| {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                name.starts_with(&temporary_prefix) && name.ends_with(".tmp")
            })
            .count();
        assert_eq!(leftovers, 0, "failed publish left a temporary file");

        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn bundle_save_rejects_empty_sections() {
        let empty = CheckpointBundle::new(Vec::new(), vec![1], vec![2]);
        let path = std::env::temp_dir().join(format!(
            "mini_gpt_empty_bundle_{}.ckpt",
            std::process::id()
        ));
        assert!(empty.save(&path).is_err());
        assert!(!path.exists());
    }

    #[test]
    fn bundle_rejects_truncated_or_extended_files() {
        let encoded = bundle().to_bytes();
        assert!(CheckpointBundle::from_bytes(&encoded[..encoded.len() - 1]).is_err());
        let mut extended = encoded.clone();
        extended.push(0);
        assert!(CheckpointBundle::from_bytes(&extended).is_err());
    }

    #[test]
    fn bundle_rejects_corrupted_payload() {
        let mut encoded = bundle().to_bytes();
        let last = encoded.len() - 1;
        encoded[last] ^= 0xff;
        assert!(CheckpointBundle::from_bytes(&encoded).is_err());
    }

    #[test]
    fn bundle_rejects_total_size_overflow() {
        let mut encoded = bundle().to_bytes();
        encoded[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(CheckpointBundle::from_bytes(&encoded).is_err());
    }

    #[test]
    fn bundle_rejects_invalid_header() {
        let mut encoded = bundle().to_bytes();
        encoded[0] ^= 0xff;
        assert!(CheckpointBundle::from_bytes(&encoded).is_err());

        let mut encoded = bundle().to_bytes();
        encoded[8..12].copy_from_slice(&99u32.to_le_bytes());
        assert!(CheckpointBundle::from_bytes(&encoded).is_err());
    }


    #[test]
    fn dropping_partial_atomic_write_preserves_previous_checkpoint() {
        use std::io::Write;

        let path = std::env::temp_dir().join(format!(
            "mini_gpt_interrupted_bundle_{}_{}.ckpt",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let previous = b"previous-complete-generation";
        std::fs::write(&path, previous).unwrap();

        {
            let mut atomic = AtomicFile::new(&path).unwrap();
            atomic.file_mut().write_all(b"partial-new-generation").unwrap();
            // Simulate an aborted save before the atomic rename.
        }

        assert_eq!(std::fs::read(&path).unwrap(), previous);
        let parent = path.parent().unwrap();
        let file_name = path.file_name().unwrap().to_string_lossy();
        let temporary_prefix = format!(".{file_name}.");
        let leftovers = std::fs::read_dir(parent)
            .unwrap()
            .filter_map(std::result::Result::ok)
            .filter(|entry| {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                name.starts_with(&temporary_prefix) && name.ends_with(".tmp")
            })
            .count();
        assert_eq!(leftovers, 0, "aborted atomic write left a temporary file");

        std::fs::remove_file(path).unwrap();
    }
}
