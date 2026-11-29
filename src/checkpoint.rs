//! Checkpoint transaccional de modelo, AdamW y estado del DataLoader.
//!
//! Los tres artefactos se escriben en un único fichero bundle con un solo
//! `rename` atómico. Los ficheros separados que espera el CLI se siguen
//! escribiendo como espejo de compatibilidad, pero la reanudación prefiere el
//! bundle: o contiene la generación completa anterior, o la nueva, nunca una
//! mezcla.

use crate::error::{Error, Result};
use crate::serialize::write_bytes_atomic;
use crate::sha256;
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

    /// Publica el bundle con un `rename` atómico y `fsync` previo.
    pub fn save(&self, path: &Path) -> Result<()> {
        write_bytes_atomic(path, &self.to_bytes())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let data = std::fs::read(path)
            .map_err(|error| Error::new(format!("Cannot open {}: {error}", path.display())))?;
        Self::from_bytes(&data)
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
}
