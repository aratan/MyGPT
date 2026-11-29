//! Transaction marker for a consistent set of checkpoint files.
//!
//! The manifest is the commit point: readers must only load files referenced
//! by a valid manifest. File digests use FNV-1a 64-bit for accidental-corruption
//! detection; this is deliberately not a cryptographic authenticity mechanism.
//! Callers must write each generation's model/optimizer/data files before
//! publishing the manifest, and must never overwrite files from a committed
//! generation.

use crate::error::{Error, Result};
use crate::serialize::write_atomic;
use std::fs;
use std::path::{Component, Path, PathBuf};

const MAGIC: &str = "MINI_GPT_CHECKPOINT_BUNDLE 1";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BundleEntry {
    pub role: String,
    pub file_name: String,
    pub size: u64,
    pub digest: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckpointBundle {
    pub generation: u64,
    pub entries: Vec<BundleEntry>,
}

impl CheckpointBundle {
    /// Build a manifest from already-written generation files and atomically
    /// publish it. The manifest path is the sole commit point.
    pub fn publish(manifest: &Path, generation: u64, files: &[(&str, &Path)]) -> Result<Self> {
        if files.is_empty() {
            return Err(Error::new("A checkpoint bundle must contain files"));
        }
        let mut entries = Vec::with_capacity(files.len());
        let mut seen_roles = std::collections::HashSet::new();
        let mut seen_files = std::collections::HashSet::new();
        for (role, path) in files {
            validate_atom(role)?;
            if !seen_roles.insert(*role) {
                return Err(Error::new("Duplicate checkpoint component role"));
            }
            let manifest_parent = manifest.parent().unwrap_or_else(|| Path::new("."));
            let manifest_parent = fs::canonicalize(manifest_parent).map_err(|e| {
                Error::new(format!("Cannot resolve checkpoint directory: {e}"))
            })?;
            let canonical_file = fs::canonicalize(path).map_err(|e| {
                Error::new(format!("Cannot resolve checkpoint component {}: {e}", path.display()))
            })?;
            if canonical_file.parent() != Some(manifest_parent.as_path()) {
                return Err(Error::new(
                    "Checkpoint components must be regular files beside the manifest",
                ));
            }
            let name = canonical_file.file_name()
                .ok_or_else(|| Error::new("Checkpoint file must have a file name"))?
                .to_string_lossy().to_string();
            validate_atom(&name)?;
            if !seen_files.insert(name.clone()) {
                return Err(Error::new("Duplicate checkpoint component file"));
            }
            let bytes = fs::read(path).map_err(|e| Error::new(format!(
                "Cannot read checkpoint component {}: {e}", path.display()
            )))?;
            entries.push(BundleEntry {
                role: (*role).to_string(),
                file_name: name,
                size: bytes.len() as u64,
                digest: fnv1a64(&bytes),
            });
        }
        let bundle = Self { generation, entries };
        let mut text = format!("{MAGIC}\ngeneration {}\n", bundle.generation);
        for entry in &bundle.entries {
            text.push_str(&format!(
                "file {} {} {} {:016x}\n",
                entry.role, entry.file_name, entry.size, entry.digest
            ));
        }
        write_atomic(manifest, text.as_bytes())?;
        Ok(bundle)
    }

    /// Read and validate all referenced files before exposing any paths.
    pub fn load(manifest: &Path) -> Result<(Self, Vec<PathBuf>)> {
        let text = fs::read_to_string(manifest)
            .map_err(|e| Error::new(format!("Cannot read checkpoint manifest: {e}")))?;
        let mut lines = text.lines();
        if lines.next() != Some(MAGIC) {
            return Err(Error::new("Invalid checkpoint bundle header"));
        }
        let generation_line = lines.next().ok_or_else(|| Error::new("Missing generation"))?;
        let generation = generation_line.strip_prefix("generation ")
            .ok_or_else(|| Error::new("Invalid generation field"))?
            .parse::<u64>().map_err(|_| Error::new("Invalid generation number"))?;

        let parent = manifest.parent().unwrap_or_else(|| Path::new("."));
        let mut entries = Vec::new();
        let mut paths = Vec::new();
        let mut seen_roles = std::collections::HashSet::new();
        let mut seen_files = std::collections::HashSet::new();
        for line in lines {
            let fields: Vec<&str> = line.split_whitespace().collect();
            if fields.len() != 5 || fields[0] != "file" {
                return Err(Error::new("Invalid checkpoint file entry"));
            }
            validate_atom(fields[1])?;
            validate_atom(fields[2])?;
            if !seen_roles.insert(fields[1]) || !seen_files.insert(fields[2]) {
                return Err(Error::new("Duplicate checkpoint manifest entry"));
            }
            let size = fields[3].parse::<u64>()
                .map_err(|_| Error::new("Invalid checkpoint file size"))?;
            let digest = u64::from_str_radix(fields[4], 16)
                .map_err(|_| Error::new("Invalid checkpoint digest"))?;
            let path = parent.join(fields[2]);
            let bytes = fs::read(&path).map_err(|e| Error::new(format!(
                "Missing checkpoint component {}: {e}", path.display()
            )))?;
            if bytes.len() as u64 != size || fnv1a64(&bytes) != digest {
                return Err(Error::new(format!(
                    "Checkpoint component failed integrity check: {}", path.display()
                )));
            }
            entries.push(BundleEntry {
                role: fields[1].to_string(),
                file_name: fields[2].to_string(),
                size,
                digest,
            });
            paths.push(path);
        }
        if entries.is_empty() {
            return Err(Error::new("Checkpoint bundle contains no files"));
        }
        Ok((Self { generation, entries }, paths))
    }
}

fn validate_atom(value: &str) -> Result<()> {
    let path = Path::new(value);
    if value.is_empty()
        || value.chars().any(char::is_whitespace)
        || value.contains('\\')
        || value.contains('\\\\')
        || path.components().count() != 1
        || !matches!(path.components().next(), Some(Component::Normal(_)))
    {
        return Err(Error::new("Invalid checkpoint manifest atom"));
    }
    Ok(())
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(label: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "mini_gpt_bundle_{}_{}", std::process::id(), label
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn publishes_and_validates_a_complete_generation() {
        let dir = temp_dir("valid");
        let model = dir.join("model.g1");
        let optimizer = dir.join("adamw.g1");
        let state = dir.join("state.g1");
        fs::write(&model, b"model bytes").unwrap();
        fs::write(&optimizer, b"optimizer bytes").unwrap();
        fs::write(&state, b"loader state").unwrap();
        let manifest = dir.join("checkpoint.manifest");

        let published = CheckpointBundle::publish(
            &manifest, 7,
            &[("model", &model), ("optimizer", &optimizer), ("data", &state)]
        ).unwrap();
        let (loaded, paths) = CheckpointBundle::load(&manifest).unwrap();
        assert_eq!(loaded, published);
        assert_eq!(paths.len(), 3);
        assert_eq!(loaded.generation, 7);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn rejects_corrupted_component() {
        let dir = temp_dir("corrupt");
        let model = dir.join("model.g1");
        fs::write(&model, b"original").unwrap();
        let manifest = dir.join("checkpoint.manifest");
        CheckpointBundle::publish(&manifest, 1, &[("model", &model)]).unwrap();
        fs::write(&model, b"modified").unwrap();
        assert!(CheckpointBundle::load(&manifest).is_err());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn rejects_component_outside_manifest_directory() {
        let dir = temp_dir("outside");
        let other = temp_dir("other");
        let model = other.join("model.g1");
        fs::write(&model, b"model").unwrap();
        let manifest = dir.join("checkpoint.manifest");
        assert!(CheckpointBundle::publish(&manifest, 1, &[( "model", &model )]).is_err());
        let _ = fs::remove_dir_all(dir);
        let _ = fs::remove_dir_all(other);
    }

    #[test]
    fn rejects_backslash_in_manifest_atom() {
        assert!(validate_atom(r"sub\\file").is_err());
    }

    #[test]
    fn rejects_manifest_path_traversal() {
        let dir = temp_dir("traversal");
        let manifest = dir.join("checkpoint.manifest");
        fs::write(&manifest, format!("{MAGIC}\ngeneration 1\nfile model ../outside 0 0000000000000000\n")).unwrap();
        assert!(CheckpointBundle::load(&manifest).is_err());
        let _ = fs::remove_dir_all(dir);
    }
}
