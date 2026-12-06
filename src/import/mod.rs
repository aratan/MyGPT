//! Adaptadores de importación de datasets externos.
//!
//! Las dependencias de formatos se mantienen en esta capa; el motor recibe
//! exclusivamente texto UTF-8 y conserva su pipeline de tokenización/caché.

pub mod jsonl;
