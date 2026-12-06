//! Cinta de activaciones residentes para backward CUDA.
//!
//! El forward registra en la cinta cada activación intermedia que el backward
//! necesita. La cinta posee los `CudaTensor` en VRAM: no hay descargas a RAM ni
//! recálculo del forward. Cada entrada se identifica con un `TapeRef` estable y
//! puede liberarse explícitamente cuando ya no se necesita.

use super::tensor::CudaTensor;
use crate::error::{Error, Result};

/// Referencia opaca a una activación registrada en la cinta.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TapeRef(usize);

#[derive(Default)]
struct TapeEntry {
    label: String,
    tensor: Option<CudaTensor>,
}

/// Registro ordenado de activaciones retenidas en VRAM.
///
/// La cinta no conoce el modelo ni el backend: solo conserva tensores y su
/// etiqueta. Vive durante un forward/backward y se libera al salir de ámbito.
#[derive(Default)]
struct TapeMemoryUsage {
    live_bytes: usize,
    peak_bytes: usize,
    released_bytes: usize,
}

impl TapeMemoryUsage {
    fn record(&mut self, bytes: usize) {
        self.live_bytes = self.live_bytes.saturating_add(bytes);
        self.peak_bytes = self.peak_bytes.max(self.live_bytes);
    }

    fn release(&mut self, bytes: usize) {
        self.live_bytes = self.live_bytes.saturating_sub(bytes);
        self.released_bytes = self.released_bytes.saturating_add(bytes);
    }

    fn clear(&mut self) {
        self.released_bytes = self.released_bytes.saturating_add(self.live_bytes);
        self.live_bytes = 0;
    }
}

#[derive(Default)]
pub struct ActivationTape {
    entries: Vec<TapeEntry>,
    memory: TapeMemoryUsage,
}

impl ActivationTape {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registra un tensor y devuelve su referencia estable.
    pub fn record(&mut self, label: impl Into<String>, tensor: CudaTensor) -> TapeRef {
        let bytes = tensor.len() * std::mem::size_of::<f32>();
        self.memory.record(bytes);
        self.entries.push(TapeEntry {
            label: label.into(),
            tensor: Some(tensor),
        });
        TapeRef(self.entries.len() - 1)
    }

    /// Accede a una activación registrada.
    pub fn get(&self, reference: TapeRef) -> Result<&CudaTensor> {
        let entry = self.entries.get(reference.0).ok_or_else(|| {
            Error::new(format!(
                "Referencia de cinta CUDA fuera de rango: {}",
                reference.0
            ))
        })?;
        entry.tensor.as_ref().ok_or_else(|| {
            Error::new(format!(
                "La activación '{}' ya fue liberada de la cinta CUDA",
                entry.label
            ))
        })
    }

    /// Etiqueta de una activación (útil para diagnóstico).
    pub fn label(&self, reference: TapeRef) -> Option<&str> {
        self.entries
            .get(reference.0)
            .map(|entry| entry.label.as_str())
    }

    /// Libera la referencia de una activación. El allocator puede conservar
    /// el bloque en su pool CUDA para reutilizarlo. Llamarla dos veces es error.
    pub fn release(&mut self, reference: TapeRef) -> Result<()> {
        let entry = self.entries.get_mut(reference.0).ok_or_else(|| {
            Error::new(format!(
                "Referencia de cinta CUDA fuera de rango: {}",
                reference.0
            ))
        })?;
        let tensor = entry.tensor.take().ok_or_else(|| {
            Error::new(format!(
                "La activación '{}' ya fue liberada de la cinta CUDA",
                entry.label
            ))
        })?;
        let bytes = tensor.len() * std::mem::size_of::<f32>();
        self.memory.release(bytes);
        Ok(())
    }

    /// Número de activaciones registradas (incluidas las liberadas).
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Activaciones todavía presentes en VRAM.
    pub fn live_count(&self) -> usize {
        self.entries
            .iter()
            .filter(|entry| entry.tensor.is_some())
            .count()
    }

    /// Bytes FP32 retenidos actualmente.
    pub fn live_bytes(&self) -> usize {
        self.memory.live_bytes
    }

    /// Máximo de bytes retenidos simultáneamente.
    pub fn peak_bytes(&self) -> usize {
        self.memory.peak_bytes
    }

    /// Bytes liberados explícitamente.
    pub fn released_bytes(&self) -> usize {
        self.memory.released_bytes
    }

    /// Libera todas las activaciones y vacía el registro.
    /// Los bytes vivos pasan al contador acumulado de bytes liberados.
    pub fn clear(&mut self) {
        self.memory.clear();
        self.entries.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::tensor::CudaBackend;
    use crate::cuda::CudaRuntime;

    #[test]
    fn clearing_tape_memory_counts_all_remaining_bytes_as_released() {
        let mut memory = TapeMemoryUsage::default();
        memory.record(24);
        memory.record(16);
        memory.release(24);
        assert_eq!(memory.live_bytes, 16);
        assert_eq!(memory.peak_bytes, 40);
        assert_eq!(memory.released_bytes, 24);

        memory.clear();
        assert_eq!(memory.live_bytes, 0);
        assert_eq!(memory.peak_bytes, 40);
        assert_eq!(memory.released_bytes, 40);
    }

    #[test]
    fn rejects_invalid_references_without_cuda() {
        let tape = ActivationTape::new();
        assert!(tape.get(TapeRef(0)).is_err());
        assert_eq!(tape.label(TapeRef(0)), None);
    }

    #[test]
    fn keeps_activations_resident_and_releases_them_when_cuda_is_available() {
        let runtime = match CudaRuntime::discover() {
            Ok(runtime) => runtime,
            Err(_) => return,
        };
        let backend = CudaBackend::new(&runtime, 0).expect("CUDA backend");
        let mut tape = ActivationTape::new();
        let first = tape.record("first", backend.zeros(vec![2, 3]).unwrap());
        let second = tape.record("second", backend.zeros(vec![4]).unwrap());
        assert_eq!(tape.len(), 2);
        assert_eq!(tape.live_count(), 2);
        assert_eq!(tape.live_bytes(), (6 + 4) * 4);
        assert_eq!(tape.peak_bytes(), 40);
        assert_eq!(tape.get(second).unwrap().shape(), [4]);

        tape.release(first).unwrap();
        assert_eq!(tape.live_count(), 1);
        assert_eq!(tape.live_bytes(), 16);
        assert_eq!(tape.released_bytes(), 24);
        assert!(tape.get(first).is_err());
        assert!(tape.release(first).is_err());

        tape.clear();
        assert!(tape.is_empty());
        assert_eq!(tape.live_bytes(), 0);
        assert_eq!(tape.released_bytes(), 40);
    }
}
