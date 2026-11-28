//! Buffers reutilizables para el sampling en GPU.

use super::tensor::CudaBackend;
use super::CudaBuffer;
use crate::error::{Error, Result};

/// Contexto y salida reutilizados en cada paso de generación.
pub struct CudaSamplingWorkspace {
    pub(crate) context: CudaBuffer,
    pub(crate) output: CudaBuffer,
}

impl CudaSamplingWorkspace {
    pub fn new(backend: &CudaBackend, max_context: usize) -> Result<Self> {
        if max_context == 0 {
            return Err(Error::new(
                "El workspace de sampling requiere capacidad positiva",
            ));
        }
        Ok(Self {
            context: backend.allocate_f32(max_context)?,
            output: backend.allocate_f32(1)?,
        })
    }

    pub fn capacity(&self) -> usize {
        self.context.len
    }
}
