//! KV cache residente en VRAM para decodificación incremental.

use super::tensor::{CudaBackend, CudaTensor};
use crate::error::{Error, Result};

/// Cache de una capa: K/V con forma `[batch, heads, capacity, head_dim]`.
pub struct CudaLayerKvCache {
    pub(crate) keys: CudaTensor,
    pub(crate) values: CudaTensor,
    len: usize,
    capacity: usize,
}

impl CudaLayerKvCache {
    pub fn new(
        backend: &CudaBackend,
        batch: usize,
        heads: usize,
        head_dim: usize,
        capacity: usize,
    ) -> Result<Self> {
        if batch == 0 || heads == 0 || head_dim == 0 || capacity == 0 {
            return Err(Error::new(
                "La KV cache CUDA requiere batch, cabezales, dimensión y capacidad positivos",
            ));
        }
        Ok(Self {
            keys: backend.zeros([batch, heads, capacity, head_dim])?,
            values: backend.zeros([batch, heads, capacity, head_dim])?,
            len: 0,
            capacity,
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }

    pub(crate) fn append(
        &mut self,
        backend: &CudaBackend,
        keys: &CudaTensor,
        values: &CudaTensor,
    ) -> Result<usize> {
        let tokens = keys
            .shape()
            .get(2)
            .copied()
            .ok_or_else(|| Error::new("K/V deben tener rango 4"))?;
        if tokens == 0 || self.len + tokens > self.capacity {
            return Err(Error::new(
                "La KV cache CUDA no tiene capacidad para los tokens solicitados",
            ));
        }
        let offset = self.len;
        backend.append_kv(&mut self.keys, keys, offset)?;
        backend.append_kv(&mut self.values, values, offset)?;
        self.len += tokens;
        Ok(offset)
    }
}

/// Cache de todas las capas de un `CudaGPT`.
pub struct CudaKvCache {
    layers: Vec<CudaLayerKvCache>,
    batch: usize,
    capacity: usize,
}

impl CudaKvCache {
    pub fn new(
        backend: &CudaBackend,
        layers: usize,
        batch: usize,
        heads: usize,
        head_dim: usize,
        capacity: usize,
    ) -> Result<Self> {
        if layers == 0 {
            return Err(Error::new("La KV cache CUDA requiere al menos una capa"));
        }
        let layers = (0..layers)
            .map(|_| CudaLayerKvCache::new(backend, batch, heads, head_dim, capacity))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            layers,
            batch,
            capacity,
        })
    }

    pub fn len(&self) -> usize {
        self.layers.first().map_or(0, CudaLayerKvCache::len)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn batch_size(&self) -> usize {
        self.batch
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn clear(&mut self) {
        for layer in &mut self.layers {
            layer.clear();
        }
    }

    pub(crate) fn layer_mut(&mut self, index: usize) -> Result<&mut CudaLayerKvCache> {
        self.layers
            .get_mut(index)
            .ok_or_else(|| Error::new(format!("Capa de KV cache CUDA {index} inexistente")))
    }
}
