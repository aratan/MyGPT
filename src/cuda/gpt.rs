//! Forward completo GPT sobre CUDA. Los parámetros se copian una vez y quedan en VRAM.

use super::kv_cache::CudaKvCache;
use super::sampling::CudaSamplingWorkspace;
use super::tape::ActivationTape;
use super::tensor::{CudaBackend, CudaBf16Tensor, CudaTensor};
use super::transformer::{CudaTransformerBlock, TransformerBlockTape};
use crate::error::{Error, Result};
use crate::gpt::{relative_hidden_change, GenerationConfig, StopCondition, TestTimeConfig, GPT};
use crate::looped::LoopedTopology;
use crate::tensor::Tensor;

const BLOCK_PARAMETERS: usize = 10;
const GQA_SWIGLU_BLOCK_PARAMETERS: usize = 11;

/// Calculate the number of parameters for a specific block.
fn block_parameters(block: &CudaTransformerBlock) -> usize {
    if block.uses_gqa() && block.uses_swiglu() {
        GQA_SWIGLU_BLOCK_PARAMETERS
    } else {
        BLOCK_PARAMETERS
    }
}

/// Calculate total parameters across all blocks.
fn total_block_parameters(blocks: &[CudaTransformerBlock]) -> usize {
    blocks.iter().map(block_parameters).sum()
}

/// Calculate the cumulative parameter offset for a specific block index.
fn block_parameter_offset(blocks: &[CudaTransformerBlock], block_index: usize) -> usize {
    blocks[..block_index].iter().map(block_parameters).sum()
}

/// Modelo GPT residente en VRAM. Ejecuta forward, backward y mantiene los
/// gradientes en buffers del dispositivo con el mismo orden canónico de
/// parámetros que `GPT::parameter(index)`.
pub struct CudaGPT {
    vocab_size: usize,
    max_seq_len: usize,
    embedding_dim: usize,
    num_heads: usize,
    token_embeddings: CudaTensor,
    positional_embeddings: CudaTensor,
    blocks: Vec<CudaTransformerBlock>,
    final_norm_gamma: CudaTensor,
    final_norm_beta: CudaTensor,
    epsilon: f32,
    output_weights: CudaTensor,
    output_weights_bf16: Option<CudaBf16Tensor>,
    gradients: Vec<CudaTensor>,
    topology: LoopedTopology,
}

impl CudaGPT {
    /// Importa los parámetros actuales del GPT CPU a VRAM.
    pub fn from_cpu(backend: &CudaBackend, model: &GPT) -> Result<Self> {
        Self::from_cpu_with_precision(backend, model, false)
    }

    /// `bf16` mantiene los pesos maestros FP32 y crea copias BF16 para las
    /// proyecciones de inferencia. El backward no admite este modo.
    pub fn from_cpu_with_precision(backend: &CudaBackend, model: &GPT, bf16: bool) -> Result<Self> {
        let embedding = model.embedding();
        let blocks = model
            .blocks()
            .iter()
            .map(|block| CudaTransformerBlock::from_cpu_with_precision(backend, block, bf16))
            .collect::<Result<Vec<_>>>()?;
        let parameter_count = model.parameter_count_refs();
        let mut gradients = Vec::with_capacity(parameter_count);
        for index in 0..parameter_count {
            let (parameter, _) = model
                .parameter(index)
                .ok_or_else(|| Error::new(format!("GPT no expone el parámetro {index}")))?;
            gradients.push(backend.zeros(parameter.shape().to_vec())?);
        }
        let num_heads = model
            .blocks()
            .first()
            .map(|block| block.num_heads())
            .ok_or_else(|| Error::new("El modelo no tiene bloques Transformer"))?;
        Ok(Self {
            vocab_size: embedding.vocab_size(),
            max_seq_len: embedding.max_seq_len(),
            embedding_dim: embedding.embedding_dim(),
            num_heads,
            token_embeddings: backend.upload(embedding.token_embeddings())?,
            positional_embeddings: backend.upload(embedding.positional_embeddings())?,
            blocks,
            final_norm_gamma: backend.upload(model.final_norm().gamma())?,
            final_norm_beta: backend.upload(model.final_norm().beta())?,
            epsilon: model.epsilon(),
            output_weights: backend.upload(model.output_weights())?,
            output_weights_bf16: if bf16 {
                Some(backend.upload_bf16(model.output_weights())?)
            } else {
                None
            },
            gradients,
            topology: model.looped_topology(),
        })
    }

    /// Devuelve logits [batch, seq_len, vocab_size]. Solo la lista de IDs entra desde host.
    pub fn forward(
        &self,
        backend: &CudaBackend,
        token_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
    ) -> Result<CudaTensor> {
        self.forward_with_test_time(
            backend,
            token_ids,
            batch_size,
            seq_len,
            TestTimeConfig::default(),
        )
        .map(|(logits, _)| logits)
    }

    /// Crea una KV cache vacía dimensionada para este modelo GPU.
    pub fn new_kv_cache(&self, backend: &CudaBackend, batch_size: usize) -> Result<CudaKvCache> {
        if self.embedding_dim % self.num_heads != 0 {
            return Err(Error::new(
                "Dimensión incompatible con el número de cabezales",
            ));
        }
        CudaKvCache::new(
            backend,
            self.blocks.len(),
            batch_size,
            self.num_heads,
            self.embedding_dim / self.num_heads,
            self.max_seq_len,
        )
    }

    /// Forward incremental en GPU: solo evalúa los tokens nuevos.
    pub fn forward_cached(
        &self,
        backend: &CudaBackend,
        token_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
        cache: &mut CudaKvCache,
    ) -> Result<CudaTensor> {
        if cache.batch_size() != batch_size || cache.num_layers() != self.blocks.len() {
            return Err(Error::new(
                "La KV cache CUDA no corresponde al modelo o al batch solicitado",
            ));
        }
        let start = cache.len();
        if seq_len == 0 || start + seq_len > self.max_seq_len {
            return Err(Error::new(
                "La secuencia excede la capacidad de la KV cache CUDA",
            ));
        }
        let mut hidden = backend.embedding_lookup_batched(
            token_ids,
            batch_size,
            seq_len,
            &self.token_embeddings,
        )?;
        hidden = backend.add_position_embeddings_at(&hidden, &self.positional_embeddings, start)?;
        for (index, block) in self.blocks.iter().enumerate() {
            hidden = block.forward_cached(backend, &hidden, cache.layer_mut(index)?)?;
        }
        let features = backend.layer_norm_last_dim(
            &hidden,
            &self.final_norm_gamma,
            &self.final_norm_beta,
            self.epsilon,
        )?;
        match &self.output_weights_bf16 {
            Some(weights) => backend.linear_bf16(&features, weights),
            None => backend.linear(&features, &self.output_weights),
        }
    }

    /// Forward con profundidad recurrente y parada adaptativa opcional.
    ///
    /// La comprobación de halting descarga el estado oculto a host una vez por
    /// ciclo extra; es una opción explícita y no afecta al camino normal.
    pub fn forward_with_test_time(
        &self,
        backend: &CudaBackend,
        token_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
        test_time: TestTimeConfig,
    ) -> Result<(CudaTensor, usize)> {
        test_time.validate()?;
        let expected = batch_size
            .checked_mul(seq_len)
            .ok_or_else(|| Error::new("batch_size * seq_len excede usize"))?;
        if batch_size == 0 || seq_len == 0 || expected != token_ids.len() {
            return Err(Error::new(
                "token_ids debe contener batch_size * seq_len elementos",
            ));
        }
        if seq_len > self.max_seq_len {
            return Err(Error::new("La secuencia excede max_seq_len del GPT"));
        }
        if token_ids.iter().any(|&id| id as usize >= self.vocab_size) {
            return Err(Error::new("Token ID fuera del vocabulario"));
        }
        let mut hidden = backend.embedding_lookup_batched(
            token_ids,
            batch_size,
            seq_len,
            &self.token_embeddings,
        )?;
        hidden = backend.add_position_embeddings(&hidden, &self.positional_embeddings)?;
        let injection = backend.copy(&hidden)?;
        for layer in self.topology.prelude_range() {
            hidden = self.blocks[layer].forward(backend, &hidden)?;
        }
        let core = self.topology.core_range();
        let mut cycles = 0usize;
        for cycle in 0..=test_time.extra_cycles {
            let previous = if cycle > 0 && test_time.halt_tolerance > 0.0 {
                Some(backend.copy(&hidden)?)
            } else {
                None
            };
            if cycle > 0 {
                backend.add_assign(&mut hidden, &injection)?;
            }
            for layer in core.clone() {
                hidden = self.blocks[layer].forward(backend, &hidden)?;
            }
            cycles += 1;
            if let Some(previous) = previous {
                let current_host = backend.to_host(&hidden)?;
                let previous_host = backend.to_host(&previous)?;
                let change = relative_hidden_change(&current_host, &previous_host)?;
                if change < test_time.halt_tolerance {
                    break;
                }
            }
        }
        for layer in self.topology.coda_range() {
            hidden = self.blocks[layer].forward(backend, &hidden)?;
        }
        let features = backend.layer_norm_last_dim(
            &hidden,
            &self.final_norm_gamma,
            &self.final_norm_beta,
            self.epsilon,
        )?;
        Ok((backend.linear(&features, &self.output_weights)?, cycles))
    }

    /// Número de tensores de parámetros (y de gradientes residentes).
    pub fn parameter_count_refs(&self) -> usize {
        2 + total_block_parameters(&self.blocks) + 3
    }

    /// Gradiente residente del parámetro indicado.
    pub fn gradient(&self, index: usize) -> Option<&CudaTensor> {
        self.gradients.get(index)
    }

    /// Gradiente residente mutable (recorte de gradientes, acumulación).
    pub fn gradient_mut(&mut self, index: usize) -> Option<&mut CudaTensor> {
        self.gradients.get_mut(index)
    }

    /// Escala los gradientes residentes (promedio de micro-batches).
    pub fn scale_gradients(&mut self, backend: &CudaBackend, factor: f32) -> Result<()> {
        if !factor.is_finite() || factor <= 0.0 {
            return Err(Error::new(
                "El factor de escala de gradientes debe ser finito y positivo",
            ));
        }
        for gradient in &mut self.gradients {
            backend.scale_in_place(gradient, factor)?;
        }
        Ok(())
    }

    /// Entropía media de la softmax final en posiciones válidas. Sirve para
    /// detectar el colapso hacia tokens repetitivos en secuencias de chat.
    pub fn softmax_entropy(
        &self,
        backend: &CudaBackend,
        token_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
        mask: Option<&[u8]>,
    ) -> Result<f32> {
        let positions = batch_size
            .checked_mul(seq_len)
            .ok_or_else(|| Error::new("batch_size * seq_len excede usize"))?;
        let valid: Vec<bool> = match mask {
            None => vec![true; positions],
            Some(values) => {
                if values.len() != positions {
                    return Err(Error::new(
                        "mask debe contener batch_size * seq_len elementos",
                    ));
                }
                if values.iter().any(|&value| value > 1) {
                    return Err(Error::new("Los valores de la máscara deben ser 0 o 1"));
                }
                values.iter().map(|&value| value != 0).collect()
            }
        };
        let logits = self.forward(backend, token_ids, batch_size, seq_len)?;
        let entropies = backend.softmax_entropy_rows(&logits)?;
        let mut total = 0.0f64;
        let mut count = 0usize;
        for (entropy, &keep) in entropies.iter().zip(&valid) {
            if keep {
                total += f64::from(*entropy);
                count += 1;
            }
        }
        if count == 0 {
            return Err(Error::new("La entropía requiere posiciones válidas"));
        }
        Ok((total / count as f64) as f32)
    }

    /// Pérdida cross-entropy del forward actual sin ejecutar backward.
    pub fn cross_entropy_loss(
        &self,
        backend: &CudaBackend,
        token_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
        targets: &[u32],
        mask: Option<&[u8]>,
    ) -> Result<f32> {
        let positions = batch_size
            .checked_mul(seq_len)
            .ok_or_else(|| Error::new("batch_size * seq_len excede usize"))?;
        if targets.len() != positions {
            return Err(Error::new(
                "targets debe contener batch_size * seq_len elementos",
            ));
        }
        if targets.iter().any(|&id| id as usize >= self.vocab_size) {
            return Err(Error::new("Target token ID fuera del vocabulario"));
        }
        let valid_positions = match mask {
            Some(values) => {
                if values.len() != positions {
                    return Err(Error::new(
                        "mask debe contener batch_size * seq_len elementos",
                    ));
                }
                if values.iter().any(|&value| value > 1) {
                    return Err(Error::new("Los valores de la máscara deben ser 0 o 1"));
                }
                values.iter().filter(|&&value| value != 0).count()
            }
            None => positions,
        };
        if valid_positions == 0 {
            return Err(Error::new("Se requiere al menos una posición válida"));
        }
        let logits = self.forward(backend, token_ids, batch_size, seq_len)?;
        let mask_tensor = match mask {
            Some(values) => Some(backend.upload_mask(values)?),
            None => None,
        };
        backend
            .cross_entropy(&logits, targets, mask_tensor.as_ref(), valid_positions)
            .map(|(loss, _)| loss)
    }

    /// Pone a cero todos los gradientes residentes antes de acumular un paso.
    pub fn zero_grad(&mut self, backend: &CudaBackend) -> Result<()> {
        for gradient in &mut self.gradients {
            backend.zero(gradient)?;
        }
        Ok(())
    }

    /// `(parámetro, gradiente)` del índice indicado, en el orden de `GPT`.
    pub fn parameter(&self, index: usize) -> Option<(&CudaTensor, &CudaTensor)> {
        let gradient = self.gradients.get(index)?;
        if index == 0 {
            return Some((&self.token_embeddings, gradient));
        }
        if index == 1 {
            return Some((&self.positional_embeddings, gradient));
        }
        let final_base = 2 + total_block_parameters(&self.blocks);
        if index < final_base {
            let relative = index - 2;
            // Find which block this parameter belongs to using cumulative offsets
            let mut offset = 0;
            for (block_idx, block) in self.blocks.iter().enumerate() {
                let params_in_block = block_parameters(block);
                if relative < offset + params_in_block {
                    let slot = relative - offset;
                    return Some((block.parameter(slot)?, gradient));
                }
                offset += params_in_block;
            }
        }
        Some(match index - final_base {
            0 => (&self.final_norm_gamma, gradient),
            1 => (&self.final_norm_beta, gradient),
            2 => (&self.output_weights, gradient),
            _ => return None,
        })
    }

    /// `(parámetro mutable, gradiente)` del índice indicado.
    pub fn parameter_mut(&mut self, index: usize) -> Option<(&mut CudaTensor, &CudaTensor)> {
        let final_base = 2 + total_block_parameters(&self.blocks);
        let Self {
            token_embeddings,
            positional_embeddings,
            blocks,
            final_norm_gamma,
            final_norm_beta,
            output_weights,
            gradients,
            ..
        } = self;
        if index == 0 {
            return Some((token_embeddings, &gradients[0]));
        }
        if index == 1 {
            return Some((positional_embeddings, &gradients[1]));
        }
        if index < final_base {
            let relative = index - 2;
            // Find which block this parameter belongs to using cumulative offsets
            let mut offset = 0;
            for (block_idx, block) in blocks.iter_mut().enumerate() {
                let params_in_block = block_parameters(block);
                if relative < offset + params_in_block {
                    let slot = relative - offset;
                    return Some((
                        block.parameter_mut(slot)?,
                        &gradients[index],
                    ));
                }
                offset += params_in_block;
            }
        }
        Some(match index - final_base {
            0 => (&mut *final_norm_gamma, &gradients[index]),
            1 => (&mut *final_norm_beta, &gradients[index]),
            2 => (&mut *output_weights, &gradients[index]),
            _ => return None,
        })
    }

    /// `(nombre, weight_decay)` canónico del parámetro indicado.
    pub fn parameter_spec(&self, index: usize) -> Option<(String, bool)> {
        if index == 0 {
            return Some(("embedding.token".to_string(), true));
        }
        if index == 1 {
            return Some(("embedding.position".to_string(), true));
        }
        let final_base = 2 + total_block_parameters(&self.blocks);
        if index < final_base {
            let relative = index - 2;
            // Find which block this parameter belongs to using cumulative offsets
            let mut offset = 0;
            let mut block_index = 0;
            for (idx, block) in self.blocks.iter().enumerate() {
                let params_in_block = block_parameters(block);
                if relative < offset + params_in_block {
                    block_index = idx;
                    let slot = relative - offset;
                    let name = match slot {
                        0 => "norm1.gamma",
                        1 => "norm1.beta",
                        2 => "norm2.gamma",
                        3 => "norm2.beta",
                        4 => "q",
                        5 => "k",
                        6 => "v",
                        7 => "attention.output",
                        8 => if block.uses_swiglu() { "swiglu.gate" } else { "fc1" },
                        9 => if block.uses_swiglu() { "swiglu.up" } else { "fc2" },
                        _ => if block.uses_swiglu() { "swiglu.down" } else { unreachable!("invalid slot") },
                    };
                    return Some((format!("block{block_index}.{name}"), slot >= 4));
                }
                offset += params_in_block;
            }
        }
        Some(match index - final_base {
            0 => ("final_norm.gamma".to_string(), false),
            1 => ("final_norm.beta".to_string(), false),
            2 => ("output_weights".to_string(), true),
            _ => return None,
        })
    }

    /// Forward + loss + backward en GPU. Acumula gradientes en VRAM, igual que
    /// `GPT::backward` en CPU; no los pone a cero implícitamente.
    ///
    /// La cinta retiene las activaciones en VRAM durante todo el recorrido
    /// inverso. Solo se descarga el escalar de pérdida para registro.
    pub fn backward(
        &mut self,
        backend: &CudaBackend,
        token_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
        targets: &[u32],
        mask: Option<&[u8]>,
    ) -> Result<f32> {
        self.backward_with_cycles(backend, token_ids, batch_size, seq_len, targets, mask, 1)
    }

    /// Backward recurrente con gradient checkpointing.
    ///
    /// Solo retiene la entrada de cada bloque y ciclo; las activaciones se
    /// recomputan bloque a bloque durante el backward. Cambia memoria de
    /// O(ciclos x capas x activaciones) a O(ciclos x capas x hidden), a costa
    /// de un forward extra por bloque.
    #[allow(clippy::too_many_arguments)]
    fn backward_checkpointed(
        &mut self,
        backend: &CudaBackend,
        token_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
        targets: &[u32],
        mask_tensor: Option<&CudaTensor>,
        valid_positions: usize,
        cycles: usize,
    ) -> Result<f32> {
        let Self {
            vocab_size,
            max_seq_len,
            token_embeddings,
            positional_embeddings,
            blocks,
            final_norm_gamma,
            final_norm_beta,
            epsilon,
            output_weights,
            gradients,
            topology,
            ..
        } = self;

        let embedded =
            backend.embedding_lookup_batched(token_ids, batch_size, seq_len, token_embeddings)?;
        let injection = backend.add_position_embeddings(&embedded, positional_embeddings)?;
        let mut hidden = backend.copy(&injection)?;

        let mut prelude_inputs = Vec::with_capacity(topology.prelude_layers());
        for layer in topology.prelude_range() {
            prelude_inputs.push(backend.copy(&hidden)?);
            hidden = blocks[layer].forward(backend, &hidden)?;
        }

        let core_range = topology.core_range();
        let mut core_inputs: Vec<Vec<CudaTensor>> = Vec::with_capacity(cycles);
        for cycle in 0..cycles {
            if cycle > 0 {
                hidden = backend.add(&hidden, &injection)?;
            }
            let mut inputs = Vec::with_capacity(core_range.len());
            for layer in core_range.clone() {
                inputs.push(backend.copy(&hidden)?);
                hidden = blocks[layer].forward(backend, &hidden)?;
            }
            core_inputs.push(inputs);
        }

        let mut coda_inputs = Vec::with_capacity(topology.coda_layers());
        for layer in topology.coda_range() {
            coda_inputs.push(backend.copy(&hidden)?);
            hidden = blocks[layer].forward(backend, &hidden)?;
        }

        let features =
            backend.layer_norm_last_dim(&hidden, final_norm_gamma, final_norm_beta, *epsilon)?;
        let logits = backend.linear(&features, output_weights)?;
        let (loss, logits_gradient) =
            backend.cross_entropy(&logits, targets, mask_tensor, valid_positions)?;
        let (features_gradient, output_weights_gradient) =
            backend.linear_backward(&features, output_weights, &logits_gradient)?;
        let (final_input_gradient, final_gamma_gradient, final_beta_gradient) = backend
            .layer_norm_backward_last_dim(
                &hidden,
                final_norm_gamma,
                &features_gradient,
                *epsilon,
            )?;

        let final_base = 2 + total_block_parameters(blocks);
        accumulate(backend, gradients, final_base, &final_gamma_gradient)?;
        accumulate(backend, gradients, final_base + 1, &final_beta_gradient)?;
        accumulate(backend, gradients, final_base + 2, &output_weights_gradient)?;

        let embedding_dim = token_embeddings.shape()[1];
        let mut hidden_gradient = final_input_gradient;
        let mut injection_gradient = backend.zeros([batch_size, seq_len, embedding_dim])?;

        for (offset, layer) in topology.coda_range().enumerate().rev() {
            let mut tape = ActivationTape::new();
            let forward = blocks[layer].forward_tape(
                backend,
                backend.copy(&coda_inputs[offset])?,
                &mut tape,
            )?;
            let (input_gradient, block_gradients) =
                blocks[layer].backward(backend, &tape, &forward.tape, &hidden_gradient)?;
            hidden_gradient = input_gradient;
            let base = 2 + block_parameter_offset(blocks, layer);
            accumulate(backend, gradients, base, &block_gradients.norm1_gamma)?;
            accumulate(backend, gradients, base + 1, &block_gradients.norm1_beta)?;
            accumulate(backend, gradients, base + 2, &block_gradients.norm2_gamma)?;
            accumulate(backend, gradients, base + 3, &block_gradients.norm2_beta)?;
            accumulate(backend, gradients, base + 4, &block_gradients.q_weights)?;
            accumulate(backend, gradients, base + 5, &block_gradients.k_weights)?;
            accumulate(backend, gradients, base + 6, &block_gradients.v_weights)?;
            accumulate(backend, gradients, base + 7, &block_gradients.output_weights)?;
            accumulate(backend, gradients, base + 8, &block_gradients.fc1_weights)?;
            accumulate(backend, gradients, base + 9, &block_gradients.fc2_weights)?;
        }

        for (cycle_index, inputs) in core_inputs.iter().enumerate().rev() {
            for (offset, layer) in core_range.clone().enumerate().rev() {
                let mut tape = ActivationTape::new();
                let forward = blocks[layer].forward_tape(
                    backend,
                    backend.copy(&inputs[offset])?,
                    &mut tape,
                )?;
                let (input_gradient, block_gradients) =
                    blocks[layer].backward(backend, &tape, &forward.tape, &hidden_gradient)?;
                hidden_gradient = input_gradient;
                let base = 2 + block_parameter_offset(blocks, layer);
                accumulate(backend, gradients, base, &block_gradients.norm1_gamma)?;
                accumulate(backend, gradients, base + 1, &block_gradients.norm1_beta)?;
                accumulate(backend, gradients, base + 2, &block_gradients.norm2_gamma)?;
                accumulate(backend, gradients, base + 3, &block_gradients.norm2_beta)?;
                accumulate(backend, gradients, base + 4, &block_gradients.q_weights)?;
                accumulate(backend, gradients, base + 5, &block_gradients.k_weights)?;
                accumulate(backend, gradients, base + 6, &block_gradients.v_weights)?;
                accumulate(backend, gradients, base + 7, &block_gradients.output_weights)?;
                accumulate(backend, gradients, base + 8, &block_gradients.fc1_weights)?;
                accumulate(backend, gradients, base + 9, &block_gradients.fc2_weights)?;
            }
            if cycle_index > 0 {
                backend.add_assign(&mut injection_gradient, &hidden_gradient)?;
            }
        }

        for (offset, layer) in topology.prelude_range().enumerate().rev() {
            let mut tape = ActivationTape::new();
            let forward = blocks[layer].forward_tape(
                backend,
                backend.copy(&prelude_inputs[offset])?,
                &mut tape,
            )?;
            let (input_gradient, block_gradients) =
                blocks[layer].backward(backend, &tape, &forward.tape, &hidden_gradient)?;
            hidden_gradient = input_gradient;
            let base = 2 + block_parameter_offset(blocks, layer);
            accumulate(backend, gradients, base, &block_gradients.norm1_gamma)?;
            accumulate(backend, gradients, base + 1, &block_gradients.norm1_beta)?;
            accumulate(backend, gradients, base + 2, &block_gradients.norm2_gamma)?;
            accumulate(backend, gradients, base + 3, &block_gradients.norm2_beta)?;
            accumulate(backend, gradients, base + 4, &block_gradients.q_weights)?;
            accumulate(backend, gradients, base + 5, &block_gradients.k_weights)?;
            accumulate(backend, gradients, base + 6, &block_gradients.v_weights)?;
            accumulate(backend, gradients, base + 7, &block_gradients.output_weights)?;
            accumulate(backend, gradients, base + 8, &block_gradients.fc1_weights)?;
            accumulate(backend, gradients, base + 9, &block_gradients.fc2_weights)?;
        }

        let embedding_gradient = backend.add(&hidden_gradient, &injection_gradient)?;
        let (token_gradient, position_gradient) = backend.embedding_backward(
            token_ids,
            &embedding_gradient,
            *vocab_size,
            *max_seq_len,
            embedding_dim,
        )?;
        accumulate(backend, gradients, 0, &token_gradient)?;
        accumulate(backend, gradients, 1, &position_gradient)?;
        Ok(loss)
    }

    /// Backward con varias pasadas compartiendo pesos y cinta por ciclo.
    pub fn backward_with_cycles(
        &mut self,
        backend: &CudaBackend,
        token_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
        targets: &[u32],
        mask: Option<&[u8]>,
        cycles: usize,
    ) -> Result<f32> {
        if self.output_weights_bf16.is_some() {
            return Err(Error::new(
                "El modo BF16 es solo para inferencia; el entrenamiento requiere FP32",
            ));
        }
        if cycles == 0 || cycles > TestTimeConfig::MAX_EXTRA_CYCLES + 1 {
            return Err(Error::new(format!(
                "Los ciclos de entrenamiento deben estar entre 1 y {}",
                TestTimeConfig::MAX_EXTRA_CYCLES + 1
            )));
        }
        let positions = batch_size
            .checked_mul(seq_len)
            .ok_or_else(|| Error::new("batch_size * seq_len excede usize"))?;
        if batch_size == 0 || seq_len == 0 || token_ids.len() != positions {
            return Err(Error::new(
                "token_ids debe contener batch_size * seq_len elementos",
            ));
        }
        if seq_len > self.max_seq_len {
            return Err(Error::new("La secuencia excede max_seq_len del GPT"));
        }
        if token_ids.iter().any(|&id| id as usize >= self.vocab_size) {
            return Err(Error::new("Token ID fuera del vocabulario"));
        }
        if targets.len() != positions {
            return Err(Error::new(
                "targets debe contener batch_size * seq_len elementos",
            ));
        }
        if targets.iter().any(|&id| id as usize >= self.vocab_size) {
            return Err(Error::new("Target token ID fuera del vocabulario"));
        }
        let valid_positions = match mask {
            Some(values) => {
                if values.len() != positions {
                    return Err(Error::new(
                        "mask debe contener batch_size * seq_len elementos",
                    ));
                }
                if values.iter().any(|&value| value > 1) {
                    return Err(Error::new("Los valores de la máscara deben ser 0 o 1"));
                }
                values.iter().filter(|&&value| value != 0).count()
            }
            None => positions,
        };
        if valid_positions == 0 {
            return Err(Error::new("Se requiere al menos una posición válida"));
        }
        if self.gradients.len() != self.parameter_count_refs() {
            return Err(Error::new(
                "El estado de gradientes CUDA no coincide con el modelo",
            ));
        }
        let mask_tensor = match mask {
            Some(values) => Some(backend.upload_mask(values)?),
            None => None,
        };

        if cycles > 1
            || self.topology.prelude_layers() != 0
            || self.topology.coda_layers() != 0
            || self.topology.core_layers() != self.blocks.len()
        {
            return self.backward_checkpointed(
                backend,
                token_ids,
                batch_size,
                seq_len,
                targets,
                mask_tensor.as_ref(),
                valid_positions,
                cycles,
            );
        }

        let Self {
            vocab_size,
            max_seq_len,
            token_embeddings,
            positional_embeddings,
            blocks,
            final_norm_gamma,
            final_norm_beta,
            epsilon,
            output_weights,
            gradients,
            ..
        } = self;

        let embedded =
            backend.embedding_lookup_batched(token_ids, batch_size, seq_len, token_embeddings)?;
        let injection = backend.add_position_embeddings(&embedded, positional_embeddings)?;
        let mut hidden = backend.copy(&injection)?;
        let mut stages: Vec<(ActivationTape, Vec<TransformerBlockTape>)> =
            Vec::with_capacity(cycles);
        for cycle in 0..cycles {
            if cycle > 0 {
                hidden = backend.add(&hidden, &injection)?;
            }
            let mut tape = ActivationTape::new();
            let mut block_tapes: Vec<TransformerBlockTape> = Vec::with_capacity(blocks.len());
            for block in blocks.iter() {
                let forward = block.forward_tape(backend, hidden, &mut tape)?;
                block_tapes.push(forward.tape);
                hidden = forward.output;
            }
            stages.push((tape, block_tapes));
        }

        let final_stage = stages.len() - 1;
        let (final_tape, _) = &mut stages[final_stage];
        let final_input = final_tape.record("gpt.final_input", hidden);
        let features = backend.layer_norm_last_dim(
            final_tape.get(final_input)?,
            final_norm_gamma,
            final_norm_beta,
            *epsilon,
        )?;
        let features = final_tape.record("gpt.features", features);
        let logits = backend.linear(final_tape.get(features)?, output_weights)?;
        let (loss, logits_gradient) =
            backend.cross_entropy(&logits, targets, mask_tensor.as_ref(), valid_positions)?;

        let (features_gradient, output_weights_gradient) =
            backend.linear_backward(final_tape.get(features)?, output_weights, &logits_gradient)?;
        let (final_input_gradient, final_gamma_gradient, final_beta_gradient) = backend
            .layer_norm_backward_last_dim(
                final_tape.get(final_input)?,
                final_norm_gamma,
                &features_gradient,
                *epsilon,
            )?;
        let mut hidden_gradient = final_input_gradient;

        let embedding_dim = token_embeddings.shape()[1];
        let mut injection_gradient = backend.zeros([batch_size, seq_len, embedding_dim])?;
        for stage_index in (0..stages.len()).rev() {
            let (tape, block_tapes) = &stages[stage_index];
            for (block_index, block) in blocks.iter().enumerate().rev() {
                let (input_gradient, block_gradients) =
                    block.backward(backend, tape, &block_tapes[block_index], &hidden_gradient)?;
                hidden_gradient = input_gradient;
                let base = 2 + block_parameter_offset(blocks, block_index);
                accumulate(backend, gradients, base, &block_gradients.norm1_gamma)?;
                accumulate(backend, gradients, base + 1, &block_gradients.norm1_beta)?;
                accumulate(backend, gradients, base + 2, &block_gradients.norm2_gamma)?;
                accumulate(backend, gradients, base + 3, &block_gradients.norm2_beta)?;
                accumulate(backend, gradients, base + 4, &block_gradients.q_weights)?;
                accumulate(backend, gradients, base + 5, &block_gradients.k_weights)?;
                accumulate(backend, gradients, base + 6, &block_gradients.v_weights)?;
                accumulate(
                    backend,
                    gradients,
                    base + 7,
                    &block_gradients.output_weights,
                )?;
                accumulate(backend, gradients, base + 8, &block_gradients.fc1_weights)?;
                accumulate(backend, gradients, base + 9, &block_gradients.fc2_weights)?;
            }
            if stage_index > 0 {
                backend.add_assign(&mut injection_gradient, &hidden_gradient)?;
            }
        }
        let embedding_gradient = backend.add(&hidden_gradient, &injection_gradient)?;
        let (token_gradient, position_gradient) = backend.embedding_backward(
            token_ids,
            &embedding_gradient,
            *vocab_size,
            *max_seq_len,
            embedding_dim,
        )?;
        accumulate(backend, gradients, 0, &token_gradient)?;
        accumulate(backend, gradients, 1, &position_gradient)?;

        let final_base = 2 + total_block_parameters(blocks);
        accumulate(backend, gradients, final_base, &final_gamma_gradient)?;
        accumulate(backend, gradients, final_base + 1, &final_beta_gradient)?;
        accumulate(backend, gradients, final_base + 2, &output_weights_gradient)?;
        Ok(loss)
    }

    /// Copia explícitamente los parámetros GPU al GPT host para checkpointing.
    /// No debe llamarse dentro del bucle de entrenamiento (provoca D2H por paso).
    pub fn copy_parameters_to_cpu(&self, backend: &CudaBackend, model: &mut GPT) -> Result<()> {
        if model.parameter_count_refs() != self.parameter_count_refs() {
            return Err(Error::new(
                "El número de parámetros del GPT no coincide con el modelo CUDA",
            ));
        }
        for index in 0..model.parameter_count_refs() {
            let (parameter, _) = self
                .parameter(index)
                .ok_or_else(|| Error::new(format!("Parámetro CUDA {index} inexistente")))?;
            let restored = backend.to_host(parameter)?;
            let (host_parameter, _) = model
                .parameter_mut(index)
                .ok_or_else(|| Error::new(format!("Parámetro host {index} inexistente")))?;
            if host_parameter.shape() != restored.shape() {
                return Err(Error::new(format!(
                    "Shape incompatible al exportar el parámetro {index}"
                )));
            }
            *host_parameter = restored;
        }
        Ok(())
    }

    /// Genera tokens usando el forward CUDA y el sampler común del modelo.
    ///
    /// Esta primera versión descarga los logits de cada paso para seleccionar el
    /// token en CPU. No implementa KV cache: vuelve a evaluar el contexto completo.
    /// Así conserva exactamente las reglas de sampling existentes mientras se
    /// desarrolla la decodificación y caché residentes en GPU.
    pub fn generate(
        &self,
        backend: &CudaBackend,
        prompt: &[u32],
        config: &GenerationConfig,
    ) -> Result<Vec<u32>> {
        self.generate_with_test_time(backend, prompt, config, TestTimeConfig::default())
    }

    /// Generación CUDA con profundidad recurrente/parada adaptativa.
    pub fn generate_with_test_time(
        &self,
        backend: &CudaBackend,
        prompt: &[u32],
        config: &GenerationConfig,
        test_time: TestTimeConfig,
    ) -> Result<Vec<u32>> {
        test_time.validate()?;
        if prompt.is_empty() {
            return Err(Error::new("Generation requires a non-empty prompt"));
        }
        if prompt.iter().any(|&id| id as usize >= self.vocab_size) {
            return Err(Error::new(
                "Prompt token ID is outside the model vocabulary",
            ));
        }
        if config.max_new_tokens == 0 {
            return Ok(Vec::new());
        }

        if test_time.enabled() {
            self.generate_recomputing(backend, prompt, config, test_time)
        } else {
            self.generate_cached(backend, prompt, config)
        }
    }

    fn sample_on_gpu(
        &self,
        backend: &CudaBackend,
        logits: &CudaTensor,
        workspace: &mut CudaSamplingWorkspace,
        context: &[u32],
        config: &GenerationConfig,
        step: u64,
    ) -> Result<u32> {
        backend.sample_token_with(
            logits,
            workspace,
            context,
            config.repetition_penalty,
            config.repetition_window,
            config.temperature,
            config.strategy == crate::gpt::SamplingStrategy::Greedy,
            config.top_k,
            u64::from(config.seed),
            step,
        )
    }

    fn stop_id(&self, config: &GenerationConfig) -> u32 {
        match config.stop_condition {
            StopCondition::EndOfTurn => crate::tokenizer::EOT_ID,
            StopCondition::EndOfConversation => crate::tokenizer::END_ID,
        }
    }

    fn generate_recomputing(
        &self,
        backend: &CudaBackend,
        prompt: &[u32],
        config: &GenerationConfig,
        test_time: TestTimeConfig,
    ) -> Result<Vec<u32>> {
        let mut context = prompt.to_vec();
        let mut generated = Vec::with_capacity(config.max_new_tokens);
        let mut sampler = backend.sampling_workspace(self.max_seq_len)?;
        for step in 0..config.max_new_tokens {
            if context.len() > self.max_seq_len {
                let excess = context.len() - self.max_seq_len;
                context.drain(..excess);
            }
            let (logits, _) =
                self.forward_with_test_time(backend, &context, 1, context.len(), test_time)?;
            let next = self.sample_on_gpu(
                backend,
                &logits,
                &mut sampler,
                &context,
                config,
                step as u64,
            )?;
            context.push(next);
            generated.push(next);
            if next == self.stop_id(config) {
                break;
            }
        }
        Ok(generated)
    }

    fn generate_cached(
        &self,
        backend: &CudaBackend,
        prompt: &[u32],
        config: &GenerationConfig,
    ) -> Result<Vec<u32>> {
        let mut context = prompt.to_vec();
        if context.len() > self.max_seq_len {
            let excess = context.len() - self.max_seq_len;
            context.drain(..excess);
        }
        let mut cache = self.new_kv_cache(backend, 1)?;
        let mut logits = self.forward_cached(backend, &context, 1, context.len(), &mut cache)?;
        let mut generated = Vec::with_capacity(config.max_new_tokens);
        let mut sampler = backend.sampling_workspace(self.max_seq_len)?;
        for step in 0..config.max_new_tokens {
            let next = self.sample_on_gpu(
                backend,
                &logits,
                &mut sampler,
                &context,
                config,
                step as u64,
            )?;
            context.push(next);
            generated.push(next);
            if next == self.stop_id(config) {
                break;
            }
            if context.len() > self.max_seq_len {
                let excess = context.len() - self.max_seq_len;
                context.drain(..excess);
                cache = self.new_kv_cache(backend, 1)?;
                logits = self.forward_cached(backend, &context, 1, context.len(), &mut cache)?;
            } else {
                let token = *context.last().expect("el contexto acaba de crecer");
                logits = self.forward_cached(backend, &[token], 1, 1, &mut cache)?;
            }
        }
        Ok(generated)
    }

    /// Descarga explícitamente logits para decodificación host o comparación CPU.
    pub fn logits_to_host(&self, backend: &CudaBackend, logits: &CudaTensor) -> Result<Tensor> {
        backend.to_host(logits)
    }
}

fn accumulate(
    backend: &CudaBackend,
    gradients: &mut [CudaTensor],
    index: usize,
    value: &CudaTensor,
) -> Result<()> {
    let target = gradients
        .get_mut(index)
        .ok_or_else(|| Error::new(format!("Índice de gradiente CUDA fuera de rango: {index}")))?;
    backend.add_assign(target, value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpt::{SamplingStrategy, GPT};

    #[test]
    fn cuda_bf16_inference_matches_fp32_logits_within_tolerance_when_cuda_is_available() {
        let runtime = match super::super::CudaRuntime::discover() {
            Ok(runtime) => runtime,
            Err(_) => return,
        };
        let backend = CudaBackend::new(&runtime, 0).expect("CUDA backend");
        let model = GPT::new(64, 32, 4, 2, 64, 32, 17, 1.0e-5).unwrap();
        let fp32_model = CudaGPT::from_cpu(&backend, &model).unwrap();
        let mut bf16_model = CudaGPT::from_cpu_with_precision(&backend, &model, true).unwrap();
        let tokens = [1u32, 5, 9, 3, 7, 2];
        let mut fp32_cache = fp32_model.new_kv_cache(&backend, 1).unwrap();
        let mut bf16_cache = bf16_model.new_kv_cache(&backend, 1).unwrap();
        let fp32_logits = fp32_model
            .forward_cached(&backend, &tokens, 1, tokens.len(), &mut fp32_cache)
            .unwrap();
        let bf16_logits = bf16_model
            .forward_cached(&backend, &tokens, 1, tokens.len(), &mut bf16_cache)
            .unwrap();
        let fp32_logits = backend.to_host(&fp32_logits).unwrap();
        let bf16_logits = backend.to_host(&bf16_logits).unwrap();
        let mut maximum = 0.0f32;
        for (left, right) in fp32_logits.data().iter().zip(bf16_logits.data()) {
            maximum = maximum.max((left - right).abs());
        }
        assert!(
            maximum < 0.1,
            "diferencia BF16/FP32 demasiado alta: {maximum}"
        );
        assert!(bf16_model
            .backward(&backend, &tokens, 1, tokens.len(), &tokens, None)
            .is_err());
    }

    #[test]
    fn cuda_sampling_is_deterministic_and_greedy_matches_argmax_when_cuda_is_available() {
        let runtime = match super::super::CudaRuntime::discover() {
            Ok(runtime) => runtime,
            Err(_) => return,
        };
        let backend = CudaBackend::new(&runtime, 0).expect("CUDA backend");
        let model = GPT::new(32, 8, 2, 2, 16, 8, 31, 1.0e-5).unwrap();
        let gpu_model = CudaGPT::from_cpu(&backend, &model).unwrap();
        let tokens = [1u32, 4, 7, 2];
        let mut cache = gpu_model.new_kv_cache(&backend, 1).unwrap();
        let logits = gpu_model
            .forward_cached(&backend, &tokens, 1, tokens.len(), &mut cache)
            .unwrap();
        let host = backend.to_host(&logits).unwrap();
        let vocab = gpu_model.vocab_size;
        let row = host.data().len() - vocab;
        let expected = host.data()[row..]
            .iter()
            .enumerate()
            .max_by(|left, right| left.1.partial_cmp(right.1).unwrap())
            .map(|(index, _)| index as u32)
            .unwrap();
        let greedy = backend
            .sample_token(&logits, &tokens, 1.0, 0, 1.0, true, 0, 7, 0)
            .unwrap();
        assert_eq!(greedy, expected);

        let first = backend
            .sample_token(&logits, &tokens, 1.0, 0, 0.8, false, 8, 123, 3)
            .unwrap();
        let second = backend
            .sample_token(&logits, &tokens, 1.0, 0, 0.8, false, 8, 123, 3)
            .unwrap();
        assert_eq!(first, second);
        assert!((first as usize) < vocab);
    }

    #[test]
    fn cuda_kv_cache_matches_cpu_incremental_when_cuda_is_available() {
        let runtime = match super::super::CudaRuntime::discover() {
            Ok(runtime) => runtime,
            Err(_) => return,
        };
        let backend = CudaBackend::new(&runtime, 0).expect("CUDA backend");
        let model = GPT::new(32, 8, 2, 2, 16, 8, 99, 1.0e-5).unwrap();
        let gpu_model = CudaGPT::from_cpu(&backend, &model).unwrap();
        let tokens = [1u32, 4, 7, 2, 9];
        let cpu_logits = model.forward(&tokens, 1, tokens.len()).unwrap();

        let mut cache = gpu_model.new_kv_cache(&backend, 1).unwrap();
        let prefill = gpu_model
            .forward_cached(&backend, &tokens, 1, tokens.len(), &mut cache)
            .unwrap();
        let prefill = gpu_model.logits_to_host(&backend, &prefill).unwrap();
        let prefill_worst = cpu_logits
            .data()
            .iter()
            .zip(prefill.data())
            .map(|(cpu, gpu)| (cpu - gpu).abs())
            .fold(0.0f32, f32::max);
        assert!(
            prefill_worst < 2.0e-4,
            "prefill cacheado difiere del CPU en {prefill_worst}"
        );
        assert_eq!(cache.len(), tokens.len());

        let mut incremental = gpu_model.new_kv_cache(&backend, 1).unwrap();
        gpu_model
            .forward_cached(&backend, &tokens[..2], 1, 2, &mut incremental)
            .unwrap();
        let mut logits = gpu_model
            .forward_cached(&backend, &tokens[2..3], 1, 1, &mut incremental)
            .unwrap();
        for &token in &tokens[3..] {
            logits = gpu_model
                .forward_cached(&backend, &[token], 1, 1, &mut incremental)
                .unwrap();
        }
        let logits = gpu_model.logits_to_host(&backend, &logits).unwrap();
        let vocabulary = gpu_model.vocab_size;
        let worst = logits
            .data()
            .iter()
            .zip(&cpu_logits.data()[(tokens.len() - 1) * vocabulary..tokens.len() * vocabulary])
            .map(|(gpu, cpu)| (gpu - cpu).abs())
            .fold(0.0f32, f32::max);
        assert!(
            worst < 2.0e-4,
            "decodificación cacheada incremental difiere en {worst}"
        );
    }

    #[test]
    fn cuda_test_time_cycles_match_cpu_when_cuda_is_available() {
        let runtime = match super::super::CudaRuntime::discover() {
            Ok(runtime) => runtime,
            Err(_) => return,
        };
        let backend = CudaBackend::new(&runtime, 0).expect("CUDA backend");
        let model = GPT::new(32, 8, 2, 2, 16, 8, 99, 1.0e-5).unwrap();
        let gpu_model = CudaGPT::from_cpu(&backend, &model).unwrap();
        let tokens = [1u32, 4, 7, 2];
        let test_time = TestTimeConfig {
            extra_cycles: 2,
            halt_tolerance: 0.0,
        };
        let (cpu_logits, cpu_cycles) = model
            .forward_with_test_time(&tokens, 1, tokens.len(), test_time)
            .unwrap();
        let (gpu_logits, gpu_cycles) = gpu_model
            .forward_with_test_time(&backend, &tokens, 1, tokens.len(), test_time)
            .unwrap();
        let gpu_logits = gpu_model.logits_to_host(&backend, &gpu_logits).unwrap();
        assert_eq!(cpu_cycles, 3);
        assert_eq!(gpu_cycles, cpu_cycles);
        let worst = cpu_logits
            .data()
            .iter()
            .zip(gpu_logits.data())
            .map(|(cpu, gpu)| (cpu - gpu).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 2.0e-4, "logits TTC CPU/CUDA difieren en {worst}");

        let halt = TestTimeConfig {
            extra_cycles: 8,
            halt_tolerance: 1.0e9,
        };
        let (_, cpu_cycles) = model
            .forward_with_test_time(&tokens, 1, tokens.len(), halt)
            .unwrap();
        let (_, gpu_cycles) = gpu_model
            .forward_with_test_time(&backend, &tokens, 1, tokens.len(), halt)
            .unwrap();
        assert_eq!(cpu_cycles, 2);
        assert_eq!(gpu_cycles, cpu_cycles);
    }

    #[test]
    fn cuda_softmax_entropy_matches_cpu_when_cuda_is_available() {
        let runtime = match super::super::CudaRuntime::discover() {
            Ok(runtime) => runtime,
            Err(_) => return,
        };
        let backend = CudaBackend::new(&runtime, 0).expect("CUDA backend");
        let model = GPT::new(32, 8, 2, 2, 16, 8, 77, 1.0e-5).unwrap();
        let gpu_model = CudaGPT::from_cpu(&backend, &model).unwrap();
        let tokens = [1u32, 4, 7, 2, 9];
        let mask = [1u8; 5];
        let cpu_logits = model.forward(&tokens, 1, tokens.len()).unwrap();
        let expected = crate::loss::mean_softmax_entropy(&cpu_logits, &mask).unwrap();
        let actual = gpu_model
            .softmax_entropy(&backend, &tokens, 1, tokens.len(), Some(&mask))
            .unwrap();
        assert!(
            (expected - actual).abs() < 1.0e-4,
            "entropía CPU {expected} != CUDA {actual}"
        );
    }

    #[test]
    fn complete_gpt_forward_matches_cpu_when_cuda_is_available() {
        let runtime = match super::super::CudaRuntime::discover() {
            Ok(runtime) => runtime,
            Err(_) => return,
        };
        let backend = CudaBackend::new(&runtime, 0).expect("CUDA backend");
        let model = GPT::new(32, 8, 2, 2, 16, 8, 2026, 1.0e-5).unwrap();
        let token_ids = [1u32, 4, 7, 2, 9];
        let expected = model.forward(&token_ids, 1, token_ids.len()).unwrap();
        let gpu_model = CudaGPT::from_cpu(&backend, &model).unwrap();
        let logits = gpu_model
            .forward(&backend, &token_ids, 1, token_ids.len())
            .unwrap();
        let actual = gpu_model.logits_to_host(&backend, &logits).unwrap();
        backend.synchronize().unwrap();

        assert_eq!(actual.shape(), expected.shape());
        for (got, want) in actual.data().iter().zip(expected.data()) {
            assert!((got - want).abs() < 2.0e-3, "CUDA {got} != CPU {want}");
        }
    }

    #[test]
    fn complete_gpt_forward_rejects_invalid_sequence_length_when_cuda_is_available() {
        let runtime = match super::super::CudaRuntime::discover() {
            Ok(runtime) => runtime,
            Err(_) => return,
        };
        let backend = CudaBackend::new(&runtime, 0).unwrap();
        let model = GPT::new(16, 8, 2, 1, 16, 4, 9, 1.0e-5).unwrap();
        let gpu_model = CudaGPT::from_cpu(&backend, &model).unwrap();
        assert!(gpu_model.forward(&backend, &[1, 2, 3, 4, 5], 1, 5).is_err());
    }
    #[test]
    fn complete_gpt_backward_matches_cpu_when_cuda_is_available() {
        let runtime = match super::super::CudaRuntime::discover() {
            Ok(runtime) => runtime,
            Err(_) => return,
        };
        let backend = CudaBackend::new(&runtime, 0).expect("CUDA backend");
        let mut model = GPT::new(32, 8, 2, 2, 16, 8, 2026, 1.0e-5).unwrap();
        let tokens = [1u32, 4, 7, 2, 9, 3, 5];
        let inputs = &tokens[..tokens.len() - 1];
        let targets = &tokens[1..];
        let cpu_loss = model
            .backward(inputs, 1, inputs.len(), targets, &[])
            .unwrap();
        let mut gpu_model = CudaGPT::from_cpu(&backend, &model).unwrap();
        let gpu_loss = gpu_model
            .backward(&backend, inputs, 1, inputs.len(), targets, None)
            .unwrap();
        backend.synchronize().unwrap();
        assert!(
            (cpu_loss - gpu_loss).abs() < 1.0e-3,
            "pérdida CPU {cpu_loss} != CUDA {gpu_loss}"
        );

        let mut worst = (String::new(), 0.0f32);
        for index in 0..model.parameter_count_refs() {
            let (name, _) = model.parameter_spec(index).unwrap();
            let (_, cpu_gradient) = model.parameter(index).unwrap();
            let actual = backend
                .to_host(gpu_model.gradient(index).expect("gradiente CUDA"))
                .unwrap();
            assert_eq!(actual.shape(), cpu_gradient.shape(), "{name}");
            for (got, want) in actual.data().iter().zip(cpu_gradient.data()) {
                let difference = (got - want).abs();
                if difference > worst.1 {
                    worst = (name.clone(), difference);
                }
            }
        }
        assert!(
            worst.1 < 2.0e-4,
            "gradiente {} difiere en {}",
            worst.0,
            worst.1
        );
    }

    #[test]
    fn cuda_recurrent_backward_matches_cpu_when_cuda_is_available() {
        let runtime = match super::super::CudaRuntime::discover() {
            Ok(runtime) => runtime,
            Err(_) => return,
        };
        let backend = CudaBackend::new(&runtime, 0).expect("CUDA backend");
        let mut model = GPT::new(32, 8, 2, 2, 16, 8, 2027, 1.0e-5).unwrap();
        let tokens = [1u32, 4, 7, 2, 9, 3, 5];
        let inputs = &tokens[..tokens.len() - 1];
        let targets = &tokens[1..];
        let cpu_loss = model
            .backward_with_cycles(inputs, 1, inputs.len(), targets, &[], 3)
            .unwrap();
        let mut gpu_model = CudaGPT::from_cpu(&backend, &model).unwrap();
        let gpu_loss = gpu_model
            .backward_with_cycles(&backend, inputs, 1, inputs.len(), targets, None, 3)
            .unwrap();
        backend.synchronize().unwrap();
        assert!(
            (cpu_loss - gpu_loss).abs() < 2.0e-3,
            "pérdida recurrente CPU {cpu_loss} != CUDA {gpu_loss}"
        );
        let mut worst = (String::new(), 0.0f32);
        for index in 0..model.parameter_count_refs() {
            let (name, _) = model.parameter_spec(index).unwrap();
            let (_, cpu_gradient) = model.parameter(index).unwrap();
            let actual = backend
                .to_host(gpu_model.gradient(index).expect("gradiente CUDA"))
                .unwrap();
            for (got, want) in actual.data().iter().zip(cpu_gradient.data()) {
                let difference = (got - want).abs();
                if difference > worst.1 {
                    worst = (name.clone(), difference);
                }
            }
        }
        assert!(
            worst.1 < 5.0e-4,
            "gradiente recurrente {} difiere en {}",
            worst.0,
            worst.1
        );
    }

    #[test]
    fn cuda_prelude_core_coda_forward_and_backward_match_cpu_when_available() {
        let runtime = match super::super::CudaRuntime::discover() {
            Ok(runtime) => runtime,
            Err(error) => {
                eprintln!("SKIP CUDA Prelude/Core/Coda parity test: {error}");
                return;
            }
        };
        eprintln!("Running CUDA Prelude/Core/Coda forward/backward parity test");
        let backend = CudaBackend::new(&runtime, 0).expect("CUDA backend");
        let mut model = GPT::new(32, 8, 2, 4, 16, 8, 2028, 1.0e-5).unwrap();
        model
            .set_looped_topology(crate::looped::LoopedTopology::new(1, 2, 1, 4).unwrap())
            .unwrap();

        let tokens = [1u32, 4, 7, 2, 9, 3, 5];
        let inputs = &tokens[..tokens.len() - 1];
        let targets = &tokens[1..];
        let (cpu_logits, cpu_cycles) = model
            .forward_with_test_time(
                inputs,
                1,
                inputs.len(),
                TestTimeConfig {
                    extra_cycles: 2,
                    halt_tolerance: 0.0,
                },
            )
            .unwrap();
        let gpu_model = CudaGPT::from_cpu(&backend, &model).unwrap();
        let (gpu_logits, gpu_cycles) = gpu_model
            .forward_with_test_time(
                &backend,
                inputs,
                1,
                inputs.len(),
                TestTimeConfig {
                    extra_cycles: 2,
                    halt_tolerance: 0.0,
                },
            )
            .unwrap();
        assert_eq!(cpu_cycles, gpu_cycles);
        let gpu_logits = backend.to_host(&gpu_logits).unwrap();
        for (cpu, gpu) in cpu_logits.data().iter().zip(gpu_logits.data()) {
            assert!((cpu - gpu).abs() < 2.0e-3, "logits CPU {cpu} != CUDA {gpu}");
        }

        let cpu_loss = model
            .backward_with_cycles(inputs, 1, inputs.len(), targets, &[], 3)
            .unwrap();
        let mut gpu_model = CudaGPT::from_cpu(&backend, &model).unwrap();
        let gpu_loss = gpu_model
            .backward_with_cycles(&backend, inputs, 1, inputs.len(), targets, None, 3)
            .unwrap();
        backend.synchronize().unwrap();
        assert!(
            (cpu_loss - gpu_loss).abs() < 2.0e-3,
            "pérdida Prelude/Core/Coda CPU {cpu_loss} != CUDA {gpu_loss}"
        );
        let mut worst = (String::new(), 0.0f32);
        for index in 0..model.parameter_count_refs() {
            let (name, _) = model.parameter_spec(index).unwrap();
            let (_, cpu_gradient) = model.parameter(index).unwrap();
            let actual = backend
                .to_host(gpu_model.gradient(index).expect("gradiente CUDA"))
                .unwrap();
            for (got, want) in actual.data().iter().zip(cpu_gradient.data()) {
                let difference = (got - want).abs();
                if difference > worst.1 {
                    worst = (name.clone(), difference);
                }
            }
        }
        assert!(
            worst.1 < 7.0e-4,
            "gradiente Prelude/Core/Coda {} difiere en {}",
            worst.0,
            worst.1
        );
        eprintln!("CUDA Prelude/Core/Coda parity test passed");
    }

    #[test]
    fn cuda_generation_matches_cpu_greedy_when_cuda_is_available() {
        let runtime = match super::super::CudaRuntime::discover() {
            Ok(runtime) => runtime,
            Err(_) => return,
        };
        let backend = CudaBackend::new(&runtime, 0).expect("CUDA backend");
        let model = GPT::new(32, 8, 2, 2, 16, 8, 2026, 1.0e-5).unwrap();
        let prompt = [1u32, 4, 7];
        let config = GenerationConfig {
            max_new_tokens: 3,
            strategy: SamplingStrategy::Greedy,
            ..GenerationConfig::default()
        };
        let expected = model.generate(&prompt, &config).unwrap();
        let gpu_model = CudaGPT::from_cpu(&backend, &model).unwrap();
        let actual = gpu_model.generate(&backend, &prompt, &config).unwrap();
        assert_eq!(actual, expected);
    }
}
