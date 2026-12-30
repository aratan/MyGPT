//! Backend tensorial CUDA residente en VRAM.
//!
//! Mantiene shape en host y datos FP32 en un CudaBuffer. Las operaciones
//! elementwise, reducciones, softmax, LayerNorm y matmul no descargan resultados
//! a RAM. La descarga solo ocurre mediante to_host() de forma explícita.

use super::cublas::CudaBlas;
use super::kernels::CudaKernelModule;
use super::{CudaBf16Buffer, CudaBuffer, CudaContext, CudaMemorySnapshot, CudaRuntime, Error, Result};
use crate::tensor::Tensor;

/// Tensor BF16 residente en VRAM, usado para copias de cómputo de pesos.
pub struct CudaBf16Tensor {
    shape: Vec<usize>,
    buffer: CudaBf16Buffer,
}

impl CudaBf16Tensor {
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn len(&self) -> usize {
        self.buffer.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buffer.is_empty()
    }
}

/// Tensor denso FP32 residente en VRAM.
pub struct CudaTensor {
    shape: Vec<usize>,
    buffer: CudaBuffer,
}

impl CudaTensor {
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn len(&self) -> usize {
        self.buffer.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buffer.is_empty()
    }
}

/// Activaciones de atención conservadas para el backward.
pub struct CudaAttentionActivations {
    pub queries: CudaTensor,
    pub keys: CudaTensor,
    pub values: CudaTensor,
    /// Salida de atención fusionada [batch, seq, embedding], entrada de Wo.
    pub context: CudaTensor,
    pub output: CudaTensor,
}

/// Backend GPU inicial. El contexto, módulos y handle cuBLAS viven durante
/// toda la vida del backend; los tensores mantienen el contexto vivo también.
pub struct CudaBackend {
    context: CudaContext,
    kernels: CudaKernelModule,
    blas: CudaBlas<'static>,
}

impl CudaBackend {
    /// Detecta arquitectura, crea contexto y compila los kernels integrados.
    pub fn new(runtime: &CudaRuntime, ordinal: usize) -> Result<Self> {
        let device = runtime.device(ordinal)?;
        let architecture = format!("compute_{}{}", device.compute_major, device.compute_minor);
        let context = runtime.create_context(ordinal)?;
        let kernels = CudaKernelModule::compile_builtin_ops(&context, &architecture)?;
        let blas = context.create_blas()?;
        Ok(Self {
            context,
            kernels,
            blas,
        })
    }

    /// Snapshot de VRAM global y buffers vivos/retendidos por este backend.
    pub fn memory_snapshot(&self) -> Result<CudaMemorySnapshot> {
        self.context.memory_snapshot()
    }

    /// Sube un tensor CPU a VRAM. No conserva una copia host.
    pub fn upload(&self, tensor: &Tensor) -> Result<CudaTensor> {
        let shape = tensor.shape().to_vec();
        let count = checked_numel(&shape)?;
        if count != tensor.size() {
            return Err(Error::new(
                "La forma del tensor no coincide con su almacenamiento",
            ));
        }
        let mut buffer = self.context.allocate_f32(count)?;
        buffer.copy_from_host(tensor.data())?;
        Ok(CudaTensor { shape, buffer })
    }

    /// Descarga explícitamente un tensor CUDA al tipo Tensor CPU.
    pub fn to_host(&self, tensor: &CudaTensor) -> Result<Tensor> {
        Tensor::new(tensor.shape.clone(), tensor.buffer.copy_to_host()?)
    }

    /// Reserva un tensor CUDA inicializado a cero.
    /// Reserva un buffer FP32 del tamaño indicado.
    pub fn allocate_f32(&self, len: usize) -> Result<CudaBuffer> {
        self.context.allocate_f32(len)
    }

    pub fn zeros(&self, shape: impl Into<Vec<usize>>) -> Result<CudaTensor> {
        let shape = shape.into();
        let count = checked_numel(&shape)?;
        let mut buffer = self.context.allocate_f32(count)?;
        buffer.copy_from_host(&vec![0.0; count])?;
        Ok(CudaTensor { shape, buffer })
    }

    /// Embedding lookup GPU; los IDs se validan en CPU y la tabla permanece en VRAM.
    pub fn embedding_lookup(&self, ids: &[u32], table: &CudaTensor) -> Result<CudaTensor> {
        if table.shape.len() != 2 {
            return Err(Error::new(
                "La tabla de embeddings debe tener shape [vocab, dim]",
            ));
        }
        let vocab = table.shape[0];
        let dim = table.shape[1];
        let buffer =
            self.kernels
                .embedding_lookup(&self.context, ids, &table.buffer, vocab, dim, None)?;
        Ok(CudaTensor {
            shape: vec![ids.len(), dim],
            buffer,
        })
    }

    /// Lookup con shape de secuencia [batch, seq_len, embedding_dim].
    pub fn embedding_lookup_batched(
        &self,
        ids: &[u32],
        batch_size: usize,
        seq_len: usize,
        table: &CudaTensor,
    ) -> Result<CudaTensor> {
        let expected = batch_size
            .checked_mul(seq_len)
            .ok_or_else(|| Error::new("Dimensiones batch/seq fuera de rango"))?;
        if batch_size == 0 || seq_len == 0 || ids.len() != expected {
            return Err(Error::new("Los IDs no coinciden con batch_size * seq_len"));
        }
        let mut output = self.embedding_lookup(ids, table)?;
        output.shape = vec![batch_size, seq_len, table.shape[1]];
        Ok(output)
    }

    /// Proyección lineal sobre la última dimensión de entradas rank-2 o rank-3.
    /// Los pesos usan layout row-major [in_features, out_features].
    pub fn linear(&self, input: &CudaTensor, weights: &CudaTensor) -> Result<CudaTensor> {
        if !(input.shape.len() == 2 || input.shape.len() == 3) || weights.shape.len() != 2 {
            return Err(Error::new(
                "linear CUDA requiere input rank 2/3 y pesos rank 2",
            ));
        }
        let input_features = *input
            .shape
            .last()
            .ok_or_else(|| Error::new("Input vacío"))?;
        if weights.shape[0] != input_features {
            return Err(Error::new("Dimensiones incompatibles en linear CUDA"));
        }
        let rows = input.len() / input_features;
        let output_features = weights.shape[1];
        let output = self.context.allocate_f32(
            rows.checked_mul(output_features)
                .ok_or_else(|| Error::new("Salida linear fuera de rango"))?,
        )?;
        let mut result = CudaTensor {
            shape: vec![rows, output_features],
            buffer: output,
        };
        self.blas.matmul_row_major(
            &input.buffer,
            &weights.buffer,
            &mut result.buffer,
            rows,
            input_features,
            output_features,
        )?;
        if input.shape.len() == 3 {
            result.shape = vec![input.shape[0], input.shape[1], output_features];
        }
        Ok(result)
    }

    /// Convierte un tensor FP32 a una copia BF16 en VRAM.
    pub fn to_bf16(&self, input: &CudaTensor) -> Result<CudaBf16Tensor> {
        let buffer = self.context.allocate_bf16(input.len())?;
        self.kernels
            .f32_to_bf16(&input.buffer, &buffer, input.len(), None)?;
        Ok(CudaBf16Tensor {
            shape: input.shape.clone(),
            buffer,
        })
    }

    /// Sube un tensor CPU como copia BF16 (pesos maestros siguen en FP32).
    pub fn upload_bf16(&self, tensor: &Tensor) -> Result<CudaBf16Tensor> {
        let shape = tensor.shape().to_vec();
        let count = checked_numel(&shape)?;
        let mut buffer = self.context.allocate_bf16(count)?;
        let values: Vec<u16> = tensor
            .data()
            .iter()
            .map(|&value| bf16_round(value))
            .collect();
        buffer.copy_from_host(&values)?;
        Ok(CudaBf16Tensor { shape, buffer })
    }

    /// Proyección lineal BF16 con acumulación y salida FP32.
    pub fn linear_bf16(&self, input: &CudaTensor, weights: &CudaBf16Tensor) -> Result<CudaTensor> {
        let quantized = self.to_bf16(input)?;
        self.linear_bf16_input(&quantized, weights)
    }

    /// Proyección lineal reutilizando una entrada ya convertida a BF16.
    pub fn linear_bf16_input(
        &self,
        input: &CudaBf16Tensor,
        weights: &CudaBf16Tensor,
    ) -> Result<CudaTensor> {
        if !(input.shape.len() == 2 || input.shape.len() == 3) || weights.shape.len() != 2 {
            return Err(Error::new(
                "linear BF16 requiere input rank 2/3 y pesos rank 2",
            ));
        }
        let input_features = *input
            .shape
            .last()
            .ok_or_else(|| Error::new("Input BF16 vacío"))?;
        if weights.shape[0] != input_features {
            return Err(Error::new("Dimensiones incompatibles en linear BF16"));
        }
        let rows = input.len() / input_features;
        let output_features = weights.shape[1];
        let mut result = CudaTensor {
            shape: vec![rows, output_features],
            buffer: self.context.allocate_f32(
                rows.checked_mul(output_features)
                    .ok_or_else(|| Error::new("Salida linear BF16 fuera de rango"))?,
            )?,
        };
        self.blas.matmul_bf16_row_major_stored(
            &input.buffer,
            &weights.buffer,
            &mut result.buffer,
            rows,
            input_features,
            input_features,
            output_features,
            false,
            false,
        )?;
        if input.shape.len() == 3 {
            result.shape = vec![input.shape[0], input.shape[1], output_features];
        }
        Ok(result)
    }

    /// Proyección lineal con bias sobre la última dimensión.
    pub fn linear_with_bias(
        &self,
        input: &CudaTensor,
        weights: &CudaTensor,
        bias: &CudaTensor,
    ) -> Result<CudaTensor> {
        if weights.shape.len() != 2 || bias.shape != [weights.shape[1]] {
            return Err(Error::new("Bias debe tener shape [out_features]"));
        }
        let projected = self.linear(input, weights)?;
        let mut output = self.allocate_like(&projected)?;
        let rows = projected.len() / weights.shape[1];
        self.kernels.add_bias_last_dim(
            &projected.buffer,
            &bias.buffer,
            &mut output.buffer,
            rows,
            weights.shape[1],
            None,
        )?;
        Ok(output)
    }

    /// Añade embeddings posicionales a activaciones [batch, seq_len, dim].
    pub fn add_position_embeddings(
        &self,
        hidden: &CudaTensor,
        positions: &CudaTensor,
    ) -> Result<CudaTensor> {
        if hidden.shape.len() != 3
            || positions.shape.len() != 2
            || hidden.shape[1] > positions.shape[0]
            || hidden.shape[2] != positions.shape[1]
        {
            return Err(Error::new(
                "Se requieren activaciones [batch, seq_len, dim] y posiciones [seq_len, dim]",
            ));
        }
        let mut output = self.allocate_like(hidden)?;
        self.kernels.add_position_embeddings(
            &hidden.buffer,
            &positions.buffer,
            &mut output.buffer,
            hidden.shape[0],
            hidden.shape[1],
            hidden.shape[2],
            None,
        )?;
        Ok(output)
    }

    /// Embeddings posicionales desde una posición absoluta (decodificación incremental).
    pub fn add_position_embeddings_at(
        &self,
        hidden: &CudaTensor,
        positions: &CudaTensor,
        position_offset: usize,
    ) -> Result<CudaTensor> {
        if hidden.shape.len() != 3
            || positions.shape.len() != 2
            || hidden.shape[2] != positions.shape[1]
            || position_offset + hidden.shape[1] > positions.shape[0]
        {
            return Err(Error::new(
                "Se requieren activaciones [batch, seq_len, dim] y posiciones suficientes",
            ));
        }
        let mut output = self.allocate_like(hidden)?;
        self.kernels.add_position_embeddings_at(
            &hidden.buffer,
            &positions.buffer,
            &mut output.buffer,
            hidden.shape[0],
            hidden.shape[1],
            hidden.shape[2],
            position_offset,
            None,
        )?;
        Ok(output)
    }

    /// Añade K/V `[batch, heads, tokens, head_dim]` a la cache en `offset`.
    pub fn append_kv(
        &self,
        cache: &mut CudaTensor,
        source: &CudaTensor,
        offset: usize,
    ) -> Result<()> {
        if cache.shape.len() != 4 || source.shape.len() != 4 {
            return Err(Error::new(
                "La cache y las K/V deben tener shape [batch, heads, tokens, head_dim]",
            ));
        }
        let [batch, heads, tokens, head_dim] = [
            source.shape[0],
            source.shape[1],
            source.shape[2],
            source.shape[3],
        ];
        if cache.shape != [batch, heads, cache.shape[2], head_dim] {
            return Err(Error::new(
                "La forma de la cache no coincide con las K/V nuevas",
            ));
        }
        self.kernels.append_kv(
            &source.buffer,
            &mut cache.buffer,
            batch,
            heads,
            tokens,
            cache.shape[2],
            head_dim,
            offset,
            None,
        )
    }

    /// Atención causal con consultas nuevas y cache K/V `[batch, heads, capacity, head_dim]`.
    pub fn cached_attention(
        &self,
        queries: &CudaTensor,
        keys: &CudaTensor,
        values: &CudaTensor,
        offset: usize,
    ) -> Result<CudaTensor> {
        if queries.shape.len() != 4 || keys.shape.len() != 4 || values.shape != keys.shape {
            return Err(Error::new(
                "Q y cache K/V deben tener shape [batch, heads, tokens, head_dim]",
            ));
        }
        let [batch, heads, query_len, head_dim] = [
            queries.shape[0],
            queries.shape[1],
            queries.shape[2],
            queries.shape[3],
        ];
        if keys.shape[0] != batch || keys.shape[1] != heads || keys.shape[3] != head_dim {
            return Err(Error::new("La cache K/V no coincide con las consultas"));
        }
        let capacity = keys.shape[2];
        let mut output = self.allocate_like(queries)?;
        self.kernels.cached_attention(
            &queries.buffer,
            &keys.buffer,
            &values.buffer,
            &mut output.buffer,
            batch,
            heads,
            query_len,
            capacity,
            offset,
            head_dim,
            None,
        )?;
        Ok(output)
    }

    pub fn sampling_workspace(
        &self,
        max_context: usize,
    ) -> Result<super::sampling::CudaSamplingWorkspace> {
        super::sampling::CudaSamplingWorkspace::new(self, max_context)
    }

    /// Igual que `sample_token`, reutilizando contexto y salida.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_token_with(
        &self,
        logits: &CudaTensor,
        workspace: &mut super::sampling::CudaSamplingWorkspace,
        context: &[u32],
        penalty: f32,
        window: usize,
        temperature: f32,
        greedy: bool,
        top_k: usize,
        seed: u64,
        step: u64,
    ) -> Result<u32> {
        if context.len() > workspace.context.len {
            return Err(Error::new(
                "El contexto supera la capacidad del workspace de sampling",
            ));
        }
        let vocab = *logits
            .shape()
            .last()
            .ok_or_else(|| Error::new("Logits sin dimensión de vocabulario"))?;
        if vocab == 0 || logits.len() < vocab {
            return Err(Error::new("Logits incompatibles para sampling CUDA"));
        }
        let encoded: Vec<f32> = context.iter().map(|&id| f32::from_bits(id)).collect();
        workspace.context.copy_prefix_from_host(&encoded)?;
        self.kernels.sample_token(
            &logits.buffer,
            logits.len() - vocab,
            &workspace.context,
            context.len(),
            penalty,
            window,
            temperature,
            greedy,
            top_k,
            seed,
            step,
            vocab,
            &mut workspace.output,
            None,
        )?;
        let values = workspace.output.copy_to_host()?;
        Ok(values[0].to_bits())
    }

    /// Muestrea el siguiente token en GPU y devuelve solo su ID.
    ///
    /// `logits` puede contener varias posiciones; se usa la última fila. El
    /// contexto se sube codificado como bits de u32 en un buffer f32 para que el
    /// kernel aplique la penalización por repetición sin descargar logits.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_token(
        &self,
        logits: &CudaTensor,
        context: &[u32],
        penalty: f32,
        window: usize,
        temperature: f32,
        greedy: bool,
        top_k: usize,
        seed: u64,
        step: u64,
    ) -> Result<u32> {
        let mut workspace = self.sampling_workspace(context.len().max(1))?;
        self.sample_token_with(
            logits,
            &mut workspace,
            context,
            penalty,
            window,
            temperature,
            greedy,
            top_k,
            seed,
            step,
        )
    }

    /// GELU con la misma aproximación de `erf` que el backend CPU.
    pub fn gelu(&self, input: &CudaTensor) -> Result<CudaTensor> {
        let mut output = self.allocate_like(input)?;
        self.kernels
            .gelu(&input.buffer, &mut output.buffer, input.len(), None)?;
        Ok(output)
    }

    /// SiLU (Swish-Gated Linear Unit): output[i] = input[i] * sigmoid(input[i]).
    pub fn silu(&self, input: &CudaTensor) -> Result<CudaTensor> {
        let mut output = self.allocate_like(input)?;
        self.kernels
            .silu(&input.buffer, &mut output.buffer, input.len(), None)?;
        Ok(output)
    }

    /// SiLU backward: d(SiLU(x))/dx = sigmoid(x) * (1 + x * (1 - sigmoid(x))).
    pub fn silu_backward(&self, input: &CudaTensor, gradient: &CudaTensor) -> Result<CudaTensor> {
        let mut output = self.allocate_like(input)?;
        self.kernels
            .silu_backward(&input.buffer, &gradient.buffer, &mut output.buffer, input.len(), None)?;
        Ok(output)
    }

    pub fn add(&self, lhs: &CudaTensor, rhs: &CudaTensor) -> Result<CudaTensor> {
        self.require_same_shape(lhs, rhs)?;
        let mut output = self.allocate_like(lhs)?;
        self.kernels.elementwise_add(
            &lhs.buffer,
            &rhs.buffer,
            &mut output.buffer,
            lhs.len(),
            None,
        )?;
        Ok(output)
    }

    pub fn mul(&self, lhs: &CudaTensor, rhs: &CudaTensor) -> Result<CudaTensor> {
        self.require_same_shape(lhs, rhs)?;
        let mut output = self.allocate_like(lhs)?;
        self.kernels.elementwise_mul(
            &lhs.buffer,
            &rhs.buffer,
            &mut output.buffer,
            lhs.len(),
            None,
        )?;
        Ok(output)
    }

    pub fn scale(&self, input: &CudaTensor, factor: f32) -> Result<CudaTensor> {
        let mut output = self.allocate_like(input)?;
        self.kernels
            .scale(&input.buffer, &mut output.buffer, input.len(), factor, None)?;
        Ok(output)
    }

    pub fn sum(&self, input: &CudaTensor) -> Result<CudaTensor> {
        let mut output = self.context.allocate_f32(1)?;
        self.kernels
            .reduce_sum(&input.buffer, &mut output, input.len(), None)?;
        Ok(CudaTensor {
            shape: vec![1],
            buffer: output,
        })
    }

    /// Convierte proyecciones [batch, seq, embedding] a [batch, heads, seq, head_dim].
    pub fn split_heads(&self, input: &CudaTensor, heads: usize) -> Result<CudaTensor> {
        if input.shape.len() != 3 || heads == 0 || input.shape[2] % heads != 0 {
            return Err(Error::new(
                "split_heads requiere [batch, seq, embedding] divisible por heads",
            ));
        }
        let (batch, seq, embedding) = (input.shape[0], input.shape[1], input.shape[2]);
        let head_dim = embedding / heads;
        let mut output = CudaTensor {
            shape: vec![batch, heads, seq, head_dim],
            buffer: self.context.allocate_f32(input.len())?,
        };
        self.kernels.reorder_heads(
            &input.buffer,
            &mut output.buffer,
            batch,
            seq,
            heads,
            head_dim,
            false,
            None,
        )?;
        Ok(output)
    }

    /// Convierte [batch, heads, seq, head_dim] a [batch, seq, embedding].
    pub fn merge_heads(&self, input: &CudaTensor) -> Result<CudaTensor> {
        if input.shape.len() != 4 {
            return Err(Error::new(
                "merge_heads requiere [batch, heads, seq, head_dim]",
            ));
        }
        let (batch, heads, seq, dim) = (
            input.shape[0],
            input.shape[1],
            input.shape[2],
            input.shape[3],
        );
        if batch == 0 || heads == 0 || seq == 0 || dim == 0 {
            return Err(Error::new("Dimensiones inválidas en merge_heads"));
        }
        let embedding = heads
            .checked_mul(dim)
            .ok_or_else(|| Error::new("Embedding fuera de rango"))?;
        let mut output = CudaTensor {
            shape: vec![batch, seq, embedding],
            buffer: self.context.allocate_f32(input.len())?,
        };
        self.kernels.reorder_heads(
            &input.buffer,
            &mut output.buffer,
            batch,
            seq,
            heads,
            dim,
            true,
            None,
        )?;
        Ok(output)
    }

    /// Atención multi-cabeza completa a partir de pesos Q/K/V/O residentes en VRAM.
    /// Input [B,S,E], pesos [E,E], salida [B,S,E].
    pub fn multi_head_attention(
        &self,
        input: &CudaTensor,
        q_weights: &CudaTensor,
        k_weights: &CudaTensor,
        v_weights: &CudaTensor,
        output_weights: &CudaTensor,
        heads: usize,
    ) -> Result<CudaTensor> {
        Ok(self
            .multi_head_attention_activations(
                input,
                q_weights,
                k_weights,
                v_weights,
                output_weights,
                heads,
            )?
            .output)
    }

    /// Igual que `multi_head_attention`, pero devuelve Q/K/V y la salida de
    /// atención para reutilizarlos en el backward sin recalcular ni descargar.
    pub fn multi_head_attention_activations(
        &self,
        input: &CudaTensor,
        q_weights: &CudaTensor,
        k_weights: &CudaTensor,
        v_weights: &CudaTensor,
        output_weights: &CudaTensor,
        heads: usize,
    ) -> Result<CudaAttentionActivations> {
        if input.shape.len() != 3 || heads == 0 {
            return Err(Error::new(
                "multi_head_attention requiere input [batch,seq,embedding] y heads > 0",
            ));
        }
        let embedding = input.shape[2];
        if embedding % heads != 0 {
            return Err(Error::new("embedding debe ser divisible por heads"));
        }
        for weights in [q_weights, k_weights, v_weights, output_weights] {
            if weights.shape != [embedding, embedding] {
                return Err(Error::new(
                    "Los pesos Q/K/V/O deben tener shape [embedding,embedding]",
                ));
            }
        }
        let queries = self.split_heads(&self.linear(input, q_weights)?, heads)?;
        let keys = self.split_heads(&self.linear(input, k_weights)?, heads)?;
        let values = self.split_heads(&self.linear(input, v_weights)?, heads)?;
        let attended = self.causal_attention(&queries, &keys, &values)?;
        let context = self.merge_heads(&attended)?;
        let output = self.linear(&context, output_weights)?;
        Ok(CudaAttentionActivations {
            queries,
            keys,
            values,
            context,
            output,
        })
    }

    /// Atención causal; Q/K/V tienen shape [batch, heads, seq_len, head_dim].
    pub fn causal_attention(
        &self,
        queries: &CudaTensor,
        keys: &CudaTensor,
        values: &CudaTensor,
    ) -> Result<CudaTensor> {
        if queries.shape.len() != 4 || queries.shape != keys.shape || queries.shape != values.shape
        {
            return Err(Error::new(
                "Q, K y V deben compartir shape [batch, heads, seq_len, head_dim]",
            ));
        }
        let [batch, heads, seq_len, head_dim] = [
            queries.shape[0],
            queries.shape[1],
            queries.shape[2],
            queries.shape[3],
        ];
        if batch == 0 || heads == 0 || seq_len == 0 || head_dim == 0 {
            return Err(Error::new(
                "Las dimensiones de atención deben ser mayores que cero",
            ));
        }
        let mut output = self.allocate_like(queries)?;
        self.kernels.causal_attention(
            &queries.buffer,
            &keys.buffer,
            &values.buffer,
            &mut output.buffer,
            batch,
            heads,
            seq_len,
            head_dim,
            None,
        )?;
        Ok(output)
    }

    /// GQA causal attention: grouped query attention with fewer KV heads than query heads.
    pub fn gqa_causal_attention(
        &self,
        queries: &CudaTensor,
        keys: &CudaTensor,
        values: &CudaTensor,
        q_heads: usize,
        kv_heads: usize,
    ) -> Result<CudaTensor> {
        if queries.shape.len() != 4 || keys.shape.len() != 4 || values.shape.len() != 4 {
            return Err(Error::new(
                "Q, K y V deben tener rango 4 [batch, heads, seq_len, head_dim]",
            ));
        }
        let [batch, q_heads_dim, seq_len, head_dim] = [
            queries.shape[0],
            queries.shape[1],
            queries.shape[2],
            queries.shape[3],
        ];
        if batch == 0
            || q_heads == 0
            || kv_heads == 0
            || q_heads % kv_heads != 0
            || q_heads_dim != q_heads
            || seq_len == 0
            || head_dim == 0
            || keys.shape != [batch, kv_heads, seq_len, head_dim]
            || values.shape != keys.shape
        {
            return Err(Error::new(
                "Shapes o dimensiones incompatibles en atención GQA CUDA",
            ));
        }
        let mut output = self.allocate_like(queries)?;
        self.kernels.gqa_causal_attention(
            &queries.buffer,
            &keys.buffer,
            &values.buffer,
            &mut output.buffer,
            batch,
            q_heads,
            kv_heads,
            seq_len,
            head_dim,
            None,
        )?;
        Ok(output)
    }

    /// Atención GQA cacheada: consultas nuevas y cache K/V con menos cabezales KV.
    pub fn gqa_cached_attention(
        &self,
        queries: &CudaTensor,
        keys: &CudaTensor,
        values: &CudaTensor,
        offset: usize,
        q_heads: usize,
        kv_heads: usize,
    ) -> Result<CudaTensor> {
        if queries.shape.len() != 4 || keys.shape.len() != 4 || values.shape != keys.shape {
            return Err(Error::new(
                "Q y cache K/V deben tener rango 4 [batch, heads, tokens, head_dim]",
            ));
        }
        let [batch, q_heads_dim, query_len, head_dim] = [
            queries.shape[0],
            queries.shape[1],
            queries.shape[2],
            queries.shape[3],
        ];
        if q_heads == 0
            || kv_heads == 0
            || q_heads % kv_heads != 0
            || q_heads_dim != q_heads
            || keys.shape[0] != batch
            || keys.shape[1] != kv_heads
            || keys.shape[3] != head_dim
        {
            return Err(Error::new("La cache K/V GQA no coincide con las consultas"));
        }
        let capacity = keys.shape[2];
        let mut output = self.allocate_like(queries)?;
        self.kernels.gqa_cached_attention(
            &queries.buffer,
            &keys.buffer,
            &values.buffer,
            &mut output.buffer,
            batch,
            q_heads,
            kv_heads,
            query_len,
            capacity,
            offset,
            head_dim,
            None,
        )?;
        Ok(output)
    }

    /// Backward de atención causal GQA; Q/K/V y el gradiente son residentes.
    pub fn gqa_causal_attention_backward(
        &self,
        queries: &CudaTensor,
        keys: &CudaTensor,
        values: &CudaTensor,
        gradient: &CudaTensor,
        q_heads: usize,
        kv_heads: usize,
    ) -> Result<(CudaTensor, CudaTensor, CudaTensor)> {
        if queries.shape.len() != 4
            || keys.shape.len() != 4
            || values.shape != keys.shape
            || gradient.shape != queries.shape
        {
            return Err(Error::new("Shapes incompatibles en atención GQA backward CUDA"));
        }
        let [batch, q_heads_dim, seq, head_dim] = [
            queries.shape[0],
            queries.shape[1],
            queries.shape[2],
            queries.shape[3],
        ];
        if q_heads == 0
            || kv_heads == 0
            || q_heads % kv_heads != 0
            || q_heads_dim != q_heads
            || batch == 0
            || seq == 0
            || head_dim == 0
            || keys.shape != [batch, kv_heads, seq, head_dim]
        {
            return Err(Error::new(
                "Shapes o dimensiones incompatibles en atención GQA backward CUDA",
            ));
        }
        let mut query_gradient = self.zeros_like(queries)?;
        let mut key_gradient = self.zeros_like(keys)?;
        let mut value_gradient = self.zeros_like(values)?;
        self.kernels.gqa_causal_attention_backward(
            &queries.buffer,
            &keys.buffer,
            &values.buffer,
            &gradient.buffer,
            &mut query_gradient.buffer,
            &mut key_gradient.buffer,
            &mut value_gradient.buffer,
            batch,
            q_heads,
            kv_heads,
            seq,
            head_dim,
            None,
        )?;
        Ok((query_gradient, key_gradient, value_gradient))
    }

    /// Softmax sobre la última dimensión de un tensor row-major.
    pub fn softmax_last_dim(&self, input: &CudaTensor) -> Result<CudaTensor> {
        let columns = *input
            .shape
            .last()
            .ok_or_else(|| Error::new("Softmax requiere un tensor con al menos una dimensión"))?;
        let rows = input.len() / columns;
        let mut output = self.allocate_like(input)?;
        self.kernels
            .softmax_rows(&input.buffer, &mut output.buffer, rows, columns, None)?;
        Ok(output)
    }

    /// Entropía de la softmax de cada fila (nats). Devuelve `rows` valores.
    /// Es una comprobación periódica: la descarga a host es pequeña y no forma
    /// parte del bucle caliente.
    pub fn softmax_entropy_rows(&self, input: &CudaTensor) -> Result<Vec<f32>> {
        let columns = *input
            .shape
            .last()
            .ok_or_else(|| Error::new("La entropía requiere al menos una dimensión"))?;
        if columns < 2 || input.len() % columns != 0 {
            return Err(Error::new("Shape incompatible para la entropía de softmax"));
        }
        let rows = input.len() / columns;
        let mut output = self.zeros(vec![rows])?;
        self.kernels.softmax_entropy_rows(
            &input.buffer,
            &mut output.buffer,
            rows,
            columns,
            None,
        )?;
        Ok(self.to_host(&output)?.data().to_vec())
    }

    /// LayerNorm sobre la última dimensión; gamma y beta deben tener shape [columns].
    pub fn layer_norm_last_dim(
        &self,
        input: &CudaTensor,
        gamma: &CudaTensor,
        beta: &CudaTensor,
        epsilon: f32,
    ) -> Result<CudaTensor> {
        let columns = *input
            .shape
            .last()
            .ok_or_else(|| Error::new("LayerNorm requiere un tensor con al menos una dimensión"))?;
        if gamma.shape != [columns] || beta.shape != [columns] {
            return Err(Error::new(
                "Gamma y beta deben tener shape [última_dimensión]",
            ));
        }
        let rows = input.len() / columns;
        let mut output = self.allocate_like(input)?;
        self.kernels.layer_norm_rows(
            &input.buffer,
            &gamma.buffer,
            &beta.buffer,
            &mut output.buffer,
            rows,
            columns,
            epsilon,
            None,
        )?;
        Ok(output)
    }

    /// Suma residual y LayerNorm sobre la última dimensión en una sola pasada
    /// de kernel. Devuelve `(suma, normalizado)`.
    pub fn add_layer_norm_last_dim(
        &self,
        residual: &CudaTensor,
        added: &CudaTensor,
        gamma: &CudaTensor,
        beta: &CudaTensor,
        epsilon: f32,
    ) -> Result<(CudaTensor, CudaTensor)> {
        self.require_same_shape(residual, added)?;
        let columns = *residual
            .shape
            .last()
            .ok_or_else(|| Error::new("add+LayerNorm requiere al menos una dimensión"))?;
        if gamma.shape != [columns] || beta.shape != [columns] {
            return Err(Error::new(
                "Gamma y beta deben tener shape [última_dimensión]",
            ));
        }
        let rows = residual.len() / columns;
        let mut summed = self.allocate_like(residual)?;
        let mut normalized = self.allocate_like(residual)?;
        self.kernels.add_layer_norm_rows(
            &residual.buffer,
            &added.buffer,
            &gamma.buffer,
            &beta.buffer,
            &mut summed.buffer,
            &mut normalized.buffer,
            rows,
            columns,
            epsilon,
            None,
        )?;
        Ok((summed, normalized))
    }

    /// Producto matricial 2D FP32 con cuBLAS.
    pub fn matmul(&self, lhs: &CudaTensor, rhs: &CudaTensor) -> Result<CudaTensor> {
        if lhs.shape.len() != 2 || rhs.shape.len() != 2 || lhs.shape[1] != rhs.shape[0] {
            return Err(Error::new("matmul CUDA requiere A=[m,k] y B=[k,n]"));
        }
        let rows = lhs.shape[0];
        let inner = lhs.shape[1];
        let columns = rhs.shape[1];
        let mut output = CudaTensor {
            shape: vec![rows, columns],
            buffer: self.context.allocate_f32(
                rows.checked_mul(columns)
                    .ok_or_else(|| Error::new("Dimensiones de matmul fuera de rango"))?,
            )?,
        };
        self.blas.matmul_row_major(
            &lhs.buffer,
            &rhs.buffer,
            &mut output.buffer,
            rows,
            inner,
            columns,
        )?;
        Ok(output)
    }

    /// Producto matricial 2D FP32 con transposición opcional de operandos.
    /// `lhs` y `rhs` son las formas almacenadas en memoria row-major.
    pub fn matmul_stored(
        &self,
        lhs: &CudaTensor,
        rhs: &CudaTensor,
        transpose_lhs: bool,
        transpose_rhs: bool,
    ) -> Result<CudaTensor> {
        if lhs.shape.len() != 2 || rhs.shape.len() != 2 {
            return Err(Error::new(
                "matmul_stored CUDA requiere tensores 2D",
            ));
        }
        let (a_rows, a_cols) = (lhs.shape[0], lhs.shape[1]);
        let (b_rows, b_cols) = (rhs.shape[0], rhs.shape[1]);
        let (logical_a_rows, logical_a_cols) = if transpose_lhs {
            (a_cols, a_rows)
        } else {
            (a_rows, a_cols)
        };
        let (logical_b_rows, logical_b_cols) = if transpose_rhs {
            (b_cols, b_rows)
        } else {
            (b_rows, b_cols)
        };
        if logical_a_cols != logical_b_rows {
            return Err(Error::new(
                "Dimensiones incompatibles en matmul_stored CUDA",
            ));
        }
        let mut output = CudaTensor {
            shape: vec![logical_a_rows, logical_b_cols],
            buffer: self.context.allocate_f32(
                logical_a_rows
                    .checked_mul(logical_b_cols)
                    .ok_or_else(|| Error::new("Dimensiones de matmul_stored fuera de rango"))?,
            )?,
        };
        self.blas.matmul_row_major_stored(
            &lhs.buffer,
            &rhs.buffer,
            &mut output.buffer,
            a_rows,
            a_cols,
            b_rows,
            b_cols,
            transpose_lhs,
            transpose_rhs,
        )?;
        Ok(output)
    }

    /// Copia el contenido de `source` sobre `target`, ambos en VRAM.
    pub fn copy_into(&self, target: &mut CudaTensor, source: &CudaTensor) -> Result<()> {
        self.require_same_shape(target, source)?;
        target.buffer.copy_from_device(&source.buffer)
    }

    /// Ejecuta una actualización AdamW directamente sobre buffers residentes.
    /// No descarga parámetros, gradientes ni momentos a RAM.
    #[allow(clippy::too_many_arguments)]
    pub fn adamw_update(
        &self,
        parameter: &mut CudaTensor,
        gradient: &CudaTensor,
        first_moment: &mut CudaTensor,
        second_moment: &mut CudaTensor,
        learning_rate: f32,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
        weight_decay: f32,
        first_correction: f32,
        second_correction: f32,
        decay: bool,
    ) -> Result<()> {
        if parameter.shape != gradient.shape
            || parameter.shape != first_moment.shape
            || parameter.shape != second_moment.shape
        {
            return Err(Error::new(
                "Shapes incompatibles en actualización AdamW CUDA",
            ));
        }
        self.kernels.adamw_update(
            &mut parameter.buffer,
            &gradient.buffer,
            &mut first_moment.buffer,
            &mut second_moment.buffer,
            learning_rate,
            beta1,
            beta2,
            epsilon,
            weight_decay,
            first_correction,
            second_correction,
            decay,
            None,
        )
    }

    pub fn synchronize(&self) -> Result<()> {
        self.context.synchronize()
    }

    /// Reserva un tensor del mismo shape inicializado a cero en VRAM.
    pub fn zeros_like(&self, tensor: &CudaTensor) -> Result<CudaTensor> {
        let mut output = self.allocate_like(tensor)?;
        self.kernels.fill(&mut output.buffer, 0.0, None)?;
        Ok(output)
    }

    /// Copia completamente un tensor en VRAM (D2D, sin pasar por RAM).
    pub fn copy(&self, tensor: &CudaTensor) -> Result<CudaTensor> {
        let mut output = self.allocate_like(tensor)?;
        output.buffer.copy_from_device(&tensor.buffer)?;
        Ok(output)
    }

    /// Pone a cero un tensor residente sin reasignar memoria.
    pub fn zero(&self, tensor: &mut CudaTensor) -> Result<()> {
        self.kernels.fill(&mut tensor.buffer, 0.0, None)
    }

    /// Acumula (o escribe) la suma de cuadrados de `source` en `target[0]`.
    pub fn sum_squares_into(
        &self,
        target: &mut CudaTensor,
        source: &CudaTensor,
        accumulate: bool,
    ) -> Result<()> {
        if target.len() != 1 {
            return Err(Error::new(
                "La reducción de cuadrados requiere un buffer escalar",
            ));
        }
        self.kernels.reduce_sum_squares(
            &source.buffer,
            &mut target.buffer,
            source.len(),
            accumulate,
            None,
        )
    }

    /// `target += source`, ambos residentes y con el mismo shape.
    pub fn add_assign(&self, target: &mut CudaTensor, source: &CudaTensor) -> Result<()> {
        self.require_same_shape(target, source)?;
        let len = target.len();
        self.kernels
            .accumulate(&mut target.buffer, &source.buffer, len, None)
    }

    /// Multiplica un tensor residente por un factor in situ.
    pub fn scale_in_place(&self, tensor: &mut CudaTensor, factor: f32) -> Result<()> {
        self.kernels
            .scale_in_place(&mut tensor.buffer, factor, None)
    }

    /// Sube una máscara 0/1 al dispositivo como FP32 para la cross-entropy.
    pub fn upload_mask(&self, mask: &[u8]) -> Result<CudaTensor> {
        if mask.is_empty() || mask.iter().any(|&value| value > 1) {
            return Err(Error::new(
                "La máscara CUDA debe ser no vacía y contener solo 0/1",
            ));
        }
        let values: Vec<f32> = mask.iter().map(|&value| f32::from(value)).collect();
        let mut buffer = self.context.allocate_f32(values.len())?;
        buffer.copy_from_host(&values)?;
        Ok(CudaTensor {
            shape: vec![values.len()],
            buffer,
        })
    }

    /// Derivada de la GELU a partir de la entrada pre-activación residente.
    pub fn gelu_backward(&self, input: &CudaTensor, gradient: &CudaTensor) -> Result<CudaTensor> {
        self.require_same_shape(input, gradient)?;
        let mut output = self.allocate_like(input)?;
        self.kernels.gelu_backward(
            &input.buffer,
            &gradient.buffer,
            &mut output.buffer,
            input.len(),
            None,
        )?;
        Ok(output)
    }

    /// Backward de LayerNorm sobre la última dimensión.
    /// Devuelve `(gradiente de entrada, gradiente de gamma, gradiente de beta)`.
    pub fn layer_norm_backward_last_dim(
        &self,
        input: &CudaTensor,
        gamma: &CudaTensor,
        gradient: &CudaTensor,
        epsilon: f32,
    ) -> Result<(CudaTensor, CudaTensor, CudaTensor)> {
        let columns = *input
            .shape
            .last()
            .ok_or_else(|| Error::new("LayerNorm backward requiere al menos una dimensión"))?;
        if gamma.shape != [columns] || gradient.shape != input.shape || !epsilon.is_finite() {
            return Err(Error::new(
                "Shapes incompatibles en LayerNorm backward CUDA",
            ));
        }
        let rows = input.len() / columns;
        let mut input_gradient = self.allocate_like(input)?;
        let mut gamma_gradient = self.context.allocate_f32(columns)?;
        let mut beta_gradient = self.context.allocate_f32(columns)?;
        self.kernels.fill(&mut gamma_gradient, 0.0, None)?;
        self.kernels.fill(&mut beta_gradient, 0.0, None)?;
        self.kernels.layer_norm_backward(
            &input.buffer,
            &gamma.buffer,
            &gradient.buffer,
            &mut input_gradient.buffer,
            &mut gamma_gradient,
            &mut beta_gradient,
            rows,
            columns,
            epsilon,
            None,
        )?;
        Ok((
            input_gradient,
            CudaTensor {
                shape: vec![columns],
                buffer: gamma_gradient,
            },
            CudaTensor {
                shape: vec![columns],
                buffer: beta_gradient,
            },
        ))
    }

    /// Backward de una proyección lineal [rows, in] · [in, out].
    /// Devuelve `(gradiente de entrada, gradiente de pesos)`.
    pub fn linear_backward(
        &self,
        input: &CudaTensor,
        weights: &CudaTensor,
        gradient: &CudaTensor,
    ) -> Result<(CudaTensor, CudaTensor)> {
        if input.shape.len() != 3 || weights.shape.len() != 2 {
            return Err(Error::new(
                "linear backward CUDA requiere input rank 3 y pesos rank 2",
            ));
        }
        let (batch, seq, input_features) = (input.shape[0], input.shape[1], input.shape[2]);
        let output_features = weights.shape[1];
        if weights.shape[0] != input_features || gradient.shape != [batch, seq, output_features] {
            return Err(Error::new("Shapes incompatibles en linear backward CUDA"));
        }
        let rows = input.len() / input_features;
        let input_count = rows
            .checked_mul(input_features)
            .ok_or_else(|| Error::new("Gradiente de entrada fuera de rango"))?;
        let weight_count = input_features
            .checked_mul(output_features)
            .ok_or_else(|| Error::new("Gradiente de pesos fuera de rango"))?;
        let mut input_gradient = CudaTensor {
            shape: input.shape.clone(),
            buffer: self.context.allocate_f32(input_count)?,
        };
        let mut weight_gradient = CudaTensor {
            shape: weights.shape.clone(),
            buffer: self.context.allocate_f32(weight_count)?,
        };
        // dX[rows, in] = dY[rows, out] · W^T[out, in]
        self.blas.matmul_row_major_stored(
            &gradient.buffer,
            &weights.buffer,
            &mut input_gradient.buffer,
            rows,
            output_features,
            input_features,
            output_features,
            false,
            true,
        )?;
        // dW[in, out] = X^T[in, rows] · dY[rows, out]
        self.blas.matmul_row_major_stored(
            &input.buffer,
            &gradient.buffer,
            &mut weight_gradient.buffer,
            rows,
            input_features,
            rows,
            output_features,
            true,
            false,
        )?;
        Ok((input_gradient, weight_gradient))
    }

    /// Backward de atención causal; Q/K/V y el gradiente son residentes.
    pub fn causal_attention_backward(
        &self,
        queries: &CudaTensor,
        keys: &CudaTensor,
        values: &CudaTensor,
        gradient: &CudaTensor,
    ) -> Result<(CudaTensor, CudaTensor, CudaTensor)> {
        if queries.shape.len() != 4
            || queries.shape != keys.shape
            || queries.shape != values.shape
            || gradient.shape != queries.shape
        {
            return Err(Error::new("Shapes incompatibles en atención backward CUDA"));
        }
        let [batch, heads, seq, head_dim] = [
            queries.shape[0],
            queries.shape[1],
            queries.shape[2],
            queries.shape[3],
        ];
        let mut query_gradient = self.zeros_like(queries)?;
        let mut key_gradient = self.zeros_like(keys)?;
        let mut value_gradient = self.zeros_like(values)?;
        self.kernels.causal_attention_backward(
            &queries.buffer,
            &keys.buffer,
            &values.buffer,
            &gradient.buffer,
            &mut query_gradient.buffer,
            &mut key_gradient.buffer,
            &mut value_gradient.buffer,
            batch,
            heads,
            seq,
            head_dim,
            None,
        )?;
        Ok((query_gradient, key_gradient, value_gradient))
    }

    /// Backward de embeddings token/posición con scatter-add atómico.
    pub fn embedding_backward(
        &self,
        token_ids: &[u32],
        gradient: &CudaTensor,
        vocab_size: usize,
        max_position_rows: usize,
        embedding_dim: usize,
    ) -> Result<(CudaTensor, CudaTensor)> {
        if gradient.shape.len() != 3 || gradient.shape[2] != embedding_dim {
            return Err(Error::new("Gradiente de embeddings con shape inválido"));
        }
        let (batch, seq, _) = (gradient.shape[0], gradient.shape[1], gradient.shape[2]);
        let token_count = batch
            .checked_mul(seq)
            .ok_or_else(|| Error::new("Dimensiones batch/seq fuera de rango"))?;
        if token_ids.len() != token_count {
            return Err(Error::new(
                "Los IDs no coinciden con el gradiente de embeddings",
            ));
        }
        if max_position_rows < seq {
            return Err(Error::new(
                "La tabla posicional es más corta que la secuencia en embedding backward",
            ));
        }
        let mut token_gradient = self.zeros(vec![vocab_size, embedding_dim])?;
        let mut position_gradient = self.zeros(vec![max_position_rows, embedding_dim])?;
        self.kernels.embedding_backward(
            &self.context,
            token_ids,
            &gradient.buffer,
            &mut token_gradient.buffer,
            &mut position_gradient.buffer,
            token_count,
            seq,
            vocab_size,
            embedding_dim,
            None,
        )?;
        Ok((token_gradient, position_gradient))
    }

    /// Cross-entropy sobre logits [batch, seq, vocab] residentes.
    /// Devuelve `(pérdida media, gradiente de logits)`.
    pub fn cross_entropy(
        &self,
        logits: &CudaTensor,
        targets: &[u32],
        mask: Option<&CudaTensor>,
        valid_positions: usize,
    ) -> Result<(f32, CudaTensor)> {
        if logits.shape.len() != 3 {
            return Err(Error::new(
                "Logits CUDA deben tener shape [batch, seq, vocab]",
            ));
        }
        let (batch, seq, vocab_size) = (logits.shape[0], logits.shape[1], logits.shape[2]);
        let positions = batch
            .checked_mul(seq)
            .ok_or_else(|| Error::new("Dimensiones de logits fuera de rango"))?;
        if targets.len() != positions {
            return Err(Error::new("Número de targets distinto de batch * seq"));
        }
        if targets.iter().any(|&id| id as usize >= vocab_size) {
            return Err(Error::new("Target token ID fuera del vocabulario"));
        }
        if valid_positions == 0 || valid_positions > positions {
            return Err(Error::new(
                "Número de posiciones válidas inválido en cross-entropy",
            ));
        }
        if let Some(mask) = mask {
            if mask.len() != positions {
                return Err(Error::new("Máscara con tamaño distinto de batch * seq"));
            }
        }
        let mut target_buffer = self.context.allocate_f32(positions)?;
        let encoded: Vec<f32> = targets.iter().map(|&id| f32::from_bits(id)).collect();
        target_buffer.copy_from_host(&encoded)?;
        let mut losses = self.context.allocate_f32(positions)?;
        let mut gradient = self.zeros_like(logits)?;
        let inverse_valid = 1.0f32 / valid_positions as f32;
        self.kernels.cross_entropy(
            &logits.buffer,
            &target_buffer,
            mask.map(|value| &value.buffer),
            &mut losses,
            &mut gradient.buffer,
            positions,
            vocab_size,
            inverse_valid,
            None,
        )?;
        let mut total = self.context.allocate_f32(1)?;
        self.kernels
            .reduce_sum(&losses, &mut total, positions, None)?;
        let loss = self
            .to_host(&CudaTensor {
                shape: vec![1],
                buffer: total,
            })?
            .data()[0];
        Ok((loss, gradient))
    }

    fn allocate_like(&self, tensor: &CudaTensor) -> Result<CudaTensor> {
        Ok(CudaTensor {
            shape: tensor.shape.clone(),
            buffer: self.context.allocate_f32(tensor.len())?,
        })
    }

    fn require_same_shape(&self, lhs: &CudaTensor, rhs: &CudaTensor) -> Result<()> {
        if lhs.shape != rhs.shape {
            return Err(Error::new("Los tensores CUDA deben tener la misma forma"));
        }
        Ok(())
    }
}

/// Redondeo FP32→BF16 al par más cercano (sin NaN canónico especial).
fn bf16_round(value: f32) -> u16 {
    let bits = value.to_bits();
    let rounded = bits.wrapping_add(0x7FFF + ((bits >> 16) & 1));
    (rounded >> 16) as u16
}

fn checked_numel(shape: &[usize]) -> Result<usize> {
    if shape.is_empty() || shape.contains(&0) {
        return Err(Error::new(format!(
            "La forma CUDA debe tener dimensiones no vacías: {shape:?}"
        )));
    }
    shape.iter().try_fold(1usize, |total, dimension| {
        total
            .checked_mul(*dimension)
            .ok_or_else(|| Error::new("Forma CUDA fuera de rango"))
    })
}

#[cfg(test)]
mod attention_tests {
    use super::*;
    use crate::tensor::Tensor;

    #[test]
    fn causal_attention_matches_cpu_reference_when_cuda_is_available() {
        let runtime = match CudaRuntime::discover() {
            Ok(runtime) => runtime,
            Err(_) => return,
        };
        let backend = CudaBackend::new(&runtime, 0).expect("CUDA backend");
        let (batch, heads, seq, dim) = (1usize, 2usize, 3usize, 2usize);
        let count = batch * heads * seq * dim;
        let q_data: Vec<f32> = (0..count).map(|i| (i as f32 - 3.0) * 0.13).collect();
        let k_data: Vec<f32> = (0..count).map(|i| (i as f32 - 2.0) * -0.07).collect();
        let v_data: Vec<f32> = (0..count).map(|i| (i as f32 + 1.0) * 0.11).collect();
        let shape = vec![batch, heads, seq, dim];
        let q = backend
            .upload(&Tensor::new(shape.clone(), q_data.clone()).unwrap())
            .unwrap();
        let k = backend
            .upload(&Tensor::new(shape.clone(), k_data.clone()).unwrap())
            .unwrap();
        let v = backend
            .upload(&Tensor::new(shape.clone(), v_data.clone()).unwrap())
            .unwrap();
        let actual = backend
            .to_host(&backend.causal_attention(&q, &k, &v).unwrap())
            .unwrap();
        backend.synchronize().unwrap();

        let mut expected = vec![0.0f32; count];
        let scale = 1.0 / (dim as f32).sqrt();
        for b in 0..batch {
            for h in 0..heads {
                for query in 0..seq {
                    let base = ((b * heads + h) * seq) * dim;
                    let mut scores = Vec::with_capacity(query + 1);
                    for key in 0..=query {
                        let mut score = 0.0;
                        for d in 0..dim {
                            score += q_data[base + query * dim + d] * k_data[base + key * dim + d];
                        }
                        scores.push(score * scale);
                    }
                    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let denominator: f32 = scores.iter().map(|score| (score - max).exp()).sum();
                    for d in 0..dim {
                        let mut value = 0.0;
                        for key in 0..=query {
                            let weight = (scores[key] - max).exp() / denominator;
                            value += weight * v_data[base + key * dim + d];
                        }
                        expected[base + query * dim + d] = value;
                    }
                }
            }
        }
        for (got, want) in actual.data().iter().zip(expected.iter()) {
            assert!((got - want).abs() < 2.0e-4, "CUDA {got} != CPU {want}");
        }
    }
}

#[cfg(test)]
mod precision_tests {
    use super::*;

    #[test]
    fn bf16_linear_accumulates_in_fp32_and_matches_fp32_within_tolerance() {
        let runtime = match CudaRuntime::discover() {
            Ok(runtime) => runtime,
            Err(_) => return,
        };
        let backend = CudaBackend::new(&runtime, 0).unwrap();
        let rows = 4usize;
        let inner = 64usize;
        let columns = 32usize;
        let input: Vec<f32> = (0..rows * inner)
            .map(|index| ((index * 37 % 101) as f32 - 50.0) / 50.0)
            .collect();
        let weights: Vec<f32> = (0..inner * columns)
            .map(|index| ((index * 53 % 97) as f32 - 48.0) / 960.0)
            .collect();
        let input = backend
            .upload(&Tensor::new([rows, inner], input).unwrap())
            .unwrap();
        let weights = backend
            .upload(&Tensor::new([inner, columns], weights).unwrap())
            .unwrap();
        let fp32 = backend.linear(&input, &weights).unwrap();
        let bf16_weights = backend.to_bf16(&weights).unwrap();
        let bf16 = backend.linear_bf16(&input, &bf16_weights).unwrap();
        let fp32 = backend.to_host(&fp32).unwrap();
        let bf16 = backend.to_host(&bf16).unwrap();
        let mut maximum = 0.0f32;
        for (left, right) in fp32.data().iter().zip(bf16.data()) {
            maximum = maximum.max((left - right).abs());
        }
        assert!(maximum < 0.02, "error BF16 demasiado alto: {maximum}");
    }
}

#[cfg(test)]
mod attention_composition_tests {
    use super::*;
    use crate::attention::CausalSelfAttention;

    #[test]
    fn multi_head_attention_matches_cpu_reference_when_cuda_is_available() {
        let runtime = match CudaRuntime::discover() {
            Ok(value) => value,
            Err(_) => return,
        };
        let backend = CudaBackend::new(&runtime, 0).expect("CUDA backend");
        let (batch, seq, embedding, heads) = (2usize, 3usize, 4usize, 2usize);
        let input_data: Vec<f32> = (0..batch * seq * embedding)
            .map(|i| (i as f32 - 5.0) * 0.031)
            .collect();
        let make_weights = |seed| Tensor::random([embedding, embedding], seed, -0.1, 0.1).unwrap();
        let qw = make_weights(11);
        let kw = make_weights(12);
        let vw = make_weights(13);
        let ow = make_weights(14);
        let cpu = CausalSelfAttention::from_tensors(
            heads,
            qw.clone(),
            kw.clone(),
            vw.clone(),
            ow.clone(),
        )
        .unwrap();
        let input = Tensor::new(vec![batch, seq, embedding], input_data).unwrap();
        let expected = cpu.forward(&input).unwrap();
        let gpu_input = backend.upload(&input).unwrap();
        let gqw = backend.upload(&qw).unwrap();
        let gkw = backend.upload(&kw).unwrap();
        let gvw = backend.upload(&vw).unwrap();
        let gow = backend.upload(&ow).unwrap();
        let actual = backend
            .multi_head_attention(&gpu_input, &gqw, &gkw, &gvw, &gow, heads)
            .unwrap();
        let actual = backend.to_host(&actual).unwrap();
        backend.synchronize().unwrap();
        for (got, want) in actual.data().iter().zip(expected.data()) {
            assert!((got - want).abs() < 3.0e-4, "CUDA {got} != CPU {want}");
        }
    }
}

#[cfg(test)]
mod fused_add_layer_norm_tests {
    use super::*;
    use crate::tensor::Tensor;

    #[test]
    fn fused_add_layer_norm_matches_separate_operations_when_cuda_is_available() {
        let runtime = match CudaRuntime::discover() {
            Ok(runtime) => runtime,
            Err(_) => return,
        };
        let backend = CudaBackend::new(&runtime, 0).expect("CUDA backend");
        let (rows, columns) = (3usize, 5usize);
        let residual_data: Vec<f32> = (0..rows * columns)
            .map(|index| (index as f32 - 7.0) * 0.17)
            .collect();
        let added_data: Vec<f32> = (0..rows * columns)
            .map(|index| (index as f32 + 2.0) * -0.11)
            .collect();
        let gamma_data: Vec<f32> = (0..columns).map(|index| 0.5 + index as f32 * 0.2).collect();
        let beta_data: Vec<f32> = (0..columns)
            .map(|index| index as f32 * 0.05 - 0.1)
            .collect();
        let residual = backend
            .upload(&Tensor::new([rows, columns], residual_data).unwrap())
            .unwrap();
        let added = backend
            .upload(&Tensor::new([rows, columns], added_data).unwrap())
            .unwrap();
        let gamma = backend
            .upload(&Tensor::new([columns], gamma_data).unwrap())
            .unwrap();
        let beta = backend
            .upload(&Tensor::new([columns], beta_data).unwrap())
            .unwrap();

        let separate_sum = backend.add(&residual, &added).unwrap();
        let separate_norm = backend
            .layer_norm_last_dim(&separate_sum, &gamma, &beta, 1.0e-5)
            .unwrap();
        let (fused_sum, fused_norm) = backend
            .add_layer_norm_last_dim(&residual, &added, &gamma, &beta, 1.0e-5)
            .unwrap();
        backend.synchronize().unwrap();

        let separate_sum = backend.to_host(&separate_sum).unwrap();
        let separate_norm = backend.to_host(&separate_norm).unwrap();
        let fused_sum = backend.to_host(&fused_sum).unwrap();
        let fused_norm = backend.to_host(&fused_norm).unwrap();
        for (fused, separate) in fused_sum.data().iter().zip(separate_sum.data()) {
            assert_eq!(fused, separate);
        }
        for (fused, separate) in fused_norm.data().iter().zip(separate_norm.data()) {
            assert!(
                (fused - separate).abs() < 1.0e-6,
                "fusión {fused} != separado {separate}"
            );
        }
    }
}

#[cfg(test)]
mod adamw_kernel_tests {
    use super::*;
    use crate::tensor::Tensor;

    #[test]
    fn adamw_update_matches_scalar_reference_when_cuda_is_available() {
        let runtime = match CudaRuntime::discover() {
            Ok(runtime) => runtime,
            Err(_) => return,
        };
        let backend = CudaBackend::new(&runtime, 0).expect("CUDA backend");
        let shape = vec![4];
        let mut parameter = backend
            .upload(&Tensor::new(shape.clone(), vec![1.0, -2.0, 0.5, 3.0]).unwrap())
            .unwrap();
        let gradient = backend
            .upload(&Tensor::new(shape.clone(), vec![0.1, -0.2, 0.3, -0.4]).unwrap())
            .unwrap();
        let mut first = backend.zeros(shape.clone()).unwrap();
        let mut second = backend.zeros(shape).unwrap();
        let (lr, beta1, beta2, epsilon, decay) = (0.0003f32, 0.9f32, 0.999f32, 1.0e-8f32, 0.01f32);
        let first_correction = 1.0 - f64::from(beta1);
        let second_correction = 1.0 - f64::from(beta2);
        backend
            .adamw_update(
                &mut parameter,
                &gradient,
                &mut first,
                &mut second,
                lr,
                beta1,
                beta2,
                epsilon,
                decay,
                first_correction as f32,
                second_correction as f32,
                true,
            )
            .unwrap();
        backend.synchronize().unwrap();

        let actual = backend.to_host(&parameter).unwrap();
        let input = [1.0f64, -2.0, 0.5, 3.0];
        let gradients = [0.1f64, -0.2, 0.3, -0.4];
        for i in 0..input.len() {
            let g = gradients[i];
            let m = (1.0 - f64::from(beta1)) * g;
            let v = (1.0 - f64::from(beta2)) * g * g;
            let corrected_m = m / first_correction;
            let corrected_v = v / second_correction;
            let update = f64::from(lr) * corrected_m / (corrected_v.sqrt() + f64::from(epsilon))
                + f64::from(lr) * f64::from(decay) * input[i];
            let expected = (input[i] - update) as f32;
            assert!(
                (actual.data()[i] - expected).abs() < 2.0e-6,
                "CUDA {} != CPU reference {}",
                actual.data()[i],
                expected
            );
        }
    }
}
