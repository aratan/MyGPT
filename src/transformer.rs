//! Bloque transformer pre-norm con atención causal y MLP GELU.

use crate::attention::{AttentionKvCache, CausalSelfAttention};
use crate::error::{Error, Result};
use crate::gqa::{GqaAttention, GqaKvCache};
use crate::swiglu::SwiGlu;
use crate::layer_norm::LayerNorm;
use crate::ops::{gelu, linear};
use crate::serialize::{read_file, BytesWriter};
use crate::tensor::Tensor;
use crate::trace::{BlockTrace, MlpTrace};
use std::path::Path;

const INITIALIZATION_SCALE: f32 = 0.02;
const FILE_MAGIC: &[u8; 8] = b"MINITRFB";
const FILE_VERSION: u32 = 1;

#[derive(Clone, Debug)]
pub struct TransformerBlock {
    mlp_hidden_dim: usize,
    attention: CausalSelfAttention,
    norm1: LayerNorm,
    norm2: LayerNorm,
    fc1_weights: Tensor,
    fc2_weights: Tensor,
    gqa_attention: Option<GqaAttention>,
    swiglu: Option<SwiGlu>,
}

impl TransformerBlock {
    pub fn new(
        embedding_dim: usize,
        num_heads: usize,
        mlp_hidden_dim: usize,
        seed: u32,
        epsilon: f32,
    ) -> Result<Self> {
        if mlp_hidden_dim == 0 {
            return Err(Error::new("mlp_hidden_dim must be greater than zero"));
        }
        Ok(Self {
            mlp_hidden_dim,
            attention: CausalSelfAttention::new(embedding_dim, num_heads, seed)?,
            norm1: LayerNorm::new(embedding_dim, epsilon)?,
            norm2: LayerNorm::new(embedding_dim, epsilon)?,
            fc1_weights: Tensor::random(
                [embedding_dim, mlp_hidden_dim],
                seed.wrapping_add(4),
                -INITIALIZATION_SCALE,
                INITIALIZATION_SCALE,
            )?,
            fc2_weights: Tensor::random(
                [mlp_hidden_dim, embedding_dim],
                seed.wrapping_add(5),
                -INITIALIZATION_SCALE,
                INITIALIZATION_SCALE,
            )?,
            gqa_attention: None,
            swiglu: None,
        })
    }

    /// Construye un bloque con GQA/MQA y SwiGLU. El constructor legacy sigue creando MHA+GELU.
    pub fn new_gqa_swiglu(
        embedding_dim: usize,
        num_query_heads: usize,
        num_kv_heads: usize,
        mlp_hidden_dim: usize,
        seed: u32,
        epsilon: f32,
    ) -> Result<Self> {
        if mlp_hidden_dim == 0 {
            return Err(Error::new("mlp_hidden_dim must be greater than zero"));
        }
        let block = Self {
            mlp_hidden_dim,
            attention: CausalSelfAttention::metadata_only(embedding_dim, num_query_heads)?,
            norm1: LayerNorm::new(embedding_dim, epsilon)?,
            norm2: LayerNorm::new(embedding_dim, epsilon)?,
            // Empty compatibility slots: GQA/SwiGLU owns the active parameters.
            fc1_weights: Tensor::zeros([0, 0]),
            fc2_weights: Tensor::zeros([0, 0]),
            gqa_attention: Some(GqaAttention::new(
                embedding_dim,
                num_query_heads,
                num_kv_heads,
                seed,
            )?),
            swiglu: Some(SwiGlu::new(
                embedding_dim,
                mlp_hidden_dim,
                seed.wrapping_add(8),
            )?),
        };
        block.validate_parameters()?;
        Ok(block)
    }

    pub fn uses_gqa(&self) -> bool { self.gqa_attention.is_some() }
    pub fn uses_swiglu(&self) -> bool { self.swiglu.is_some() }
    pub fn gqa_attention(&self) -> Option<&GqaAttention> { self.gqa_attention.as_ref() }
    pub fn gqa_attention_mut(&mut self) -> Option<&mut GqaAttention> { self.gqa_attention.as_mut() }
    pub fn swiglu(&self) -> Option<&SwiGlu> { self.swiglu.as_ref() }
    pub fn swiglu_mut(&mut self) -> Option<&mut SwiGlu> { self.swiglu.as_mut() }

    pub fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.validate_parameters()?;
        if input.rank() != 3 || input.shape()[2] != self.embedding_dim() {
            return Err(Error::new(
                "Transformer Block input must have shape [batch_size, seq_len, embedding_dim]",
            ));
        }

        let normalized_attention = self.norm1.forward(input)?;
        let attention_output = if let Some(attention) = &self.gqa_attention {
            attention.forward(&normalized_attention)?.output
        } else {
            self.attention.forward(&normalized_attention)?
        };
        let residual = input.add(&attention_output)?;

        let normalized_mlp = self.norm2.forward(&residual)?;
        let mlp_output = if let Some(mlp) = &self.swiglu {
            mlp.forward(&normalized_mlp)?.output
        } else {
            let hidden = linear(&normalized_mlp, &self.fc1_weights)?;
            let activated = gelu(&hidden);
            linear(&activated, &self.fc2_weights)?
        };
        residual.add(&mlp_output)
    }

    /// Forward de tokens nuevos reutilizando la KV cache de la capa.
    pub fn forward_cached(&self, input: &Tensor, cache: &mut AttentionKvCache) -> Result<Tensor> {
        self.validate_parameters()?;
        if input.rank() != 3 || input.shape()[2] != self.embedding_dim() {
            return Err(Error::new(
                "Transformer Block input must have shape [batch_size, seq_len, embedding_dim]",
            ));
        }
        if self.gqa_attention.is_some() {
            return Err(Error::new("GQA blocks require forward_cached_gqa and a GQA KV cache"));
        }
        let normalized_attention = self.norm1.forward(input)?;
        let attention_output = self
            .attention
            .forward_cached(&normalized_attention, cache)?;
        let residual = input.add(&attention_output)?;
        let normalized_mlp = self.norm2.forward(&residual)?;
        let hidden = linear(&normalized_mlp, &self.fc1_weights)?;
        let activated = gelu(&hidden);
        let mlp_output = linear(&activated, &self.fc2_weights)?;
        residual.add(&mlp_output)
    }

    /// Forward incremental con la caché compacta propia de GQA/MQA.
    pub fn forward_cached_gqa(&self, input: &Tensor, cache: &mut GqaKvCache) -> Result<Tensor> {
        self.validate_parameters()?;
        let attention = self.gqa_attention.as_ref().ok_or_else(|| Error::new("This block is not configured for GQA"))?;
        if input.rank() != 3 || input.shape()[2] != self.embedding_dim() {
            return Err(Error::new("Transformer Block input has incompatible shape"));
        }
        let normalized_attention = self.norm1.forward(input)?;
        let attention_output = attention.forward_cached(&normalized_attention, cache)?;
        let residual = input.add(&attention_output)?;
        let normalized_mlp = self.norm2.forward(&residual)?;
        let mlp_output = if let Some(mlp) = &self.swiglu {
            mlp.forward(&normalized_mlp)?.output
        } else {
            let hidden = linear(&normalized_mlp, &self.fc1_weights)?;
            linear(&gelu(&hidden), &self.fc2_weights)?
        };
        residual.add(&mlp_output)
    }

    /// Forward del bloque capturando atención y estadísticas de la MLP.
    /// En GQA se registra una matriz por cabeza de consulta; en SwiGLU las
    /// estadísticas MLP se calculan sobre el producto SiLU(gate) * up.
    pub fn forward_traced(&self, input: &Tensor) -> Result<(Tensor, BlockTrace)> {
        self.validate_parameters()?;
        if input.rank() != 3 || input.shape()[2] != self.embedding_dim() {
            return Err(Error::new(
                "Transformer Block input must have shape [batch_size, seq_len, embedding_dim]",
            ));
        }

        let normalized_attention = self.norm1.forward(input)?;
        let (attention_output, probabilities) = if let Some(attention) = &self.gqa_attention {
            let forward = attention.forward(&normalized_attention)?;
            (forward.output, forward.probabilities)
        } else {
            let forward = self
                .attention
                .forward_with_details(&normalized_attention, false)?;
            (forward.output, forward.probabilities)
        };
        let residual = input.add(&attention_output)?;

        let normalized_mlp = self.norm2.forward(&residual)?;
        let (mlp_output, activations) = if let Some(mlp) = &self.swiglu {
            let forward = mlp.forward(&normalized_mlp)?;
            (forward.output, forward.product)
        } else {
            let hidden = linear(&normalized_mlp, &self.fc1_weights)?;
            let activated = gelu(&hidden);
            let output = linear(&activated, &self.fc2_weights)?;
            (output, activated)
        };
        let output = residual.add(&mlp_output)?;

        let seq_len = input.shape()[1];
        let num_heads = self.num_heads();
        let probabilities = probabilities.data();
        let mut attention_weights = Vec::with_capacity(num_heads);
        let mut attention_entropy = Vec::with_capacity(num_heads);
        for head in 0..num_heads {
            let head_base = head * seq_len * seq_len;
            let mut weights = vec![0.0f32; seq_len * seq_len];
            let mut entropy_sum = 0.0f64;
            for query in 0..seq_len {
                let base = head_base + query * seq_len;
                let row = &probabilities[base..base + seq_len];
                weights[query * seq_len..(query + 1) * seq_len].copy_from_slice(row);
                entropy_sum += f64::from(crate::trace::entropy(&row[..=query]));
            }
            attention_weights.push(weights);
            attention_entropy.push((entropy_sum / seq_len as f64) as f32);
        }

        let activated_values = activations.data();
        let mut sum = 0.0f64;
        let mut maximum = f32::NEG_INFINITY;
        let mut active = 0usize;
        for &value in activated_values {
            sum += f64::from(value);
            maximum = maximum.max(value);
            if value > 0.0 {
                active += 1;
            }
        }
        let hidden_dim = activations.shape()[2];
        let last_token = &activated_values[(seq_len - 1) * hidden_dim..seq_len * hidden_dim];
        let mut neurons: Vec<usize> = (0..hidden_dim).collect();
        neurons.sort_by(|&left, &right| {
            last_token[right]
                .partial_cmp(&last_token[left])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(left.cmp(&right))
        });
        neurons.truncate(8);
        let top_neurons: Vec<(usize, f32)> = neurons
            .into_iter()
            .map(|neuron| (neuron, last_token[neuron]))
            .collect();

        let mlp = MlpTrace {
            mean: (sum / activated_values.len() as f64) as f32,
            max: maximum,
            active_fraction: active as f32 / activated_values.len() as f32,
            top_neurons,
        };
        Ok((
            output,
            BlockTrace {
                attention: attention_weights,
                attention_entropy,
                mlp,
            },
        ))
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        self.validate_parameters()?;
        if self.gqa_attention.is_some() || self.swiglu.is_some() {
            return Err(Error::new("GQA/SwiGLU block serialization is not implemented yet"));
        }
        let mut writer = BytesWriter::new();
        writer.bytes(FILE_MAGIC);
        writer.u32(FILE_VERSION);
        writer.u64(self.embedding_dim() as u64);
        writer.u64(self.num_heads() as u64);
        writer.u64(self.mlp_hidden_dim as u64);
        writer.f32(self.epsilon());
        writer.tensor(self.norm1.gamma());
        writer.tensor(self.norm1.beta());
        writer.tensor(self.norm2.gamma());
        writer.tensor(self.norm2.beta());
        writer.tensor(self.attention.q_weights());
        writer.tensor(self.attention.k_weights());
        writer.tensor(self.attention.v_weights());
        writer.tensor(self.attention.output_weights());
        writer.tensor(&self.fc1_weights);
        writer.tensor(&self.fc2_weights);
        writer.finish(path)
    }

    pub fn load(path: &Path) -> Result<Self> {
        let mut reader = read_file(path)?;
        reader.magic(FILE_MAGIC)?;
        if reader.u32()? != FILE_VERSION {
            return Err(Error::new("Unsupported Transformer Block file version"));
        }
        let embedding_dim = reader.dimension()?;
        let num_heads = reader.dimension()?;
        let mlp_hidden_dim = reader.dimension()?;
        if embedding_dim % num_heads != 0 {
            return Err(Error::new("Invalid Transformer Block head configuration"));
        }
        let epsilon = reader.f32()?;
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(Error::new("Invalid epsilon in Transformer Block file"));
        }

        let matrix_size = embedding_dim
            .checked_mul(embedding_dim)
            .ok_or_else(|| Error::new("Transformer Block dimensions exceed usize range"))?;
        let mlp_matrix_size = embedding_dim
            .checked_mul(mlp_hidden_dim)
            .ok_or_else(|| Error::new("Transformer Block dimensions exceed usize range"))?;
        let total_values = (|| -> Option<usize> {
            let mut value = 4usize.checked_mul(embedding_dim)?;
            value = value.checked_add(matrix_size.checked_mul(4)?)?;
            value = value.checked_add(mlp_matrix_size.checked_mul(2)?)?;
            Some(value)
        })()
        .ok_or_else(|| Error::new("Transformer Block parameter count exceeds usize range"))?;
        if reader.remaining() != total_values.saturating_mul(4) {
            return Err(Error::new(
                "Transformer Block dimensions do not match file size",
            ));
        }

        let mut block = Self::new(embedding_dim, num_heads, mlp_hidden_dim, 0, epsilon)?;
        let gamma1 = Tensor::new([embedding_dim], reader.values(embedding_dim)?)?;
        let beta1 = Tensor::new([embedding_dim], reader.values(embedding_dim)?)?;
        let gamma2 = Tensor::new([embedding_dim], reader.values(embedding_dim)?)?;
        let beta2 = Tensor::new([embedding_dim], reader.values(embedding_dim)?)?;
        block.norm1.set_parameters(gamma1, beta1)?;
        block.norm2.set_parameters(gamma2, beta2)?;

        let mut read_matrix = |rows: usize, columns: usize, count: usize| -> Result<Tensor> {
            Tensor::new([rows, columns], reader.values(count)?)
        };
        block.attention = CausalSelfAttention::from_tensors(
            num_heads,
            read_matrix(embedding_dim, embedding_dim, matrix_size)?,
            read_matrix(embedding_dim, embedding_dim, matrix_size)?,
            read_matrix(embedding_dim, embedding_dim, matrix_size)?,
            read_matrix(embedding_dim, embedding_dim, matrix_size)?,
        )?;
        block.fc1_weights = read_matrix(embedding_dim, mlp_hidden_dim, mlp_matrix_size)?;
        block.fc2_weights = read_matrix(mlp_hidden_dim, embedding_dim, mlp_matrix_size)?;
        block.validate_parameters()?;
        Ok(block)
    }

    pub fn embedding_dim(&self) -> usize {
        self.attention.embedding_dim()
    }

    pub fn num_heads(&self) -> usize {
        self.attention.num_heads()
    }

    pub fn mlp_hidden_dim(&self) -> usize {
        self.mlp_hidden_dim
    }

    pub fn epsilon(&self) -> f32 {
        self.norm1.epsilon()
    }

    pub fn attention(&self) -> &CausalSelfAttention {
        &self.attention
    }

    pub fn attention_mut(&mut self) -> &mut CausalSelfAttention {
        &mut self.attention
    }

    pub fn set_attention(&mut self, attention: CausalSelfAttention) {
        self.attention = attention;
    }

    pub fn norm1(&self) -> &LayerNorm {
        &self.norm1
    }

    pub fn norm1_mut(&mut self) -> &mut LayerNorm {
        &mut self.norm1
    }

    pub fn norm2(&self) -> &LayerNorm {
        &self.norm2
    }

    pub fn norm2_mut(&mut self) -> &mut LayerNorm {
        &mut self.norm2
    }

    pub fn fc1_weights(&self) -> &Tensor {
        &self.fc1_weights
    }

    pub fn fc1_weights_mut(&mut self) -> &mut Tensor {
        &mut self.fc1_weights
    }

    pub fn fc2_weights(&self) -> &Tensor {
        &self.fc2_weights
    }

    pub fn fc2_weights_mut(&mut self) -> &mut Tensor {
        &mut self.fc2_weights
    }

    fn validate_parameters(&self) -> Result<()> {
        let dimension = self.embedding_dim();
        match (&self.gqa_attention, &self.swiglu) {
            (Some(attention), Some(mlp)) => {
                if self.attention.embedding_dim() != dimension
                    || self.attention.num_heads() != attention.num_query_heads()
                    || attention.embedding_dim() != dimension
                    || attention.num_query_heads() != self.num_heads()
                    || mlp.input_dim() != dimension
                    || mlp.hidden_dim() != self.mlp_hidden_dim
                    || self.fc1_weights.size() != 0
                    || self.fc2_weights.size() != 0
                {
                    return Err(Error::new(
                        "GQA/SwiGLU Transformer Block parameters have incompatible shapes",
                    ));
                }
            }
            (None, None) => {
                if self.attention.q_weights().shape() != [dimension, dimension]
                    || self.fc1_weights.shape() != [dimension, self.mlp_hidden_dim]
                    || self.fc2_weights.shape() != [self.mlp_hidden_dim, dimension]
                {
                    return Err(Error::new(
                        "Transformer Block parameters have incompatible shapes",
                    ));
                }
            }
            _ => {
                return Err(Error::new(
                    "Transformer Block must configure GQA and SwiGLU together",
                ));
            }
        }
        Ok(())
    }
}


#[cfg(test)]
mod architecture_tests {
    use super::*;

    #[test]
    fn gqa_swiglu_block_forward_and_cached_forward_match() {
        let block = TransformerBlock::new_gqa_swiglu(16, 4, 2, 24, 31, 1.0e-5).unwrap();
        assert_eq!(block.attention().q_weights().size(), 0);
        assert_eq!(block.fc1_weights().size(), 0);
        assert_eq!(block.fc2_weights().size(), 0);
        let input = Tensor::random([1, 4, 16], 41, -0.5, 0.5).unwrap();
        let expected = block.forward(&input).unwrap();
        assert_eq!(expected.shape(), [1, 4, 16]);
        assert!(expected.data().iter().all(|value| value.is_finite()));

        let mut cache = block.gqa_attention().unwrap().new_kv_cache(1, 4).unwrap();
        let actual = block.forward_cached_gqa(&input, &mut cache).unwrap();
        assert_eq!(actual.shape(), expected.shape());
        for (left, right) in actual.data().iter().zip(expected.data()) {
            assert!((left - right).abs() < 1.0e-5, "cached {left} != full {right}");
        }
        assert_eq!(cache.len(), 4);
    }

    #[test]
    fn gqa_swiglu_traced_forward_reports_query_heads_and_swiglu_activations() {
        let block = TransformerBlock::new_gqa_swiglu(16, 4, 2, 24, 37, 1.0e-5).unwrap();
        let input = Tensor::random([1, 3, 16], 43, -0.5, 0.5).unwrap();
        let expected = block.forward(&input).unwrap();
        let (actual, trace) = block.forward_traced(&input).unwrap();

        assert_eq!(actual.shape(), expected.shape());
        for (left, right) in actual.data().iter().zip(expected.data()) {
            assert!((left - right).abs() < 1.0e-6);
        }
        assert_eq!(trace.attention.len(), 4);
        assert_eq!(trace.attention_entropy.len(), 4);
        assert!(trace.attention.iter().all(|head| head.len() == 9));
        assert!(trace.attention_entropy.iter().all(|value| value.is_finite()));
        assert!(trace.mlp.mean.is_finite());
        assert!(trace.mlp.max.is_finite());
        assert_eq!(trace.mlp.top_neurons.len(), 8);
    }

    #[test]
    fn legacy_block_traced_forward_remains_available() {
        let block = TransformerBlock::new(16, 4, 24, 47, 1.0e-5).unwrap();
        let input = Tensor::random([1, 3, 16], 53, -0.5, 0.5).unwrap();
        let expected = block.forward(&input).unwrap();
        let (actual, trace) = block.forward_traced(&input).unwrap();
        for (left, right) in actual.data().iter().zip(expected.data()) {
            assert!((left - right).abs() < 1.0e-6);
        }
        assert_eq!(trace.attention.len(), 4);
        assert_eq!(trace.mlp.top_neurons.len(), 8);
    }

    #[test]
    fn legacy_block_keeps_legacy_architecture() {
        let block = TransformerBlock::new(16, 4, 24, 31, 1.0e-5).unwrap();
        assert!(!block.uses_gqa());
        assert!(!block.uses_swiglu());
    }
}
