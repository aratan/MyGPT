//! TransformerBlock pre-norm ejecutado íntegramente en CUDA, con cinta de
//! activaciones residente para el backward.

use super::kv_cache::CudaLayerKvCache;
use super::tape::{ActivationTape, TapeRef};
use super::tensor::{CudaBackend, CudaBf16Tensor, CudaTensor};
use crate::error::{Error, Result};
use crate::transformer::TransformerBlock;

/// Referencias a las activaciones de un bloque retenidas en la cinta.
#[derive(Clone, Debug)]
pub struct TransformerBlockTape {
    pub input: TapeRef,
    pub normalized_attention: TapeRef,
    pub queries: TapeRef,
    pub keys: TapeRef,
    pub values: TapeRef,
    pub attention_context: TapeRef,
    pub attention_output: TapeRef,
    pub residual: TapeRef,
    pub normalized_mlp: TapeRef,
    pub mlp_hidden: TapeRef,
    pub mlp_activated: TapeRef,
    pub mlp_output: TapeRef,
}

/// Salida del forward de un bloque y sus referencias de cinta.
pub struct TransformerBlockForward {
    pub output: CudaTensor,
    pub tape: TransformerBlockTape,
}

/// Gradientes de los diez parámetros de un bloque, residentes en VRAM.
pub struct TransformerBlockGradients {
    pub norm1_gamma: CudaTensor,
    pub norm1_beta: CudaTensor,
    pub norm2_gamma: CudaTensor,
    pub norm2_beta: CudaTensor,
    pub q_weights: CudaTensor,
    pub k_weights: CudaTensor,
    pub v_weights: CudaTensor,
    pub output_weights: CudaTensor,
    pub fc1_weights: CudaTensor,
    pub fc2_weights: CudaTensor,
}

struct AttentionGradients {
    input: CudaTensor,
    q_weights: CudaTensor,
    k_weights: CudaTensor,
    v_weights: CudaTensor,
    output_weights: CudaTensor,
}

/// Copia los parámetros de un bloque CPU a VRAM y ejecuta forward en CUDA.
/// Los parámetros permanecen residentes durante toda la vida de esta estructura.
pub struct CudaTransformerBlock {
    num_heads: usize,
    epsilon: f32,
    norm1_gamma: CudaTensor,
    norm1_beta: CudaTensor,
    norm2_gamma: CudaTensor,
    norm2_beta: CudaTensor,
    q_weights: CudaTensor,
    k_weights: CudaTensor,
    v_weights: CudaTensor,
    output_weights: CudaTensor,
    fc1_weights: CudaTensor,
    fc2_weights: CudaTensor,
    q_weights_bf16: Option<CudaBf16Tensor>,
    k_weights_bf16: Option<CudaBf16Tensor>,
    v_weights_bf16: Option<CudaBf16Tensor>,
    output_weights_bf16: Option<CudaBf16Tensor>,
    fc1_weights_bf16: Option<CudaBf16Tensor>,
    fc2_weights_bf16: Option<CudaBf16Tensor>,
}

impl CudaTransformerBlock {
    /// Sube una única vez todos los parámetros del bloque CPU a VRAM.
    pub fn from_cpu(backend: &CudaBackend, block: &TransformerBlock) -> Result<Self> {
        Self::from_cpu_with_precision(backend, block, false)
    }

    /// `bf16` crea copias BF16 para las proyecciones; los pesos maestros
    /// permanecen en FP32.
    pub fn from_cpu_with_precision(
        backend: &CudaBackend,
        block: &TransformerBlock,
        bf16: bool,
    ) -> Result<Self> {
        let attention = block.attention();
        let q_weights = backend.upload(attention.q_weights())?;
        let k_weights = backend.upload(attention.k_weights())?;
        let v_weights = backend.upload(attention.v_weights())?;
        let output_weights = backend.upload(attention.output_weights())?;
        let fc1_weights = backend.upload(block.fc1_weights())?;
        let fc2_weights = backend.upload(block.fc2_weights())?;
        Ok(Self {
            num_heads: block.num_heads(),
            epsilon: block.epsilon(),
            norm1_gamma: backend.upload(block.norm1().gamma())?,
            norm1_beta: backend.upload(block.norm1().beta())?,
            norm2_gamma: backend.upload(block.norm2().gamma())?,
            norm2_beta: backend.upload(block.norm2().beta())?,
            q_weights_bf16: if bf16 {
                Some(backend.upload_bf16(attention.q_weights())?)
            } else {
                None
            },
            k_weights_bf16: if bf16 {
                Some(backend.upload_bf16(attention.k_weights())?)
            } else {
                None
            },
            v_weights_bf16: if bf16 {
                Some(backend.upload_bf16(attention.v_weights())?)
            } else {
                None
            },
            output_weights_bf16: if bf16 {
                Some(backend.upload_bf16(attention.output_weights())?)
            } else {
                None
            },
            fc1_weights_bf16: if bf16 {
                Some(backend.upload_bf16(block.fc1_weights())?)
            } else {
                None
            },
            fc2_weights_bf16: if bf16 {
                Some(backend.upload_bf16(block.fc2_weights())?)
            } else {
                None
            },
            q_weights,
            k_weights,
            v_weights,
            output_weights,
            fc1_weights,
            fc2_weights,
        })
    }

    /// Ejecuta LayerNorm -> atención causal -> residual -> LayerNorm -> MLP GELU -> residual.
    pub fn forward(&self, backend: &CudaBackend, input: &CudaTensor) -> Result<CudaTensor> {
        self.validate_input(input)?;
        let normalized_attention = backend.layer_norm_last_dim(
            input,
            &self.norm1_gamma,
            &self.norm1_beta,
            self.epsilon,
        )?;
        let attention = match (
            &self.q_weights_bf16,
            &self.k_weights_bf16,
            &self.v_weights_bf16,
            &self.output_weights_bf16,
        ) {
            (Some(q), Some(k), Some(v), Some(output)) => {
                backend.multi_head_attention_activations_bf16(
                    &normalized_attention,
                    q,
                    k,
                    v,
                    output,
                    self.num_heads,
                )?
            }
            _ => backend.multi_head_attention_activations(
                &normalized_attention,
                &self.q_weights,
                &self.k_weights,
                &self.v_weights,
                &self.output_weights,
                self.num_heads,
            )?,
        };
        let residual = backend.add(input, &attention.output)?;
        let normalized_mlp = backend.layer_norm_last_dim(
            &residual,
            &self.norm2_gamma,
            &self.norm2_beta,
            self.epsilon,
        )?;
        let hidden = self.linear(
            backend,
            &normalized_mlp,
            &self.fc1_weights,
            &self.fc1_weights_bf16,
        )?;
        let activated = backend.gelu(&hidden)?;
        let mlp_output = self.linear(
            backend,
            &activated,
            &self.fc2_weights,
            &self.fc2_weights_bf16,
        )?;
        backend.add(&residual, &mlp_output)
    }

    /// Forward que retiene en la cinta todas las activaciones del backward.
    /// El tensor de entrada se cede a la cinta; la salida se devuelve.
    /// Forward de tokens nuevos reutilizando la KV cache residente de la capa.
    pub fn forward_cached(
        &self,
        backend: &CudaBackend,
        input: &CudaTensor,
        cache: &mut CudaLayerKvCache,
    ) -> Result<CudaTensor> {
        self.validate_input(input)?;
        let normalized_attention = backend.layer_norm_last_dim(
            input,
            &self.norm1_gamma,
            &self.norm1_beta,
            self.epsilon,
        )?;
        let (q_weights, k_weights, v_weights) = if let (Some(q), Some(k), Some(v)) = (
            &self.q_weights_bf16,
            &self.k_weights_bf16,
            &self.v_weights_bf16,
        ) {
            let quantized = backend.to_bf16(&normalized_attention)?;
            (
                backend.linear_bf16_input(&quantized, q)?,
                backend.linear_bf16_input(&quantized, k)?,
                backend.linear_bf16_input(&quantized, v)?,
            )
        } else {
            (
                backend.linear(&normalized_attention, &self.q_weights)?,
                backend.linear(&normalized_attention, &self.k_weights)?,
                backend.linear(&normalized_attention, &self.v_weights)?,
            )
        };
        let queries = backend.split_heads(&q_weights, self.num_heads)?;
        let keys = backend.split_heads(&k_weights, self.num_heads)?;
        let values = backend.split_heads(&v_weights, self.num_heads)?;
        let offset = cache.append(backend, &keys, &values)?;
        let attended = backend.cached_attention(&queries, &cache.keys, &cache.values, offset)?;
        let context = backend.merge_heads(&attended)?;
        let attention_output = self.linear(
            backend,
            &context,
            &self.output_weights,
            &self.output_weights_bf16,
        )?;
        let (residual, normalized_mlp) = backend.add_layer_norm_last_dim(
            input,
            &attention_output,
            &self.norm2_gamma,
            &self.norm2_beta,
            self.epsilon,
        )?;
        let hidden = self.linear(
            backend,
            &normalized_mlp,
            &self.fc1_weights,
            &self.fc1_weights_bf16,
        )?;
        let activated = backend.gelu(&hidden)?;
        let mlp_output = self.linear(
            backend,
            &activated,
            &self.fc2_weights,
            &self.fc2_weights_bf16,
        )?;
        backend.add(&residual, &mlp_output)
    }

    fn linear(
        &self,
        backend: &CudaBackend,
        input: &CudaTensor,
        weights: &CudaTensor,
        weights_bf16: &Option<CudaBf16Tensor>,
    ) -> Result<CudaTensor> {
        match weights_bf16 {
            Some(weights) => backend.linear_bf16(input, weights),
            None => backend.linear(input, weights),
        }
    }

    pub fn forward_tape(
        &self,
        backend: &CudaBackend,
        input: CudaTensor,
        tape: &mut ActivationTape,
    ) -> Result<TransformerBlockForward> {
        self.validate_input(&input)?;
        let input = tape.record("block.input", input);
        let normalized_attention = backend.layer_norm_last_dim(
            tape.get(input)?,
            &self.norm1_gamma,
            &self.norm1_beta,
            self.epsilon,
        )?;
        let normalized_attention = tape.record("block.norm1", normalized_attention);
        let attention = match (
            &self.q_weights_bf16,
            &self.k_weights_bf16,
            &self.v_weights_bf16,
            &self.output_weights_bf16,
        ) {
            (Some(q), Some(k), Some(v), Some(output)) => {
                backend.multi_head_attention_activations_bf16(
                    tape.get(normalized_attention)?,
                    q,
                    k,
                    v,
                    output,
                    self.num_heads,
                )?
            }
            _ => backend.multi_head_attention_activations(
                tape.get(normalized_attention)?,
                &self.q_weights,
                &self.k_weights,
                &self.v_weights,
                &self.output_weights,
                self.num_heads,
            )?,
        };
        let queries = tape.record("attention.queries", attention.queries);
        let keys = tape.record("attention.keys", attention.keys);
        let values = tape.record("attention.values", attention.values);
        let attention_context = tape.record("attention.context", attention.context);
        let attention_output = tape.record("attention.output", attention.output);
        let residual = backend.add(tape.get(input)?, tape.get(attention_output)?)?;
        let residual = tape.record("block.residual", residual);
        let normalized_mlp = backend.layer_norm_last_dim(
            tape.get(residual)?,
            &self.norm2_gamma,
            &self.norm2_beta,
            self.epsilon,
        )?;
        let normalized_mlp = tape.record("block.norm2", normalized_mlp);
        let mlp_hidden = self.linear(
            backend,
            tape.get(normalized_mlp)?,
            &self.fc1_weights,
            &self.fc1_weights_bf16,
        )?;
        let mlp_hidden = tape.record("block.mlp_hidden", mlp_hidden);
        let mlp_activated = backend.gelu(tape.get(mlp_hidden)?)?;
        let mlp_activated = tape.record("block.mlp_activated", mlp_activated);
        let mlp_output = self.linear(
            backend,
            tape.get(mlp_activated)?,
            &self.fc2_weights,
            &self.fc2_weights_bf16,
        )?;
        let mlp_output = tape.record("block.mlp_output", mlp_output);
        let output = backend.add(tape.get(residual)?, tape.get(mlp_output)?)?;
        Ok(TransformerBlockForward {
            output,
            tape: TransformerBlockTape {
                input,
                normalized_attention,
                queries,
                keys,
                values,
                attention_context,
                attention_output,
                residual,
                normalized_mlp,
                mlp_hidden,
                mlp_activated,
                mlp_output,
            },
        })
    }

    /// Backward del bloque leyendo las activaciones de la cinta.
    /// Devuelve el gradiente de entrada y los gradientes de sus parámetros.
    pub fn backward(
        &self,
        backend: &CudaBackend,
        tape: &ActivationTape,
        handles: &TransformerBlockTape,
        output_gradient: &CudaTensor,
    ) -> Result<(CudaTensor, TransformerBlockGradients)> {
        let output = tape.get(handles.mlp_output)?;
        if output.shape() != output_gradient.shape() {
            return Err(Error::new(
                "El gradiente de salida no coincide con la salida del bloque CUDA",
            ));
        }
        let activated = tape.get(handles.mlp_activated)?;
        let hidden = tape.get(handles.mlp_hidden)?;
        let normalized_mlp = tape.get(handles.normalized_mlp)?;
        let residual = tape.get(handles.residual)?;
        let input = tape.get(handles.input)?;

        let (activated_gradient, fc2_weights) = self.linear_backward(
            backend,
            activated,
            &self.fc2_weights,
            &self.fc2_weights_bf16,
            output_gradient,
        )?;
        let hidden_gradient = backend.gelu_backward(hidden, &activated_gradient)?;
        let (normalized_mlp_gradient, fc1_weights) = self.linear_backward(
            backend,
            normalized_mlp,
            &self.fc1_weights,
            &self.fc1_weights_bf16,
            &hidden_gradient,
        )?;
        let (norm2_input_gradient, norm2_gamma, norm2_beta) = backend
            .layer_norm_backward_last_dim(
                residual,
                &self.norm2_gamma,
                &normalized_mlp_gradient,
                self.epsilon,
            )?;
        // Residual: d(residual) = d(salida) + d(LayerNorm2).
        let residual_gradient = backend.add(output_gradient, &norm2_input_gradient)?;

        let attention = self.attention_backward(backend, tape, handles, &residual_gradient)?;
        let (norm1_input_gradient, norm1_gamma, norm1_beta) = backend
            .layer_norm_backward_last_dim(
                input,
                &self.norm1_gamma,
                &attention.input,
                self.epsilon,
            )?;
        let input_gradient = backend.add(&residual_gradient, &norm1_input_gradient)?;

        Ok((
            input_gradient,
            TransformerBlockGradients {
                norm1_gamma,
                norm1_beta,
                norm2_gamma,
                norm2_beta,
                q_weights: attention.q_weights,
                k_weights: attention.k_weights,
                v_weights: attention.v_weights,
                output_weights: attention.output_weights,
                fc1_weights,
                fc2_weights,
            },
        ))
    }

    fn attention_backward(
        &self,
        backend: &CudaBackend,
        tape: &ActivationTape,
        handles: &TransformerBlockTape,
        gradient: &CudaTensor,
    ) -> Result<AttentionGradients> {
        let context = tape.get(handles.attention_context)?;
        let attention_input = tape.get(handles.normalized_attention)?;
        let queries = tape.get(handles.queries)?;
        let keys = tape.get(handles.keys)?;
        let values = tape.get(handles.values)?;

        // Salida = context · Wo
        let (context_gradient, output_weights) = self.linear_backward(
            backend,
            context,
            &self.output_weights,
            &self.output_weights_bf16,
            gradient,
        )?;
        // merge_heads y split_heads son permutaciones inversas.
        let attended_gradient = backend.split_heads(&context_gradient, self.num_heads)?;
        let (queries_gradient, keys_gradient, values_gradient) =
            backend.causal_attention_backward(queries, keys, values, &attended_gradient)?;
        let flat_queries = backend.merge_heads(&queries_gradient)?;
        let flat_keys = backend.merge_heads(&keys_gradient)?;
        let flat_values = backend.merge_heads(&values_gradient)?;

        let (query_input_gradient, q_weights) = self.linear_backward(
            backend,
            attention_input,
            &self.q_weights,
            &self.q_weights_bf16,
            &flat_queries,
        )?;
        let (key_input_gradient, k_weights) = self.linear_backward(
            backend,
            attention_input,
            &self.k_weights,
            &self.k_weights_bf16,
            &flat_keys,
        )?;
        let (value_input_gradient, v_weights) = self.linear_backward(
            backend,
            attention_input,
            &self.v_weights,
            &self.v_weights_bf16,
            &flat_values,
        )?;
        let combined = backend.add(&query_input_gradient, &key_input_gradient)?;
        let input = backend.add(&combined, &value_input_gradient)?;
        Ok(AttentionGradients {
            input,
            q_weights,
            k_weights,
            v_weights,
            output_weights,
        })
    }

    fn linear_backward(
        &self,
        backend: &CudaBackend,
        input: &CudaTensor,
        weights: &CudaTensor,
        weights_bf16: &Option<CudaBf16Tensor>,
        gradient: &CudaTensor,
    ) -> Result<(CudaTensor, CudaTensor)> {
        match weights_bf16 {
            Some(weights) => backend.linear_backward_bf16(input, weights, gradient),
            None => backend.linear_backward(input, weights, gradient),
        }
    }

    /// Refresca las copias BF16 tras actualizar los pesos maestros FP32.
    pub(crate) fn refresh_bf16_weights(&mut self, backend: &CudaBackend) -> Result<()> {
        if let Some(weights) = &mut self.q_weights_bf16 {
            backend.refresh_bf16(&self.q_weights, weights)?;
        }
        if let Some(weights) = &mut self.k_weights_bf16 {
            backend.refresh_bf16(&self.k_weights, weights)?;
        }
        if let Some(weights) = &mut self.v_weights_bf16 {
            backend.refresh_bf16(&self.v_weights, weights)?;
        }
        if let Some(weights) = &mut self.output_weights_bf16 {
            backend.refresh_bf16(&self.output_weights, weights)?;
        }
        if let Some(weights) = &mut self.fc1_weights_bf16 {
            backend.refresh_bf16(&self.fc1_weights, weights)?;
        }
        if let Some(weights) = &mut self.fc2_weights_bf16 {
            backend.refresh_bf16(&self.fc2_weights, weights)?;
        }
        Ok(())
    }

    /// Parámetro residente por slot canónico (0..10, mismo orden que `GPT`).
    pub fn parameter(&self, slot: usize) -> Option<&CudaTensor> {
        Some(match slot {
            0 => &self.norm1_gamma,
            1 => &self.norm1_beta,
            2 => &self.norm2_gamma,
            3 => &self.norm2_beta,
            4 => &self.q_weights,
            5 => &self.k_weights,
            6 => &self.v_weights,
            7 => &self.output_weights,
            8 => &self.fc1_weights,
            9 => &self.fc2_weights,
            _ => return None,
        })
    }

    /// Parámetro residente mutable por slot canónico.
    pub fn parameter_mut(&mut self, slot: usize) -> Option<&mut CudaTensor> {
        Some(match slot {
            0 => &mut self.norm1_gamma,
            1 => &mut self.norm1_beta,
            2 => &mut self.norm2_gamma,
            3 => &mut self.norm2_beta,
            4 => &mut self.q_weights,
            5 => &mut self.k_weights,
            6 => &mut self.v_weights,
            7 => &mut self.output_weights,
            8 => &mut self.fc1_weights,
            9 => &mut self.fc2_weights,
            _ => return None,
        })
    }

    fn validate_input(&self, input: &CudaTensor) -> Result<()> {
        if input.shape().len() != 3 || input.shape()[2] != self.norm1_gamma.shape()[0] {
            return Err(Error::new(
                "CUDA TransformerBlock espera [batch, seq, embedding]",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Tensor;

    fn runtime_and_backend() -> Option<(crate::cuda::CudaRuntime, CudaBackend)> {
        let runtime = crate::cuda::CudaRuntime::discover().ok()?;
        let backend = CudaBackend::new(&runtime, 0).ok()?;
        Some((runtime, backend))
    }

    #[test]
    fn transformer_block_matches_cpu_when_cuda_is_available() {
        let (_, backend) = match runtime_and_backend() {
            Some(value) => value,
            None => return,
        };
        let cpu_block = TransformerBlock::new(8, 2, 16, 1234, 1.0e-5).unwrap();
        let input = Tensor::new(
            vec![2, 3, 8],
            (0..48).map(|i| (i as f32 - 24.0) * 0.017).collect(),
        )
        .unwrap();
        let expected = cpu_block.forward(&input).unwrap();
        let gpu_block = CudaTransformerBlock::from_cpu(&backend, &cpu_block).unwrap();
        let gpu_input = backend.upload(&input).unwrap();
        let actual = gpu_block.forward(&backend, &gpu_input).unwrap();
        let actual = backend.to_host(&actual).unwrap();
        backend.synchronize().unwrap();

        assert_eq!(actual.shape(), expected.shape());
        for (got, want) in actual.data().iter().zip(expected.data()) {
            assert!((got - want).abs() < 8.0e-4, "CUDA {got} != CPU {want}");
        }
    }

    #[test]
    fn transformer_block_rejects_wrong_embedding_dimension() {
        let (_, backend) = match runtime_and_backend() {
            Some(value) => value,
            None => return,
        };
        let cpu_block = TransformerBlock::new(8, 2, 16, 1234, 1.0e-5).unwrap();
        let gpu_block = CudaTransformerBlock::from_cpu(&backend, &cpu_block).unwrap();
        let invalid = backend.zeros(vec![1, 2, 7]).unwrap();
        assert!(gpu_block.forward(&backend, &invalid).is_err());
    }

    #[test]
    fn transformer_block_backward_matches_cpu_when_cuda_is_available() {
        let (_, backend) = match runtime_and_backend() {
            Some(value) => value,
            None => return,
        };
        let cpu_block = TransformerBlock::new(8, 2, 16, 77, 1.0e-5).unwrap();
        let input = Tensor::new(
            vec![2, 3, 8],
            (0..48).map(|i| (i as f32 - 11.0) * 0.031).collect(),
        )
        .unwrap();
        let output_gradient = Tensor::new(
            vec![2, 3, 8],
            (0..48).map(|i| (i as f32 + 3.0) * -0.019).collect(),
        )
        .unwrap();

        let cpu = crate::backprop::transformer_block_backward(&cpu_block, &input, &output_gradient)
            .unwrap();

        let gpu_block = CudaTransformerBlock::from_cpu(&backend, &cpu_block).unwrap();
        let mut tape = ActivationTape::new();
        let forward = gpu_block
            .forward_tape(&backend, backend.upload(&input).unwrap(), &mut tape)
            .unwrap();
        let gpu_gradient = backend.upload(&output_gradient).unwrap();
        let (input_gradient, gradients) = gpu_block
            .backward(&backend, &tape, &forward.tape, &gpu_gradient)
            .unwrap();
        backend.synchronize().unwrap();

        let check = |name: &str, actual: &CudaTensor, expected: &Tensor| {
            let actual = backend.to_host(actual).unwrap();
            assert_eq!(actual.shape(), expected.shape(), "{name} shape");
            let mut worst = 0.0f32;
            for (got, want) in actual.data().iter().zip(expected.data()) {
                worst = worst.max((got - want).abs());
            }
            assert!(worst < 2.0e-4, "{name} diff {worst}");
        };
        check("input", &input_gradient, &cpu.input_gradient);
        check(
            "norm1.gamma",
            &gradients.norm1_gamma,
            &cpu.parameters.norm1.gamma,
        );
        check(
            "norm1.beta",
            &gradients.norm1_beta,
            &cpu.parameters.norm1.beta,
        );
        check(
            "norm2.gamma",
            &gradients.norm2_gamma,
            &cpu.parameters.norm2.gamma,
        );
        check(
            "norm2.beta",
            &gradients.norm2_beta,
            &cpu.parameters.norm2.beta,
        );
        check(
            "q",
            &gradients.q_weights,
            &cpu.parameters.attention.q_weights,
        );
        check(
            "k",
            &gradients.k_weights,
            &cpu.parameters.attention.k_weights,
        );
        check(
            "v",
            &gradients.v_weights,
            &cpu.parameters.attention.v_weights,
        );
        check(
            "attn.out",
            &gradients.output_weights,
            &cpu.parameters.attention.output_weights,
        );
        check("fc1", &gradients.fc1_weights, &cpu.parameters.fc1_weights);
        check("fc2", &gradients.fc2_weights, &cpu.parameters.fc2_weights);
    }
}
