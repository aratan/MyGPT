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
    // SwiGLU-specific activations (only used when uses_swiglu is true)
    pub mlp_gate: Option<TapeRef>,
    pub mlp_up: Option<TapeRef>,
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
    pub gate_weights: Option<CudaTensor>,
    pub up_weights: Option<CudaTensor>,
    pub down_weights: Option<CudaTensor>,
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
    num_kv_heads: usize,
    uses_gqa: bool,
    uses_swiglu: bool,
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
    gate_weights: CudaTensor,
    up_weights: CudaTensor,
    down_weights: CudaTensor,
    q_weights_bf16: Option<CudaBf16Tensor>,
    k_weights_bf16: Option<CudaBf16Tensor>,
    v_weights_bf16: Option<CudaBf16Tensor>,
    output_weights_bf16: Option<CudaBf16Tensor>,
    fc1_weights_bf16: Option<CudaBf16Tensor>,
    fc2_weights_bf16: Option<CudaBf16Tensor>,
    gate_weights_bf16: Option<CudaBf16Tensor>,
    up_weights_bf16: Option<CudaBf16Tensor>,
    down_weights_bf16: Option<CudaBf16Tensor>,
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
        let uses_gqa = block.uses_gqa();
        let uses_swiglu = block.uses_swiglu();
        
        if uses_gqa != uses_swiglu {
            return Err(Error::new(
                "CUDA requiere que GQA y SwiGLU se configuren juntos",
            ));
        }
        
        let attention = block.attention();
        let (q_source, k_source, v_source, o_source) = if uses_gqa {
            let gqa = block
                .gqa_attention()
                .ok_or_else(|| Error::new("GQA attention module missing"))?;
            (
                gqa.q_weights(),
                gqa.k_weights(),
                gqa.v_weights(),
                gqa.output_weights(),
            )
        } else {
            (
                attention.q_weights(),
                attention.k_weights(),
                attention.v_weights(),
                attention.output_weights(),
            )
        };
        let q_weights = backend.upload(q_source)?;
        let k_weights = backend.upload(k_source)?;
        let v_weights = backend.upload(v_source)?;
        let output_weights = backend.upload(o_source)?;

        let swiglu = block.swiglu();
        let (fc1_weights, fc2_weights, gate_weights, up_weights, down_weights) = if uses_swiglu {
            let swiglu = swiglu.ok_or_else(|| Error::new("SwiGLU module missing"))?;
            let gate = backend.upload(swiglu.gate_weights())?;
            let up = backend.upload(swiglu.up_weights())?;
            let down = backend.upload(swiglu.down_weights())?;
            // Create dummy fc1/fc2 for compatibility (they won't be used)
            let dummy_fc1 = backend.zeros([1, 1])?;
            let dummy_fc2 = backend.zeros([1, 1])?;
            (dummy_fc1, dummy_fc2, gate, up, down)
        } else {
            let fc1 = backend.upload(block.fc1_weights())?;
            let fc2 = backend.upload(block.fc2_weights())?;
            // Create dummy gate/up/down for compatibility
            let dummy_gate = backend.zeros([1, 1])?;
            let dummy_up = backend.zeros([1, 1])?;
            let dummy_down = backend.zeros([1, 1])?;
            (fc1, fc2, dummy_gate, dummy_up, dummy_down)
        };
        
        let num_kv_heads = if uses_gqa {
            block.gqa_attention().map(|gqa| gqa.num_kv_heads()).unwrap_or(1)
        } else {
            block.num_heads()
        };
        
        Ok(Self {
            num_heads: block.num_heads(),
            num_kv_heads,
            uses_gqa,
            uses_swiglu,
            epsilon: block.epsilon(),
            norm1_gamma: backend.upload(block.norm1().gamma())?,
            norm1_beta: backend.upload(block.norm1().beta())?,
            norm2_gamma: backend.upload(block.norm2().gamma())?,
            norm2_beta: backend.upload(block.norm2().beta())?,
            q_weights_bf16: if bf16 {
                Some(backend.upload_bf16(q_source)?)
            } else {
                None
            },
            k_weights_bf16: if bf16 {
                Some(backend.upload_bf16(k_source)?)
            } else {
                None
            },
            v_weights_bf16: if bf16 {
                Some(backend.upload_bf16(v_source)?)
            } else {
                None
            },
            output_weights_bf16: if bf16 {
                Some(backend.upload_bf16(o_source)?)
            } else {
                None
            },
            fc1_weights_bf16: if bf16 && !uses_swiglu {
                Some(backend.upload_bf16(block.fc1_weights())?)
            } else {
                None
            },
            fc2_weights_bf16: if bf16 && !uses_swiglu {
                Some(backend.upload_bf16(block.fc2_weights())?)
            } else {
                None
            },
            gate_weights_bf16: if bf16 && uses_swiglu {
                Some(backend.upload_bf16(block.swiglu().unwrap().gate_weights())?)
            } else {
                None
            },
            up_weights_bf16: if bf16 && uses_swiglu {
                Some(backend.upload_bf16(block.swiglu().unwrap().up_weights())?)
            } else {
                None
            },
            down_weights_bf16: if bf16 && uses_swiglu {
                Some(backend.upload_bf16(block.swiglu().unwrap().down_weights())?)
            } else {
                None
            },
            q_weights,
            k_weights,
            v_weights,
            output_weights,
            fc1_weights,
            fc2_weights,
            gate_weights,
            up_weights,
            down_weights,
        })
    }

    /// Ejecuta LayerNorm -> atención causal -> residual -> LayerNorm -> MLP -> residual.
    /// Soporta tanto MHA+GELU (legacy) como GQA+SwiGLU (avanzado).
    pub fn uses_gqa(&self) -> bool {
        self.uses_gqa
    }

    pub fn uses_swiglu(&self) -> bool {
        self.uses_swiglu
    }

    pub fn num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }

    pub fn forward(&self, backend: &CudaBackend, input: &CudaTensor) -> Result<CudaTensor> {
        self.validate_input(input)?;
        let normalized_attention = backend.layer_norm_last_dim(
            input,
            &self.norm1_gamma,
            &self.norm1_beta,
            self.epsilon,
        )?;
        
        // Attention path: GQA or legacy MHA
        let attention_output = if self.uses_gqa {
            // GQA: project to Q, K, V, split heads, compute attention, merge
            let q_proj = backend.linear(&normalized_attention, &self.q_weights)?;
            let k_proj = backend.linear(&normalized_attention, &self.k_weights)?;
            let v_proj = backend.linear(&normalized_attention, &self.v_weights)?;
            
            // Split into heads: Q has num_heads, K/V have num_kv_heads
            let queries = backend.split_heads(&q_proj, self.num_heads)?;
            let keys = backend.split_heads(&k_proj, self.num_kv_heads)?;
            let values = backend.split_heads(&v_proj, self.num_kv_heads)?;
            
            // Compute GQA attention
            let attended = backend.gqa_causal_attention(
                &queries,
                &keys,
                &values,
                self.num_heads,
                self.num_kv_heads,
            )?;
            
            // Merge heads and project to output
            let context = backend.merge_heads(&attended)?;
            backend.linear(&context, &self.output_weights)?
        } else {
            // Legacy MHA
            backend.multi_head_attention_activations(
                &normalized_attention,
                &self.q_weights,
                &self.k_weights,
                &self.v_weights,
                &self.output_weights,
                self.num_heads,
            )?.output
        };
        
        let residual = backend.add(input, &attention_output)?;
        let normalized_mlp = backend.layer_norm_last_dim(
            &residual,
            &self.norm2_gamma,
            &self.norm2_beta,
            self.epsilon,
        )?;
        
        // MLP path: SwiGLU or legacy GELU
        let mlp_output = if self.uses_swiglu {
            // SwiGLU: down(SiLU(gate(x)) * up(x))
            let gate_hidden = backend.linear(&normalized_mlp, &self.gate_weights)?;
            let up_hidden = backend.linear(&normalized_mlp, &self.up_weights)?;
            let silu_gate = backend.silu(&gate_hidden)?;
            let product = backend.mul(&silu_gate, &up_hidden)?;
            backend.linear(&product, &self.down_weights)?
        } else {
            // Legacy GELU: fc2(GELU(fc1(x)))
            let hidden = backend.linear(&normalized_mlp, &self.fc1_weights)?;
            let activated = backend.gelu(&hidden)?;
            backend.linear(&activated, &self.fc2_weights)?
        };
        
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
        let keys = backend.split_heads(&k_weights, self.num_kv_heads)?;
        let values = backend.split_heads(&v_weights, self.num_kv_heads)?;
        let offset = cache.append(backend, &keys, &values)?;
        let attended = if self.uses_gqa {
            backend.gqa_cached_attention(
                &queries,
                &cache.keys,
                &cache.values,
                offset,
                self.num_heads,
                self.num_kv_heads,
            )?
        } else {
            backend.cached_attention(&queries, &cache.keys, &cache.values, offset)?
        };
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
        let mlp_output = if self.uses_swiglu {
            let gate_hidden = self.linear(
                backend,
                &normalized_mlp,
                &self.gate_weights,
                &self.gate_weights_bf16,
            )?;
            let up_hidden = self.linear(
                backend,
                &normalized_mlp,
                &self.up_weights,
                &self.up_weights_bf16,
            )?;
            let silu_gate = backend.silu(&gate_hidden)?;
            let product = backend.mul(&silu_gate, &up_hidden)?;
            self.linear(
                backend,
                &product,
                &self.down_weights,
                &self.down_weights_bf16,
            )?
        } else {
            let hidden = self.linear(
                backend,
                &normalized_mlp,
                &self.fc1_weights,
                &self.fc1_weights_bf16,
            )?;
            let activated = backend.gelu(&hidden)?;
            self.linear(
                backend,
                &activated,
                &self.fc2_weights,
                &self.fc2_weights_bf16,
            )?
        };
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
        
        // Attention path: GQA or legacy MHA
        let (queries, keys, values, attention_context, attention_output) = if self.uses_gqa {
            // GQA: project, split heads, compute attention, merge
            let q_proj = backend.linear(tape.get(normalized_attention)?, &self.q_weights)?;
            let k_proj = backend.linear(tape.get(normalized_attention)?, &self.k_weights)?;
            let v_proj = backend.linear(tape.get(normalized_attention)?, &self.v_weights)?;
            
            let queries_split = backend.split_heads(&q_proj, self.num_heads)?;
            let keys_split = backend.split_heads(&k_proj, self.num_kv_heads)?;
            let values_split = backend.split_heads(&v_proj, self.num_kv_heads)?;
            let queries_ref = tape.record("attention.queries", queries_split);
            let keys_ref = tape.record("attention.keys", keys_split);
            let values_ref = tape.record("attention.values", values_split);
            
            let attended = backend.gqa_causal_attention(
                tape.get(queries_ref)?,
                tape.get(keys_ref)?,
                tape.get(values_ref)?,
                self.num_heads,
                self.num_kv_heads,
            )?;
            let merged = backend.merge_heads(&attended)?;
            let context_ref = tape.record("attention.context", merged);
            let output = backend.linear(tape.get(context_ref)?, &self.output_weights)?;
            let attention_output_ref = tape.record("attention.output", output);
            (queries_ref, keys_ref, values_ref, context_ref, attention_output_ref)
        } else {
            // Legacy MHA
            let attention = backend.multi_head_attention_activations(
                tape.get(normalized_attention)?,
                &self.q_weights,
                &self.k_weights,
                &self.v_weights,
                &self.output_weights,
                self.num_heads,
            )?;
            let queries = tape.record("attention.queries", attention.queries);
            let keys = tape.record("attention.keys", attention.keys);
            let values = tape.record("attention.values", attention.values);
            let attention_context = tape.record("attention.context", attention.context);
            let attention_output = tape.record("attention.output", attention.output);
            (queries, keys, values, attention_context, attention_output)
        };
        
        let residual = backend.add(tape.get(input)?, tape.get(attention_output)?)?;
        let residual = tape.record("block.residual", residual);
        let normalized_mlp = backend.layer_norm_last_dim(
            tape.get(residual)?,
            &self.norm2_gamma,
            &self.norm2_beta,
            self.epsilon,
        )?;
        let normalized_mlp = tape.record("block.norm2", normalized_mlp);
        
        // MLP path: SwiGLU or legacy GELU
        let (mlp_hidden, mlp_activated, mlp_output, mlp_gate, mlp_up) = if self.uses_swiglu {
            // SwiGLU: down(SiLU(gate(x)) * up(x))
            let gate_hidden = backend.linear(tape.get(normalized_mlp)?, &self.gate_weights)?;
            let up_hidden = backend.linear(tape.get(normalized_mlp)?, &self.up_weights)?;
            
            let mlp_gate_ref = tape.record("block.mlp_gate", gate_hidden);
            let mlp_up_ref = tape.record("block.mlp_up", up_hidden);
            
            let silu_gate = backend.silu(tape.get(mlp_gate_ref)?)?;
            let product = backend.mul(&silu_gate, tape.get(mlp_up_ref)?)?;
            let mlp_activated = tape.record("block.mlp_activated", product);
            
            let output = backend.linear(tape.get(mlp_activated)?, &self.down_weights)?;
            let mlp_output = tape.record("block.mlp_output", output);
            (mlp_gate_ref, mlp_activated, mlp_output, Some(mlp_gate_ref), Some(mlp_up_ref))
        } else {
            // Legacy GELU: fc2(GELU(fc1(x)))
            let hidden = backend.linear(tape.get(normalized_mlp)?, &self.fc1_weights)?;
            let mlp_hidden = tape.record("block.mlp_hidden", hidden);
            
            let activated = backend.gelu(tape.get(mlp_hidden)?)?;
            let mlp_activated = tape.record("block.mlp_activated", activated);
            
            let output = backend.linear(tape.get(mlp_activated)?, &self.fc2_weights)?;
            let mlp_output = tape.record("block.mlp_output", output);
            (mlp_hidden, mlp_activated, mlp_output, None, None)
        };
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
                mlp_gate,
                mlp_up,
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

        // MLP backward: SwiGLU or legacy GELU
        let (normalized_mlp_gradient, mlp_grads, swiglu_grads) = if self.uses_swiglu {
            // SwiGLU backward: down(SiLU(gate(x)) * up(x))
            let gate_hidden = tape.get(handles.mlp_gate.ok_or_else(|| Error::new("SwiGLU gate activation missing"))?)?;
            let up_hidden = tape.get(handles.mlp_up.ok_or_else(|| Error::new("SwiGLU up activation missing"))?)?;
            
            // Gradient through down_weights
            let (product_gradient, down_weights) =
                backend.linear_backward(activated, &self.down_weights, output_gradient)?;
            
            // Gradient through SiLU(gate) * up
            let silu_gate = backend.silu(&gate_hidden)?;
            let gate_gradient = backend.mul(&product_gradient, &up_hidden)?;
            let up_gradient = backend.mul(&product_gradient, &silu_gate)?;
            
            // Gradient through SiLU: d(SiLU(g)) = SiLU'(g) * dg
            let silu_gate_grad = backend.silu_backward(&gate_hidden, &gate_gradient)?;
            
            // Gradients through gate and up weights
            let (normalized_mlp_gradient, gate_weights) =
                backend.linear_backward(normalized_mlp, &self.gate_weights, &silu_gate_grad)?;
            let (_, up_weights) =
                backend.linear_backward(normalized_mlp, &self.up_weights, &up_gradient)?;
            
            (
                normalized_mlp_gradient,
                None,
                Some((gate_weights, up_weights, down_weights)),
            )
        } else {
            // Legacy GELU backward: fc2(GELU(fc1(x)))
            let (activated_gradient, fc2_weights) =
                backend.linear_backward(activated, &self.fc2_weights, output_gradient)?;
            let hidden_gradient = backend.gelu_backward(hidden, &activated_gradient)?;
            let (normalized_mlp_gradient, fc1_weights) =
                backend.linear_backward(normalized_mlp, &self.fc1_weights, &hidden_gradient)?;
            
            (normalized_mlp_gradient, Some((fc1_weights, fc2_weights)), None)
        };
        
        // Use computed gradients for the active MLP; unused path gets dummy tensors.
        let (fc1_grad, fc2_grad) = if let Some((fc1, fc2)) = mlp_grads {
            (fc1, fc2)
        } else {
            (backend.zeros([1, 1])?, backend.zeros([1, 1])?)
        };
        let (gate_grad, up_grad, down_grad) = match swiglu_grads {
            Some((gate, up, down)) => (Some(gate), Some(up), Some(down)),
            None => (None, None, None),
        };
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
                fc1_weights: fc1_grad,
                fc2_weights: fc2_grad,
                gate_weights: gate_grad,
                up_weights: up_grad,
                down_weights: down_grad,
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
        let (context_gradient, output_weights) =
            backend.linear_backward(context, &self.output_weights, gradient)?;
        // merge_heads y split_heads son permutaciones inversas.
        let attended_gradient = backend.split_heads(&context_gradient, self.num_heads)?;
        let (queries_gradient, keys_gradient, values_gradient) = if self.uses_gqa {
            backend.gqa_causal_attention_backward(
                queries,
                keys,
                values,
                &attended_gradient,
                self.num_heads,
                self.num_kv_heads,
            )?
        } else {
            backend.causal_attention_backward(queries, keys, values, &attended_gradient)?
        };
        let flat_queries = backend.merge_heads(&queries_gradient)?;
        let flat_keys = backend.merge_heads(&keys_gradient)?;
        let flat_values = backend.merge_heads(&values_gradient)?;

        let (query_input_gradient, q_weights) =
            backend.linear_backward(attention_input, &self.q_weights, &flat_queries)?;
        let (key_input_gradient, k_weights) =
            backend.linear_backward(attention_input, &self.k_weights, &flat_keys)?;
        let (value_input_gradient, v_weights) =
            backend.linear_backward(attention_input, &self.v_weights, &flat_values)?;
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
            8 => if self.uses_swiglu { &self.gate_weights } else { &self.fc1_weights },
            9 => if self.uses_swiglu { &self.up_weights } else { &self.fc2_weights },
            10 if self.uses_swiglu => &self.down_weights,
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
            8 => if self.uses_swiglu { &mut self.gate_weights } else { &mut self.fc1_weights },
            9 => if self.uses_swiglu { &mut self.up_weights } else { &mut self.fc2_weights },
            10 if self.uses_swiglu => &mut self.down_weights,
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
