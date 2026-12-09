//! Modelo GPT completo: forward, backward, generación y checkpoints.

use crate::attention::AttentionKvCache;
use crate::backprop::{
    accumulate_block, accumulate_layer_norm, embedding_backward, layer_norm_backward,
    linear_backward, transformer_block_backward, transformer_block_gqa_swiglu_backward,
    accumulate_gqa_swiglu_block, GPTGradients,
};
use crate::embedding::Embedding;
use crate::gqa::GqaKvCache;
use crate::error::{Error, Result};
use crate::layer_norm::LayerNorm;
use crate::looped::LoopedTopology;
use crate::loss::{cross_entropy, cross_entropy_backward};
use crate::ops::linear;
use crate::rng::Rng;
use crate::serialize::{read_file, write_atomic, BytesReader, BytesWriter};
use crate::tensor::Tensor;
use crate::trace::{ActivationTrace, LayerTrace};
use crate::transformer::TransformerBlock;
use std::path::Path;

const INITIALIZATION_SCALE: f32 = 0.02;
const FILE_MAGIC: &[u8; 8] = b"MINIGPTM";
const FILE_VERSION: u32 = 3;
const BLOCK_PARAMETERS: usize = 10;

/// Cómputo adicional en inferencia sin aumentar los pesos.
///
/// El bloque denso se reutiliza `extra_cycles` veces más, inyectando el
/// embedding de entrada en cada ciclo (profundidad recurrente). Si
/// `halt_tolerance > 0`, el bucle se detiene cuando el cambio relativo del
/// estado oculto cae por debajo de ese umbral (parada adaptativa).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TestTimeConfig {
    pub extra_cycles: usize,
    pub halt_tolerance: f32,
}

impl Default for TestTimeConfig {
    fn default() -> Self {
        Self {
            extra_cycles: 0,
            halt_tolerance: 0.0,
        }
    }
}

impl TestTimeConfig {
    pub const MAX_EXTRA_CYCLES: usize = 32;

    pub fn validate(&self) -> Result<()> {
        if self.extra_cycles > Self::MAX_EXTRA_CYCLES {
            return Err(Error::new(format!(
                "Los ciclos de test-time compute no pueden superar {}",
                Self::MAX_EXTRA_CYCLES
            )));
        }
        if !self.halt_tolerance.is_finite() || self.halt_tolerance < 0.0 {
            return Err(Error::new(
                "La tolerancia de parada debe ser finita y no negativa",
            ));
        }
        Ok(())
    }

    pub fn enabled(&self) -> bool {
        self.extra_cycles > 0
    }
}

/// Cambio relativo L2 entre dos estados ocultos de la misma forma.
pub(crate) fn relative_hidden_change(current: &Tensor, previous: &Tensor) -> Result<f32> {
    if current.shape() != previous.shape() {
        return Err(Error::new(
            "Los estados ocultos comparados deben tener la misma forma",
        ));
    }
    let mut difference = 0.0f64;
    let mut reference = 0.0f64;
    for (&value, &base) in current.data().iter().zip(previous.data()) {
        let delta = f64::from(value) - f64::from(base);
        difference += delta * delta;
        reference += f64::from(base) * f64::from(base);
    }
    Ok((difference.sqrt() / (reference.sqrt() + 1.0e-12)) as f32)
}

/// Resultado de best-of-N: tokens elegidos y verosimilitud media por token.
#[derive(Clone, Debug, PartialEq)]
pub struct BestOfNResult {
    pub tokens: Vec<u32>,
    pub mean_log_probability: f32,
    pub candidates: usize,
}

/// KV cache de todas las capas para decodificación incremental.
#[derive(Clone, Debug)]
enum LayerKvCache {
    Mha(AttentionKvCache),
    Gqa(GqaKvCache),
}

#[derive(Clone, Debug)]
pub struct KvCache {
    layers: Vec<LayerKvCache>,
    batch_size: usize,
}

impl KvCache {
    pub fn len(&self) -> usize {
        self.layers.first().map_or(0, |layer| match layer { LayerKvCache::Mha(cache) => cache.len(), LayerKvCache::Gqa(cache) => cache.len() })
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn clear(&mut self) {
        for layer in &mut self.layers {
            match layer { LayerKvCache::Mha(cache) => cache.clear(), LayerKvCache::Gqa(cache) => cache.clear() }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplingStrategy {
    Greedy,
    Sampling,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopCondition {
    EndOfTurn,
    EndOfConversation,
}

#[derive(Clone, Debug)]
pub struct GenerationConfig {
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub strategy: SamplingStrategy,
    pub stop_condition: StopCondition,
    pub seed: u32,
    pub top_k: usize,
    pub repetition_penalty: f32,
    pub repetition_window: usize,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 16,
            temperature: 1.0,
            strategy: SamplingStrategy::Greedy,
            stop_condition: StopCondition::EndOfConversation,
            seed: 42,
            top_k: 0,
            repetition_penalty: 1.0,
            repetition_window: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GPTParameterCount {
    pub embeddings: usize,
    pub transformer_blocks: usize,
    pub final_layer_norm: usize,
    pub output_projection: usize,
}

impl GPTParameterCount {
    pub fn total(&self) -> usize {
        self.embeddings + self.transformer_blocks + self.final_layer_norm + self.output_projection
    }
}

#[derive(Clone, Debug)]
pub struct GPT {
    embedding: Embedding,
    blocks: Vec<TransformerBlock>,
    final_norm: LayerNorm,
    output_weights: Tensor,
    gradients: GPTGradients,
    topology: LoopedTopology,
}

impl GPT {
    pub fn new(
        vocab_size: usize,
        embedding_dim: usize,
        num_heads: usize,
        num_layers: usize,
        mlp_hidden_dim: usize,
        max_seq_len: usize,
        seed: u32,
        epsilon: f32,
    ) -> Result<Self> {
        if num_layers == 0 {
            return Err(Error::new("num_layers must be greater than zero"));
        }
        let embedding = Embedding::new(vocab_size, embedding_dim, max_seq_len, seed)?;
        let final_norm = LayerNorm::new(embedding_dim, epsilon)?;
        let output_weights = Tensor::random(
            [embedding_dim, vocab_size],
            component_seed(seed, num_layers),
            -INITIALIZATION_SCALE,
            INITIALIZATION_SCALE,
        )?;
        let mut blocks = Vec::with_capacity(num_layers);
        for layer in 0..num_layers {
            blocks.push(TransformerBlock::new(
                embedding_dim,
                num_heads,
                mlp_hidden_dim,
                component_seed(seed, layer),
                epsilon,
            )?);
        }
        let gradients = GPTGradients::zeros(&embedding, &blocks, &final_norm, &output_weights);
        let topology = LoopedTopology::legacy(num_layers)?;
        let model = Self {
            embedding,
            blocks,
            final_norm,
            output_weights,
            gradients,
            topology,
        };
        model.validate_parameters()?;
        Ok(model)
    }

    /// Construye un GPT con GQA/MQA y SwiGLU en todos sus bloques.
    /// Los modelos legacy continúan creándose con `new` (MHA+GELU).
    pub fn new_gqa_swiglu(
        vocab_size: usize, embedding_dim: usize, num_query_heads: usize,
        num_kv_heads: usize, num_layers: usize, mlp_hidden_dim: usize,
        max_seq_len: usize, seed: u32, epsilon: f32,
    ) -> Result<Self> {
        if num_layers == 0 { return Err(Error::new("num_layers must be greater than zero")); }
        let embedding = Embedding::new(vocab_size, embedding_dim, max_seq_len, seed)?;
        let final_norm = LayerNorm::new(embedding_dim, epsilon)?;
        let output_weights = Tensor::random(
            [embedding_dim, vocab_size], component_seed(seed, num_layers),
            -INITIALIZATION_SCALE, INITIALIZATION_SCALE,
        )?;
        let mut blocks = Vec::with_capacity(num_layers);
        for layer in 0..num_layers {
            blocks.push(TransformerBlock::new_gqa_swiglu(
                embedding_dim, num_query_heads, num_kv_heads, mlp_hidden_dim,
                component_seed(seed, layer), epsilon,
            )?);
        }
        let gradients = GPTGradients::zeros(&embedding, &blocks, &final_norm, &output_weights);
        let topology = LoopedTopology::legacy(num_layers)?;
        let model = Self { embedding, blocks, final_norm, output_weights, gradients, topology };
        model.validate_parameters()?;
        Ok(model)
    }

    pub fn forward(&self, token_ids: &[u32], batch_size: usize, seq_len: usize) -> Result<Tensor> {
        self.validate_parameters()?;
        let features = self.forward_features(token_ids, batch_size, seq_len)?;
        linear(&features, &self.output_weights)
    }

    pub fn forward_features(
        &self,
        token_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
    ) -> Result<Tensor> {
        self.forward_features_with_test_time(
            token_ids,
            batch_size,
            seq_len,
            TestTimeConfig::default(),
        )
        .map(|(features, _)| features)
    }

    /// Forward con profundidad recurrente opcional. Devuelve las features
    /// finales y cuántos ciclos se ejecutaron (incluido el primero).
    pub fn forward_features_with_test_time(
        &self,
        token_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
        test_time: TestTimeConfig,
    ) -> Result<(Tensor, usize)> {
        test_time.validate()?;
        let injection = self.embedding.forward(token_ids, batch_size, seq_len)?;
        let mut hidden = injection.clone();
        for layer in self.topology.prelude_range() {
            hidden = self.blocks[layer].forward(&hidden)?;
        }
        let core = self.topology.core_range();
        let mut cycles = 0usize;
        for cycle in 0..=test_time.extra_cycles {
            let previous = if cycle > 0 && test_time.halt_tolerance > 0.0 {
                Some(hidden.clone())
            } else {
                None
            };
            if cycle > 0 {
                hidden.add_assign(&injection)?;
            }
            for layer in core.clone() {
                hidden = self.blocks[layer].forward(&hidden)?;
            }
            cycles += 1;
            if let Some(previous) = previous {
                let change = relative_hidden_change(&hidden, &previous)?;
                if change < test_time.halt_tolerance {
                    break;
                }
            }
        }
        for layer in self.topology.coda_range() {
            hidden = self.blocks[layer].forward(&hidden)?;
        }
        Ok((self.final_norm.forward(&hidden)?, cycles))
    }

    /// Crea una KV cache vacía dimensionada para este modelo.
    pub fn new_kv_cache(&self, batch_size: usize) -> Result<KvCache> {
        if self.blocks.is_empty() {
            return Err(Error::new("El modelo no tiene bloques Transformer"));
        }
        let embedding_dim = self.embedding_dim();
        let num_heads = self.blocks[0].num_heads();
        if embedding_dim % num_heads != 0 {
            return Err(Error::new(
                "Dimensión incompatible con el número de cabezales",
            ));
        }
        let layers = self.blocks.iter().map(|block| {
            if let Some(attention) = block.gqa_attention() {
                Ok(LayerKvCache::Gqa(attention.new_kv_cache(batch_size, self.max_seq_len())?))
            } else {
                Ok(LayerKvCache::Mha(AttentionKvCache::new(
                    batch_size, num_heads, embedding_dim / num_heads, self.max_seq_len(),
                )?))
            }
        }).collect::<Result<Vec<_>>>()?;
        Ok(KvCache { layers, batch_size })
    }

    /// Forward incremental: solo evalúa los tokens nuevos y actualiza el cache.
    ///
    /// Las posiciones absolutas continúan desde `cache.len()`, por lo que el
    /// resultado debe coincidir con el forward completo del mismo contexto.
    pub fn forward_cached(
        &self,
        token_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
        cache: &mut KvCache,
    ) -> Result<Tensor> {
        self.validate_parameters()?;
        if cache.batch_size != batch_size || cache.layers.len() != self.blocks.len() {
            return Err(Error::new(
                "La KV cache no corresponde al modelo o al batch solicitado",
            ));
        }
        let start = cache.len();
        let end = start
            .checked_add(seq_len)
            .ok_or_else(|| Error::new("La posición del cache excede usize"))?;
        if seq_len == 0 || end > self.max_seq_len() {
            return Err(Error::new(
                "La secuencia excede la capacidad de la KV cache",
            ));
        }
        let mut hidden = self
            .embedding
            .forward_at(token_ids, batch_size, seq_len, start)?;
        for (block, layer_cache) in self.blocks.iter().zip(cache.layers.iter_mut()) {
            hidden = match layer_cache {
                LayerKvCache::Mha(layer) if !block.uses_gqa() => block.forward_cached(&hidden, layer)?,
                LayerKvCache::Gqa(layer) if block.uses_gqa() => block.forward_cached_gqa(&hidden, layer)?,
                _ => return Err(Error::new("KV cache architecture does not match Transformer block")),
            };
        }
        let features = self.final_norm.forward(&hidden)?;
        linear(&features, &self.output_weights)
    }

    /// Logits con cómputo adicional en inferencia (mismos pesos).
    pub fn forward_with_test_time(
        &self,
        token_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
        test_time: TestTimeConfig,
    ) -> Result<(Tensor, usize)> {
        self.validate_parameters()?;
        let (features, cycles) =
            self.forward_features_with_test_time(token_ids, batch_size, seq_len, test_time)?;
        Ok((linear(&features, &self.output_weights)?, cycles))
    }

    /// Forward con telemetría de interpretabilidad. Solo admite lote 1.
    pub fn forward_traced(
        &self,
        token_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
        top_k: usize,
    ) -> Result<(Tensor, ActivationTrace)> {
        self.validate_parameters()?;
        if batch_size != 1 {
            return Err(Error::new(
                "La traza de activaciones requiere batch_size = 1",
            ));
        }
        if token_ids.len() != seq_len || seq_len == 0 {
            return Err(Error::new("El número de tokens debe coincidir con seq_len"));
        }
        let embedding_dim = self.embedding_dim();
        let mut hidden = self.embedding.forward(token_ids, batch_size, seq_len)?;
        let mut layers = Vec::with_capacity(self.blocks.len());
        for block in &self.blocks {
            let residual_input_norm =
                crate::trace::mean_l2(hidden.data(), batch_size * seq_len, embedding_dim);
            let (next, block_trace) = block.forward_traced(&hidden)?;
            let residual_output_norm =
                crate::trace::mean_l2(next.data(), batch_size * seq_len, embedding_dim);
            let features = self.final_norm.forward(&next)?;
            let logit_lens = crate::trace::logit_lens_top(&features, &self.output_weights, top_k)?;
            layers.push(LayerTrace {
                residual_input_norm,
                residual_output_norm,
                block: block_trace,
                logit_lens,
            });
            hidden = next;
        }
        let features = self.final_norm.forward(&hidden)?;
        let logits = linear(&features, &self.output_weights)?;
        let final_predictions = crate::trace::logits_last_top(&logits, top_k)?;
        Ok((
            logits,
            ActivationTrace {
                tokens: token_ids.to_vec(),
                layers,
                final_predictions,
                top_k,
            },
        ))
    }

    /// Calcula pérdida y acumula gradientes (no los pone a cero).
    pub fn backward(
        &mut self,
        token_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
        targets: &[u32],
        mask: &[u8],
    ) -> Result<f32> {
        self.backward_with_cycles(token_ids, batch_size, seq_len, targets, mask, 1)
    }

    /// Backward con `cycles` pasadas compartiendo pesos. El gradiente de cada
    /// bloque se acumula en todas las pasadas y la inyección residual recibe la
    /// suma de los gradientes de cada ciclo.
    pub fn backward_with_cycles(
        &mut self,
        token_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
        targets: &[u32],
        mask: &[u8],
        cycles: usize,
    ) -> Result<f32> {
        if cycles == 0 || cycles > TestTimeConfig::MAX_EXTRA_CYCLES + 1 {
            return Err(Error::new(format!(
                "Los ciclos de entrenamiento deben estar entre 1 y {}",
                TestTimeConfig::MAX_EXTRA_CYCLES + 1
            )));
        }
        self.validate_parameters()?;
        self.topology.validate(self.blocks.len())?;
        let injection = self.embedding.forward(token_ids, batch_size, seq_len)?;
        let mut prelude_inputs = Vec::with_capacity(self.topology.prelude_layers());
        let mut hidden = injection.clone();
        for layer in self.topology.prelude_range() {
            prelude_inputs.push(hidden.clone());
            hidden = self.blocks[layer].forward(&hidden)?;
        }

        let core_range = self.topology.core_range();
        let mut core_inputs: Vec<Vec<Tensor>> = Vec::with_capacity(cycles);
        for cycle in 0..cycles {
            if cycle > 0 {
                hidden.add_assign(&injection)?;
            }
            let mut inputs = Vec::with_capacity(core_range.len());
            for layer in core_range.clone() {
                inputs.push(hidden.clone());
                hidden = self.blocks[layer].forward(&hidden)?;
            }
            core_inputs.push(inputs);
        }

        let mut coda_inputs = Vec::with_capacity(self.topology.coda_layers());
        for layer in self.topology.coda_range() {
            coda_inputs.push(hidden.clone());
            hidden = self.blocks[layer].forward(&hidden)?;
        }

        let final_input = hidden;
        let features = self.final_norm.forward(&final_input)?;
        let logits = linear(&features, &self.output_weights)?;
        let loss = cross_entropy(&logits, targets, mask)?;
        let logits_gradient = cross_entropy_backward(&logits, targets, mask)?;

        let output_backward = linear_backward(&features, &self.output_weights, &logits_gradient)?;
        self.gradients
            .output_weights
            .add_assign(&output_backward.weight_gradient)?;
        let final_norm_backward = layer_norm_backward(
            &self.final_norm,
            &final_input,
            &output_backward.input_gradient,
        )?;
        accumulate_layer_norm(
            &mut self.gradients.final_norm,
            &final_norm_backward.parameters,
        )?;
        let mut hidden_gradient = final_norm_backward.input_gradient;
        let mut injection_gradient = Tensor::zeros(final_input.shape().to_vec());

        for (offset, layer) in self.topology.coda_range().enumerate().rev() {
            hidden_gradient = self.backward_block_and_accumulate(layer, &coda_inputs[offset], &hidden_gradient)?;
        }

        for (cycle, inputs) in core_inputs.iter().enumerate().rev() {
            for (offset, layer) in core_range.clone().enumerate().rev() {
                hidden_gradient = self.backward_block_and_accumulate(layer, &inputs[offset], &hidden_gradient)?;
            }
            if cycle > 0 {
                injection_gradient.add_assign(&hidden_gradient)?;
            }
        }

        for (offset, layer) in self.topology.prelude_range().enumerate().rev() {
            hidden_gradient = self.backward_block_and_accumulate(layer, &prelude_inputs[offset], &hidden_gradient)?;
        }
        hidden_gradient.add_assign(&injection_gradient)?;

        let embedding_gradients = embedding_backward(
            &self.embedding,
            token_ids,
            batch_size,
            seq_len,
            &hidden_gradient,
        )?;
        self.gradients
            .embedding
            .token_embeddings
            .add_assign(&embedding_gradients.token_embeddings)?;
        self.gradients
            .embedding
            .positional_embeddings
            .add_assign(&embedding_gradients.positional_embeddings)?;
        Ok(loss)
    }

    /// Devuelve solo los tokens nuevos, incluido el especial que detiene la generación.
    pub fn generate(&self, prompt: &[u32], config: &GenerationConfig) -> Result<Vec<u32>> {
        self.generate_with_test_time(prompt, config, TestTimeConfig::default())
    }

    /// Generación con profundidad recurrente/parada adaptativa en cada token.
    ///
    /// Sin ciclos extra usa la KV cache (solo evalúa el token nuevo). Con TTC se
    /// recalcula el contexto completo, porque cada ciclo reutiliza los bloques y
    /// no puede compartir un cache incremental.
    pub fn generate_with_test_time(
        &self,
        prompt: &[u32],
        config: &GenerationConfig,
        test_time: TestTimeConfig,
    ) -> Result<Vec<u32>> {
        test_time.validate()?;
        if prompt.is_empty() {
            return Err(Error::new("Generation requires a non-empty prompt"));
        }
        for &id in prompt {
            if id as usize >= self.vocab_size() {
                return Err(Error::new(
                    "Prompt token ID is outside the model vocabulary",
                ));
            }
        }
        if config.max_new_tokens == 0 {
            return Ok(Vec::new());
        }
        if test_time.enabled() {
            self.generate_recomputing(prompt, config, test_time)
        } else {
            self.generate_cached(prompt, config)
        }
    }

    /// Verosimilitud media (log-probabilidad por token) de `continuation`
    /// condicionada a `prompt`, con teacher forcing sobre el mismo modelo.
    ///
    /// Si la ventana supera `max_seq_len`, se descarta el prefijo más antiguo y
    /// solo se puntúan los tokens que permanecen en la ventana.
    pub fn mean_log_probability(&self, prompt: &[u32], continuation: &[u32]) -> Result<f32> {
        if prompt.is_empty() {
            return Err(Error::new("La verosimilitud requiere un prompt no vacío"));
        }
        if continuation.is_empty() {
            return Ok(0.0);
        }
        let vocabulary = self.vocab_size();
        for &id in prompt.iter().chain(continuation) {
            if id as usize >= vocabulary {
                return Err(Error::new("Token fuera del vocabulario al puntuar"));
            }
        }
        let mut tokens = prompt.to_vec();
        tokens.extend_from_slice(continuation);
        let dropped = tokens.len().saturating_sub(self.max_seq_len());
        tokens.drain(..dropped);
        let first_scored = prompt.len().saturating_sub(dropped).max(1);
        if first_scored >= tokens.len() {
            return Ok(f32::NEG_INFINITY);
        }
        let logits = self.forward(&tokens, 1, tokens.len())?;
        let mut total = 0.0f64;
        let mut count = 0usize;
        for position in first_scored..tokens.len() {
            let row = &logits.data()[(position - 1) * vocabulary..position * vocabulary];
            let maximum = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut denominator = 0.0f64;
            for &value in row {
                denominator += f64::from((value - maximum).exp());
            }
            let target = tokens[position] as usize;
            total += f64::from(row[target] - maximum) - denominator.ln();
            count += 1;
        }
        Ok((total / count as f64) as f32)
    }

    /// Genera `candidates` continuaciones y devuelve la de mayor
    /// verosimilitud media. Cada candidato usa una semilla derivada distinta.
    pub fn generate_best_of_n(
        &self,
        prompt: &[u32],
        config: &GenerationConfig,
        candidates: usize,
    ) -> Result<BestOfNResult> {
        if candidates == 0 {
            return Err(Error::new("best-of-N requiere al menos un candidato"));
        }
        let mut best_tokens: Option<Vec<u32>> = None;
        let mut best_score = f32::NEG_INFINITY;
        for index in 0..candidates {
            let mut candidate_config = config.clone();
            if index > 0 {
                candidate_config.seed = config
                    .seed
                    .wrapping_add((index as u32).wrapping_mul(0x9E37_79B9));
            }
            let tokens = self.generate(prompt, &candidate_config)?;
            let score = self.mean_log_probability(prompt, &tokens)?;
            if best_tokens.is_none() || score > best_score {
                best_tokens = Some(tokens);
                best_score = score;
            }
        }
        Ok(BestOfNResult {
            tokens: best_tokens.unwrap_or_default(),
            mean_log_probability: best_score,
            candidates,
        })
    }

    fn sample_next(
        &self,
        context: &[u32],
        last_logits: &[f32],
        config: &GenerationConfig,
        rng: &mut Rng,
    ) -> Result<u32> {
        let adjusted = if config.repetition_penalty != 1.0 {
            let mut adjusted = last_logits.to_vec();
            Self::apply_repetition_penalty(
                context,
                &mut adjusted,
                config.repetition_penalty,
                config.repetition_window,
            )?;
            adjusted
        } else {
            last_logits.to_vec()
        };
        Self::select_token(
            &adjusted,
            config.temperature,
            config.strategy,
            rng,
            config.top_k,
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
        prompt: &[u32],
        config: &GenerationConfig,
        test_time: TestTimeConfig,
    ) -> Result<Vec<u32>> {
        let mut generated = Vec::with_capacity(config.max_new_tokens);
        let mut context = prompt.to_vec();
        let mut rng = Rng::new(config.seed);
        for _ in 0..config.max_new_tokens {
            if context.len() > self.max_seq_len() {
                let excess = context.len() - self.max_seq_len();
                context.drain(..excess);
            }
            let (logits, _) = self.forward_with_test_time(&context, 1, context.len(), test_time)?;
            let vocabulary = self.vocab_size();
            let last_row = logits.shape()[1] - 1;
            let start = last_row * vocabulary;
            let next = self.sample_next(
                &context,
                &logits.data()[start..start + vocabulary],
                config,
                &mut rng,
            )?;
            context.push(next);
            generated.push(next);
            if next == self.stop_id(config) {
                break;
            }
        }
        Ok(generated)
    }

    fn generate_cached(&self, prompt: &[u32], config: &GenerationConfig) -> Result<Vec<u32>> {
        let max_seq_len = self.max_seq_len();
        let vocabulary = self.vocab_size();
        let mut context = prompt.to_vec();
        if context.len() > max_seq_len {
            let excess = context.len() - max_seq_len;
            context.drain(..excess);
        }
        let mut cache = self.new_kv_cache(1)?;
        let mut logits = self.forward_cached(&context, 1, context.len(), &mut cache)?;
        let mut generated = Vec::with_capacity(config.max_new_tokens);
        let mut rng = Rng::new(config.seed);

        for _ in 0..config.max_new_tokens {
            let last_row = logits.shape()[1] - 1;
            let start = last_row * vocabulary;
            let next = self.sample_next(
                &context,
                &logits.data()[start..start + vocabulary],
                config,
                &mut rng,
            )?;
            context.push(next);
            generated.push(next);
            if next == self.stop_id(config) {
                break;
            }
            if context.len() > max_seq_len {
                // La ventana deslizante reindexa posiciones: hay que reconstruir.
                let excess = context.len() - max_seq_len;
                context.drain(..excess);
                cache = self.new_kv_cache(1)?;
                logits = self.forward_cached(&context, 1, context.len(), &mut cache)?;
            } else {
                let token = *context.last().expect("el contexto acaba de crecer");
                logits = self.forward_cached(&[token], 1, 1, &mut cache)?;
            }
        }
        Ok(generated)
    }

    pub fn softmax(logits: &[f32], temperature: f32) -> Result<Vec<f32>> {
        if logits.is_empty() {
            return Err(Error::new("softmax requires at least one logit"));
        }
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(Error::new(
                "Temperature must be finite and greater than zero",
            ));
        }
        let mut maximum = f32::NEG_INFINITY;
        for &value in logits {
            if !value.is_finite() {
                return Err(Error::new("Logits must be finite"));
            }
            maximum = maximum.max(value);
        }
        let mut probabilities = vec![0.0f32; logits.len()];
        let mut denominator = 0.0f64;
        for (index, &value) in logits.iter().enumerate() {
            let weight = ((f64::from(value) - f64::from(maximum)) / f64::from(temperature)).exp();
            probabilities[index] = weight as f32;
            denominator += weight;
        }
        for probability in &mut probabilities {
            *probability = (f64::from(*probability) / denominator) as f32;
        }
        Ok(probabilities)
    }

    pub fn select_token(
        logits: &[f32],
        temperature: f32,
        strategy: SamplingStrategy,
        rng: &mut Rng,
        top_k: usize,
    ) -> Result<u32> {
        if logits.is_empty() {
            return Err(Error::new("Token selection requires at least one logit"));
        }
        if logits.len() > u32::MAX as usize {
            return Err(Error::new("Logit count exceeds TokenId range"));
        }
        if top_k > logits.len() {
            return Err(Error::new("top_k exceeds vocabulary size"));
        }
        if strategy == SamplingStrategy::Greedy {
            let mut best = 0usize;
            for index in 1..logits.len() {
                if logits[index] > logits[best] {
                    best = index;
                }
            }
            return Ok(best as u32);
        }

        let mut candidates: Vec<u32> = (0..logits.len() as u32).collect();
        if top_k != 0 {
            candidates.sort_by(|&lhs, &rhs| {
                let left = logits[lhs as usize];
                let right = logits[rhs as usize];
                right
                    .partial_cmp(&left)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(lhs.cmp(&rhs))
            });
            candidates.truncate(top_k);
        }

        let candidate_logits: Vec<f32> = candidates.iter().map(|&id| logits[id as usize]).collect();
        let probabilities = Self::softmax(&candidate_logits, temperature)?;
        let draw = f64::from(rng.next_f32());
        let mut cumulative = 0.0f64;
        for (index, &probability) in probabilities.iter().enumerate() {
            cumulative += f64::from(probability);
            if draw < cumulative {
                return Ok(candidates[index]);
            }
        }
        Ok(*candidates.last().unwrap())
    }

    pub fn apply_repetition_penalty(
        context: &[u32],
        logits: &mut [f32],
        penalty: f32,
        window: usize,
    ) -> Result<()> {
        if !penalty.is_finite() || penalty < 1.0 {
            return Err(Error::new(
                "Repetition penalty must be finite and at least 1.0",
            ));
        }
        if penalty == 1.0 || context.is_empty() {
            return Ok(());
        }
        let first = if window != 0 && context.len() > window {
            context.len() - window
        } else {
            0
        };
        let mut penalized = vec![false; logits.len()];
        for &id in &context[first..] {
            let id = id as usize;
            if id >= logits.len() {
                return Err(Error::new("Context token ID is outside the vocabulary"));
            }
            if penalized[id] {
                continue;
            }
            if !logits[id].is_finite() {
                return Err(Error::new("Logits must be finite"));
            }
            if logits[id] > 0.0 {
                logits[id] /= penalty;
            } else if logits[id] < 0.0 {
                logits[id] *= penalty;
            }
            penalized[id] = true;
        }
        Ok(())
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        self.validate_parameters()?;
        let mut writer = BytesWriter::new();
        writer.bytes(FILE_MAGIC);
        writer.u32(FILE_VERSION);
        writer.u64(self.vocab_size() as u64);
        writer.u64(self.embedding_dim() as u64);
        writer.u64(self.num_heads() as u64);
        writer.u64(self.num_layers() as u64);
        writer.u64(self.mlp_hidden_dim() as u64);
        writer.u64(self.max_seq_len() as u64);
        writer.f32(self.epsilon());
        writer.u64(self.topology.prelude_layers() as u64);
        writer.u64(self.topology.core_layers() as u64);
        writer.u64(self.topology.coda_layers() as u64);
        let advanced = self.blocks.iter().all(|block| block.uses_gqa() && block.uses_swiglu());
        let legacy = self.blocks.iter().all(|block| !block.uses_gqa() && !block.uses_swiglu());
        if !advanced && !legacy {
            return Err(Error::new("Mixed Transformer block architectures cannot be serialized"));
        }
        writer.u32(if advanced { 1 } else { 0 });
        let num_kv_heads = if advanced {
            self.blocks[0].gqa_attention().ok_or_else(|| Error::new("Missing GQA attention"))?.num_kv_heads()
        } else { self.num_heads() };
        writer.u64(num_kv_heads as u64);
        writer.tensor(self.embedding.token_embeddings());
        writer.tensor(self.embedding.positional_embeddings());
        for block in &self.blocks {
            writer.tensor(block.norm1().gamma());
            writer.tensor(block.norm1().beta());
            writer.tensor(block.norm2().gamma());
            writer.tensor(block.norm2().beta());
            if let Some(attention) = block.gqa_attention() {
                writer.tensor(attention.q_weights());
                writer.tensor(attention.k_weights());
                writer.tensor(attention.v_weights());
                writer.tensor(attention.output_weights());
                let mlp = block.swiglu().ok_or_else(|| Error::new("Missing SwiGLU MLP"))?;
                writer.tensor(mlp.gate_weights());
                writer.tensor(mlp.up_weights());
                writer.tensor(mlp.down_weights());
            } else {
                writer.tensor(block.attention().q_weights());
                writer.tensor(block.attention().k_weights());
                writer.tensor(block.attention().v_weights());
                writer.tensor(block.attention().output_weights());
                writer.tensor(block.fc1_weights());
                writer.tensor(block.fc2_weights());
            }
        }
        writer.tensor(self.final_norm.gamma());
        writer.tensor(self.final_norm.beta());
        writer.tensor(&self.output_weights);
        Ok(writer.into_bytes())
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        write_atomic(path, &self.to_bytes()?)
    }

    pub fn load(path: &Path) -> Result<Self> {
        Self::from_reader(read_file(path)?)
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        Self::from_reader(BytesReader::from_bytes(data.to_vec()))
    }

    fn from_reader(mut reader: BytesReader) -> Result<Self> {
        reader.magic(FILE_MAGIC)?;
        let file_version = reader.u32()?;
        if file_version != 1 && file_version != 2 && file_version != FILE_VERSION {
            return Err(Error::new("Unsupported GPT file version"));
        }
        let vocab_size = reader.dimension()?;
        let embedding_dim = reader.dimension()?;
        let num_heads = reader.dimension()?;
        let num_layers = reader.dimension()?;
        let mlp_hidden_dim = reader.dimension()?;
        let max_seq_len = reader.dimension()?;
        if num_heads == 0 || embedding_dim % num_heads != 0 {
            return Err(Error::new("Invalid GPT head configuration"));
        }
        let epsilon = reader.f32()?;
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(Error::new("Invalid epsilon in GPT file"));
        }
        let topology = if file_version == 1 {
            LoopedTopology::legacy(num_layers)?
        } else {
            LoopedTopology::new(
                usize::try_from(reader.u64()?)
                    .map_err(|_| Error::new("Prelude layer count exceeds usize"))?,
                usize::try_from(reader.u64()?)
                    .map_err(|_| Error::new("Core layer count exceeds usize"))?,
                usize::try_from(reader.u64()?)
                    .map_err(|_| Error::new("Coda layer count exceeds usize"))?,
                num_layers,
            )?
        };
        let (architecture, num_kv_heads) = if file_version >= 3 {
            let architecture = reader.u32()?;
            if architecture > 1 {
                return Err(Error::new("Unsupported GPT Transformer architecture"));
            }
            let kv_heads = reader.dimension()?;
            if architecture == 0 && kv_heads != num_heads {
                return Err(Error::new("Legacy MHA checkpoint has inconsistent KV head count"));
            }
            if architecture == 1 && (kv_heads == 0 || num_heads % kv_heads != 0) {
                return Err(Error::new("Invalid GQA checkpoint head configuration"));
            }
            (architecture, kv_heads)
        } else { (0, num_heads) };

        let token_values = vocab_size
            .checked_mul(embedding_dim)
            .ok_or_else(|| Error::new("GPT dimensions exceed usize range"))?;
        let position_values = max_seq_len
            .checked_mul(embedding_dim)
            .ok_or_else(|| Error::new("GPT dimensions exceed usize range"))?;
        let matrix_values = embedding_dim
            .checked_mul(embedding_dim)
            .ok_or_else(|| Error::new("GPT dimensions exceed usize range"))?;
        let mlp_values = embedding_dim
            .checked_mul(mlp_hidden_dim)
            .ok_or_else(|| Error::new("GPT dimensions exceed usize range"))?;
        let kv_head_dim = embedding_dim / num_heads;
        let kv_width = num_kv_heads.checked_mul(kv_head_dim)
            .ok_or_else(|| Error::new("GPT KV dimensions exceed usize range"))?;
        let kv_values = embedding_dim.checked_mul(kv_width)
            .ok_or_else(|| Error::new("GPT KV matrix dimensions exceed usize range"))?;
        let output_values = embedding_dim
            .checked_mul(vocab_size)
            .ok_or_else(|| Error::new("GPT dimensions exceed usize range"))?;
        let block_values = (|| -> Option<usize> {
            let mut value = 4usize.checked_mul(embedding_dim)?;
            if architecture == 1 {
                value = value.checked_add(matrix_values.checked_mul(2)?)?;
                value = value.checked_add(kv_values.checked_mul(2)?)?;
                value = value.checked_add(mlp_values.checked_mul(3)?)?;
            } else {
                value = value.checked_add(matrix_values.checked_mul(4)?)?;
                value = value.checked_add(mlp_values.checked_mul(2)?)?;
            }
            Some(value)
        })()
        .ok_or_else(|| Error::new("GPT parameter count exceeds usize range"))?;
        let total_values = (|| -> Option<usize> {
            let mut value = token_values.checked_add(position_values)?;
            value = value.checked_add(num_layers.checked_mul(block_values)?)?;
            value = value.checked_add(embedding_dim.checked_mul(2)?)?;
            value = value.checked_add(output_values)?;
            Some(value)
        })()
        .ok_or_else(|| Error::new("GPT parameter count exceeds usize range"))?;
        if reader.remaining() != total_values.saturating_mul(4) {
            return Err(Error::new("GPT dimensions do not match file size"));
        }

        let mut model = if architecture == 1 {
            Self::new_gqa_swiglu(
                vocab_size, embedding_dim, num_heads, num_kv_heads,
                num_layers, mlp_hidden_dim, max_seq_len, 0, epsilon,
            )?
        } else {
            Self::new(
                vocab_size, embedding_dim, num_heads, num_layers,
                mlp_hidden_dim, max_seq_len, 0, epsilon,
            )?
        };
        model.topology = topology;
        model
            .embedding
            .token_embeddings_mut()
            .clone_from(&Tensor::new(
                [vocab_size, embedding_dim],
                reader.values(token_values)?,
            )?);
        model
            .embedding
            .positional_embeddings_mut()
            .clone_from(&Tensor::new(
                [max_seq_len, embedding_dim],
                reader.values(position_values)?,
            )?);
        for block in &mut model.blocks {
            let gamma1 = Tensor::new([embedding_dim], reader.values(embedding_dim)?)?;
            let beta1 = Tensor::new([embedding_dim], reader.values(embedding_dim)?)?;
            let gamma2 = Tensor::new([embedding_dim], reader.values(embedding_dim)?)?;
            let beta2 = Tensor::new([embedding_dim], reader.values(embedding_dim)?)?;
            block.norm1_mut().set_parameters(gamma1, beta1)?;
            block.norm2_mut().set_parameters(gamma2, beta2)?;
            if architecture == 1 {
                let attention = block.gqa_attention_mut()
                    .ok_or_else(|| Error::new("Missing GQA attention in restored model"))?;
                attention.q_weights_mut().clone_from(&Tensor::new(
                    [embedding_dim, embedding_dim], reader.values(matrix_values)?,
                )?);
                attention.k_weights_mut().clone_from(&Tensor::new(
                    [embedding_dim, kv_width], reader.values(kv_values)?,
                )?);
                attention.v_weights_mut().clone_from(&Tensor::new(
                    [embedding_dim, kv_width], reader.values(kv_values)?,
                )?);
                attention.output_weights_mut().clone_from(&Tensor::new(
                    [embedding_dim, embedding_dim], reader.values(matrix_values)?,
                )?);
                let mlp = block.swiglu_mut()
                    .ok_or_else(|| Error::new("Missing SwiGLU MLP in restored model"))?;
                mlp.gate_weights_mut().clone_from(&Tensor::new(
                    [embedding_dim, mlp_hidden_dim], reader.values(mlp_values)?,
                )?);
                mlp.up_weights_mut().clone_from(&Tensor::new(
                    [embedding_dim, mlp_hidden_dim], reader.values(mlp_values)?,
                )?);
                mlp.down_weights_mut().clone_from(&Tensor::new(
                    [mlp_hidden_dim, embedding_dim], reader.values(mlp_values)?,
                )?);
            } else {
                let attention = crate::attention::CausalSelfAttention::from_tensors(
                    num_heads,
                    Tensor::new([embedding_dim, embedding_dim], reader.values(matrix_values)?)?,
                    Tensor::new([embedding_dim, embedding_dim], reader.values(matrix_values)?)?,
                    Tensor::new([embedding_dim, embedding_dim], reader.values(matrix_values)?)?,
                    Tensor::new([embedding_dim, embedding_dim], reader.values(matrix_values)?)?,
                )?;
                block.set_attention(attention);
                block.fc1_weights_mut().clone_from(&Tensor::new(
                    [embedding_dim, mlp_hidden_dim], reader.values(mlp_values)?,
                )?);
                block.fc2_weights_mut().clone_from(&Tensor::new(
                    [mlp_hidden_dim, embedding_dim], reader.values(mlp_values)?,
                )?);
            }
        }
        let final_gamma = Tensor::new([embedding_dim], reader.values(embedding_dim)?)?;
        let final_beta = Tensor::new([embedding_dim], reader.values(embedding_dim)?)?;
        model.final_norm.set_parameters(final_gamma, final_beta)?;
        model.output_weights =
            Tensor::new([embedding_dim, vocab_size], reader.values(output_values)?)?;
        model.zero_grad();
        model.validate_parameters()?;
        Ok(model)
    }

    pub fn vocab_size(&self) -> usize {
        self.embedding.vocab_size()
    }

    pub fn embedding_dim(&self) -> usize {
        self.embedding.embedding_dim()
    }

    pub fn num_heads(&self) -> usize {
        self.blocks
            .first()
            .map(|block| block.num_heads())
            .unwrap_or(0)
    }

    pub fn num_layers(&self) -> usize {
        self.blocks.len()
    }

    pub fn mlp_hidden_dim(&self) -> usize {
        self.blocks
            .first()
            .map(|block| block.mlp_hidden_dim())
            .unwrap_or(0)
    }

    pub fn max_seq_len(&self) -> usize {
        self.embedding.max_seq_len()
    }

    pub fn epsilon(&self) -> f32 {
        self.final_norm.epsilon()
    }

    /// Topología Prelude/Core/Coda activa.
    pub fn looped_topology(&self) -> LoopedTopology {
        self.topology
    }

    /// Cambia la partición de bloques físicos sin crear ni copiar parámetros.
    pub fn set_looped_topology(&mut self, topology: LoopedTopology) -> Result<()> {
        topology.validate(self.blocks.len())?;
        self.topology = topology;
        Ok(())
    }

    pub fn parameter_count(&self) -> GPTParameterCount {
        let total = self.parameter_count_refs();
        let embeddings = self.embedding.token_embeddings().size()
            + self.embedding.positional_embeddings().size();
        // Count the canonical trainable inventory rather than the backing
        // legacy fields. GQA/SwiGLU blocks retain compatibility storage for
        // legacy accessors, but those unused tensors are not trainable params.
        let mut transformer_blocks = 0usize;
        for index in 2..total.saturating_sub(3) {
            if let Some((parameter, _)) = self.parameter(index) {
                transformer_blocks += parameter.size();
            }
        }
        let final_layer_norm = self.final_norm.gamma().size()
            + self.final_norm.beta().size();
        let output_projection = self.output_weights.size();
        GPTParameterCount {
            embeddings,
            transformer_blocks,
            final_layer_norm,
            output_projection,
        }
    }

    pub fn zero_grad(&mut self) {
        let gradients = GPTGradients::zeros(
            &self.embedding,
            &self.blocks,
            &self.final_norm,
            &self.output_weights,
        );
        self.gradients = gradients;
    }

    pub fn gradients(&self) -> &GPTGradients {
        &self.gradients
    }

    pub fn gradients_mut(&mut self) -> &mut GPTGradients {
        &mut self.gradients
    }

    pub fn embedding(&self) -> &Embedding {
        &self.embedding
    }

    pub fn embedding_mut(&mut self) -> &mut Embedding {
        &mut self.embedding
    }

    pub fn blocks(&self) -> &[TransformerBlock] {
        &self.blocks
    }

    pub fn blocks_mut(&mut self) -> &mut [TransformerBlock] {
        &mut self.blocks
    }

    pub fn final_norm(&self) -> &LayerNorm {
        &self.final_norm
    }

    pub fn final_norm_mut(&mut self) -> &mut LayerNorm {
        &mut self.final_norm
    }

    pub fn output_weights(&self) -> &Tensor {
        &self.output_weights
    }

    pub fn output_weights_mut(&mut self) -> &mut Tensor {
        &mut self.output_weights
    }

    /// Número total de tensores de parámetros (y de gradientes).
    fn backward_block_and_accumulate(
        &mut self, layer: usize, input: &Tensor, output_gradient: &Tensor,
    ) -> Result<Tensor> {
        if self.blocks[layer].uses_gqa() && self.blocks[layer].uses_swiglu() {
            let result = transformer_block_gqa_swiglu_backward(&self.blocks[layer], input, output_gradient)?;
            let target = self.gradients.gqa_swiglu_blocks[layer].as_mut()
                .ok_or_else(|| Error::new("Missing GQA/SwiGLU gradient storage"))?;
            accumulate_gqa_swiglu_block(target, &result.parameters)?;
            Ok(result.input_gradient)
        } else {
            let result = transformer_block_backward(&self.blocks[layer], input, output_gradient)?;
            accumulate_block(&mut self.gradients.blocks[layer], &result.parameters)?;
            Ok(result.input_gradient)
        }
    }

    /// Número de tensores entrenables según la arquitectura de cada bloque.
    pub fn parameter_count_refs(&self) -> usize {
        5 + self.blocks.iter().map(|block| if block.uses_gqa() && block.uses_swiglu() { 11 } else { BLOCK_PARAMETERS }).sum::<usize>()
    }

    /// Inventario canónico: embeddings, tensores por bloque y cabeza final.
    pub fn parameter(&self, mut index: usize) -> Option<(&Tensor, &Tensor)> {
        if index == 0 { return Some((self.embedding.token_embeddings(), &self.gradients.embedding.token_embeddings)); }
        if index == 1 { return Some((self.embedding.positional_embeddings(), &self.gradients.embedding.positional_embeddings)); }
        index -= 2;
        for (block, legacy, advanced) in self.blocks.iter().zip(&self.gradients.blocks).zip(&self.gradients.gqa_swiglu_blocks).map(|((b,l),a)|(b,l,a)) {
            let count = if block.uses_gqa() && block.uses_swiglu() { 11 } else { BLOCK_PARAMETERS };
            if index >= count { index -= count; continue; }
            if count == 11 {
                let g = advanced.as_ref()?;
                let a = block.gqa_attention()?;
                let m = block.swiglu()?;
                return Some(match index {
                    0 => (block.norm1().gamma(), &g.norm1.gamma),
                    1 => (block.norm1().beta(), &g.norm1.beta),
                    2 => (block.norm2().gamma(), &g.norm2.gamma),
                    3 => (block.norm2().beta(), &g.norm2.beta),
                    4 => (a.q_weights(), &g.attention.q_weights),
                    5 => (a.k_weights(), &g.attention.k_weights),
                    6 => (a.v_weights(), &g.attention.v_weights),
                    7 => (a.output_weights(), &g.attention.output_weights),
                    8 => (m.gate_weights(), &g.mlp.gate_weights),
                    9 => (m.up_weights(), &g.mlp.up_weights),
                    _ => (m.down_weights(), &g.mlp.down_weights),
                });
            }
            return Some(match index {
                0 => (block.norm1().gamma(), &legacy.norm1.gamma),
                1 => (block.norm1().beta(), &legacy.norm1.beta),
                2 => (block.norm2().gamma(), &legacy.norm2.gamma),
                3 => (block.norm2().beta(), &legacy.norm2.beta),
                4 => (block.attention().q_weights(), &legacy.attention.q_weights),
                5 => (block.attention().k_weights(), &legacy.attention.k_weights),
                6 => (block.attention().v_weights(), &legacy.attention.v_weights),
                7 => (block.attention().output_weights(), &legacy.attention.output_weights),
                8 => (block.fc1_weights(), &legacy.fc1_weights),
                _ => (block.fc2_weights(), &legacy.fc2_weights),
            });
        }
        index -= 0;
        match index {
            0 => Some((self.final_norm.gamma(), &self.gradients.final_norm.gamma)),
            1 => Some((self.final_norm.beta(), &self.gradients.final_norm.beta)),
            2 => Some((&self.output_weights, &self.gradients.output_weights)),
            _ => None,
        }
    }

    pub fn parameter_mut(&mut self, mut index: usize) -> Option<(&mut Tensor, &Tensor)> {
        let Self { embedding, blocks, final_norm, output_weights, gradients, .. } = self;
        if index == 0 { return Some((embedding.token_embeddings_mut(), &gradients.embedding.token_embeddings)); }
        if index == 1 { return Some((embedding.positional_embeddings_mut(), &gradients.embedding.positional_embeddings)); }
        index -= 2;
        for i in 0..blocks.len() {
            let count = if blocks[i].uses_gqa() && blocks[i].uses_swiglu() { 11 } else { BLOCK_PARAMETERS };
            if index >= count { index -= count; continue; }
            let block = &mut blocks[i];
            if count == 11 {
                let g = gradients.gqa_swiglu_blocks[i].as_ref()?;
                return Some(match index {
                    0 => (block.norm1_mut().gamma_mut(), &g.norm1.gamma),
                    1 => (block.norm1_mut().beta_mut(), &g.norm1.beta),
                    2 => (block.norm2_mut().gamma_mut(), &g.norm2.gamma),
                    3 => (block.norm2_mut().beta_mut(), &g.norm2.beta),
                    4 => (block.gqa_attention_mut()?.q_weights_mut(), &g.attention.q_weights),
                    5 => (block.gqa_attention_mut()?.k_weights_mut(), &g.attention.k_weights),
                    6 => (block.gqa_attention_mut()?.v_weights_mut(), &g.attention.v_weights),
                    7 => (block.gqa_attention_mut()?.output_weights_mut(), &g.attention.output_weights),
                    8 => (block.swiglu_mut()?.gate_weights_mut(), &g.mlp.gate_weights),
                    9 => (block.swiglu_mut()?.up_weights_mut(), &g.mlp.up_weights),
                    _ => (block.swiglu_mut()?.down_weights_mut(), &g.mlp.down_weights),
                });
            }
            let g = &gradients.blocks[i];
            return Some(match index {
                0 => (block.norm1_mut().gamma_mut(), &g.norm1.gamma),
                1 => (block.norm1_mut().beta_mut(), &g.norm1.beta),
                2 => (block.norm2_mut().gamma_mut(), &g.norm2.gamma),
                3 => (block.norm2_mut().beta_mut(), &g.norm2.beta),
                4 => (block.attention_mut().q_weights_mut(), &g.attention.q_weights),
                5 => (block.attention_mut().k_weights_mut(), &g.attention.k_weights),
                6 => (block.attention_mut().v_weights_mut(), &g.attention.v_weights),
                7 => (block.attention_mut().output_weights_mut(), &g.attention.output_weights),
                8 => (block.fc1_weights_mut(), &g.fc1_weights),
                _ => (block.fc2_weights_mut(), &g.fc2_weights),
            });
        }
        match index {
            0 => Some((final_norm.gamma_mut(), &gradients.final_norm.gamma)),
            1 => Some((final_norm.beta_mut(), &gradients.final_norm.beta)),
            2 => Some((output_weights, &gradients.output_weights)),
            _ => None,
        }
    }

    pub fn parameter_spec(&self, mut index: usize) -> Option<(String, bool)> {
        if index == 0 { return Some(("embedding.token".into(), true)); }
        if index == 1 { return Some(("embedding.position".into(), true)); }
        index -= 2;
        for (block_index, block) in self.blocks.iter().enumerate() {
            let names: &[(&str, bool)] = if block.uses_gqa() && block.uses_swiglu() {
                &[("norm1.gamma",false),("norm1.beta",false),("norm2.gamma",false),("norm2.beta",false),
                  ("attention.q",true),("attention.k",true),("attention.v",true),("attention.output",true),
                  ("mlp.gate",true),("mlp.up",true),("mlp.down",true)]
            } else {
                &[("norm1.gamma",false),("norm1.beta",false),("norm2.gamma",false),("norm2.beta",false),
                  ("attention.q",true),("attention.k",true),("attention.v",true),("attention.output",true),
                  ("mlp.fc1",true),("mlp.fc2",true)]
            };
            if index < names.len() { return Some((format!("block{block_index}.{}", names[index].0), names[index].1)); }
            index -= names.len();
        }
        Some(match index {
            0 => ("final_norm.gamma".into(),false),
            1 => ("final_norm.beta".into(),false),
            2 => ("output_weights".into(),true),
            _ => return None,
        })
    }

    fn validate_parameters(&self) -> Result<()> {
        let vocab_size = self.embedding.vocab_size();
        let embedding_dim = self.embedding.embedding_dim();
        if self.blocks.is_empty()
            || self.topology.validate(self.blocks.len()).is_err()
            || self.embedding.token_embeddings().shape() != [vocab_size, embedding_dim]
            || self.embedding.positional_embeddings().shape()
                != [self.embedding.max_seq_len(), embedding_dim]
            || self.final_norm.gamma().shape() != [embedding_dim]
            || self.final_norm.beta().shape() != [embedding_dim]
            || self.output_weights.shape() != [embedding_dim, vocab_size]
        {
            return Err(Error::new("GPT parameters have incompatible shapes"));
        }
        let hidden_dim = self.blocks[0].mlp_hidden_dim();
        let num_heads = self.blocks[0].num_heads();
        for block in &self.blocks {
            if block.embedding_dim() != embedding_dim
                || block.num_heads() != num_heads
                || block.mlp_hidden_dim() != hidden_dim
                || block.uses_gqa() != block.uses_swiglu()
                || (!block.uses_swiglu()
                    && (block.fc1_weights().shape() != [embedding_dim, hidden_dim]
                        || block.fc2_weights().shape() != [hidden_dim, embedding_dim]))
                || (block.uses_swiglu()
                    && (block.fc1_weights().size() != 0 || block.fc2_weights().size() != 0))
            {
                return Err(Error::new(
                    "GPT Transformer Block parameters are incompatible",
                ));
            }
        }
        if self.gradients.blocks.len() != self.blocks.len() {
            return Err(Error::new("GPT gradients are not initialized"));
        }
        Ok(())
    }
}

fn component_seed(seed: u32, component: usize) -> u32 {
    seed.wrapping_add(6u32.wrapping_mul(component as u32 + 1))
}


#[cfg(test)]
mod gqa_swiglu_gpt_tests {
    use super::*;
    use crate::adamw::{gradient_global_norm, AdamW, AdamWConfig};

    #[test]
    fn gqa_swiglu_gpt_runs_forward_backward_and_adamw_step() {
        let mut model = GPT::new_gqa_swiglu(16, 8, 4, 2, 1, 12, 8, 101, 1.0e-5).unwrap();
        let logits = model.forward(&[1, 2, 3], 1, 3).unwrap();
        assert_eq!(logits.shape(), [1, 3, 16]);
        let counted = model.parameter_count();
        let inventory_total: usize = (0..model.parameter_count_refs())
            .map(|index| model.parameter(index).unwrap().0.size())
            .sum();
        assert_eq!(counted.total(), inventory_total);
        assert_eq!(counted.transformer_blocks,
            (2..model.parameter_count_refs() - 3)
                .map(|index| model.parameter(index).unwrap().0.size())
                .sum::<usize>());
        let mut cache = model.new_kv_cache(1).unwrap();
        let mut incremental = Vec::new();
        for token in [1u32, 2, 3] {
            let step = model.forward_cached(&[token], 1, 1, &mut cache).unwrap();
            incremental.extend_from_slice(step.data());
        }
        let incremental = Tensor::new([1, 3, 16], incremental).unwrap();
        for (full, cached) in logits.data().iter().zip(incremental.data()) {
            assert!((full - cached).abs() < 1.0e-5, "GQA GPT cached/full mismatch: {full} != {cached}");
        }
        assert_eq!(model.parameter_count_refs(), 16);
        for index in 0..model.parameter_count_refs() {
            let (parameter, gradient) = model.parameter(index).expect("canonical parameter");
            assert_eq!(parameter.shape(), gradient.shape());
            assert!(model.parameter_spec(index).is_some());
        }

        let loss = model.backward(&[1, 2, 3], 1, 3, &[2, 3, 4], &[1, 1, 1]).unwrap();
        assert!(loss.is_finite());
        assert!(gradient_global_norm(&model).unwrap() > 0.0);

        let before: Vec<Vec<f32>> = (0..model.parameter_count_refs())
            .map(|index| model.parameter(index).unwrap().0.data().to_vec())
            .collect();
        let mut optimizer = AdamW::new(&model, AdamWConfig::default()).unwrap();
        optimizer.step(&mut model).unwrap();
        assert_eq!(optimizer.parameter_count(), model.parameter_count_refs());
        for (index, previous) in before.iter().enumerate() {
            let current = model.parameter(index).unwrap().0.data();
            assert!(current.iter().zip(previous).any(|(a, b)| a != b),
                "AdamW did not update parameter {index}");
        }
    }

    #[test]
    fn gqa_swiglu_gpt_checkpoint_round_trip_preserves_architecture_and_weights() {
        let model = GPT::new_gqa_swiglu(16, 8, 4, 2, 1, 12, 8, 103, 1.0e-5).unwrap();
        let expected = model.forward(&[1, 2, 3], 1, 3).unwrap();
        let bytes = model.to_bytes().unwrap();
        let restored = GPT::from_bytes(&bytes).unwrap();
        assert!(restored.blocks()[0].uses_gqa());
        assert!(restored.blocks()[0].uses_swiglu());
        assert_eq!(restored.blocks()[0].gqa_attention().unwrap().num_kv_heads(), 2);
        assert_eq!(restored.parameter_count_refs(), model.parameter_count_refs());
        for index in 0..model.parameter_count_refs() {
            let (left, _) = model.parameter(index).unwrap();
            let (right, _) = restored.parameter(index).unwrap();
            assert_eq!(left.shape(), right.shape());
            assert_eq!(left.data(), right.data());
        }
        let actual = restored.forward(&[1, 2, 3], 1, 3).unwrap();
        for (left, right) in expected.data().iter().zip(actual.data()) {
            assert!((left - right).abs() < 1.0e-6);
        }
        assert_eq!(restored.to_bytes().unwrap(), bytes);
    }

    #[test]
    fn legacy_gpt_checkpoint_v3_round_trip_remains_mha_gelu() {
        let model = GPT::new(16, 8, 2, 1, 12, 8, 107, 1.0e-5).unwrap();
        let bytes = model.to_bytes().unwrap();
        let restored = GPT::from_bytes(&bytes).unwrap();
        assert!(!restored.blocks()[0].uses_gqa());
        assert!(!restored.blocks()[0].uses_swiglu());
        assert_eq!(restored.to_bytes().unwrap(), bytes);
    }

    #[test]
    fn legacy_gpt_v1_and_v2_checkpoint_layouts_remain_readable() {
        let model = GPT::new(16, 8, 2, 1, 12, 8, 109, 1.0e-5).unwrap();
        let current = model.to_bytes().unwrap();

        // v2 contains Prelude/Core/Coda metadata but predates the v3
        // architecture marker and KV-head count.
        let mut v2 = current.clone();
        v2.drain(88..100);
        v2[8..12].copy_from_slice(&2u32.to_le_bytes());
        let restored_v2 = GPT::from_bytes(&v2).unwrap();
        assert!(!restored_v2.blocks()[0].uses_gqa());
        assert!(!restored_v2.blocks()[0].uses_swiglu());

        // v1 predates the loop-topology metadata as well.
        let mut v1 = v2;
        v1.drain(64..88);
        v1[8..12].copy_from_slice(&1u32.to_le_bytes());
        let restored_v1 = GPT::from_bytes(&v1).unwrap();
        assert!(!restored_v1.blocks()[0].uses_gqa());
        assert!(!restored_v1.blocks()[0].uses_swiglu());
    }
}
