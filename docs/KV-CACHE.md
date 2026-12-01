# KV cache: decodificación incremental en CPU y CUDA

## Qué se ha implementado

La generación autoregresiva ya no recalcula el contexto completo en cada token.
El prompt se procesa una vez (prefill) y después cada paso evalúa **solo el token
nuevo** contra las claves/valores cacheados.

```rust
impl GPT {
    pub fn new_kv_cache(&self, batch_size: usize) -> Result<KvCache>;
    pub fn forward_cached(
        &self,
        token_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
        cache: &mut KvCache,
    ) -> Result<Tensor>;
}
```

`CudaGPT` ofrece las mismas operaciones (`CudaKvCache`).

- `GenerationConfig` no cambia: `generate` usa el cache automáticamente.
- Al activar TTC (`--ttc-cycles > 0`) se vuelve al forward completo, porque los
  ciclos reutilizan los bloques y no pueden compartir un cache incremental.
- El cache se dimensiona a `[batch, heads, max_seq_len, head_dim]` por capa y se
  reutiliza durante toda la generación.

## Detalles de implementación

- **CPU** (`src/attention.rs`): `AttentionKvCache` guarda K/V en
  `[batch, heads, capacity, head_dim]`; `append` copia los tokens nuevos y
  `forward_cached` atiende solo a las posiciones visibles (causal).
- **Embeddings**: `Embedding::forward_at` acepta una posición inicial, de modo
  que el token nuevo recibe su posición absoluta real.
- **CUDA**: kernels `append_kv_f32` y `cached_attention_f32` escriben/leen la
  cache en VRAM sin descargar activaciones. El cache de cada capa es un
  `CudaTensor` preasignado.
- **Ventana**: si el contexto supera `max_seq_len` se recorta el prefijo y se
  reconstruye el cache, igual que la semántica anterior de ventana deslizante.

## Sampling en GPU

Con KV cache en CUDA, el sampling ya no descarga los logits del vocabulario a
host. El kernel `sample_token_f32` aplica en VRAM la penalización por
repetición, la temperatura y el top-k, y devuelve únicamente el ID elegido
(4 bytes). El contexto se sube como IDs codificados en un buffer reutilizable
(`CudaSamplingWorkspace`), no se reasigna en cada token.

- `greedy` selecciona el argmax y coincide con CPU.
- `sampling` usa un RNG contador determinista por `(seed, paso)`; no replica el
  xoshiro de CPU, así que las secuencias muestreadas CPU/CUDA no son idénticas.
- `top_k > 0` recorre el vocabulario `k` veces; el máximo aceptado es 1024.

## Validación

- CPU: prefill cacheado idéntico a `forward` (< `1e-5`); decodificación token a
  token reproduce las logits del forward completo (< `1e-4`).
- CPU: `generate` cacheado coincide exactamente con una referencia greedy que
  recalcula todo el contexto, incluido el recorte de ventana.
- CUDA (RTX 4060): prefill y decodificación incremental coinciden con CPU
  (< `2e-4`).
- La generación greedy CPU/CUDA sigue produciendo la misma secuencia.

## Límites

- No hay cache para TTC ni para entrenamiento.
- El recorte de ventana reconstruye el cache; en contextos saturados cada token
  vuelve a hacer un prefill completo.
- El sampling en GPU usa un RNG distinto al de CPU; solo `greedy` es idéntico.
- `top_k` se limita a 1024 en CUDA; valores mayores devuelven error.
- El benchmark CPU/CUDA está en `docs/BENCHMARKS.md`; la medición CUDA incluida
  se tomó con la GPU compartida y no representa un entorno libre.
