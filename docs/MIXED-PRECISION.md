# BF16 en inferencia con pesos maestros FP32

## Qué se ha implementado

La inferencia CUDA puede ejecutar las proyecciones lineales del Transformer en
BF16 usando `cublasGemmEx` con acumulación FP32:

```bash
./target/release/gpt_chat --model ... --tokenizer ... --device cuda --dtype bf16
```

- Los **pesos maestros siguen en FP32** en VRAM; se crean copias BF16 solo para
  las matrices de `q`, `k`, `v`, salida de atención, `fc1`, `fc2` y la proyección
  final de vocabulario.
- Las activaciones se convierten a BF16 justo antes de cada GEMM; la salida de
  `cublasGemmEx` es FP32 (`CUDA_R_32F`) con `CUBLAS_COMPUTE_32F`.
- LayerNorm, GELU, softmax, atención cacheada, residuales, KV cache y sampling
  permanecen en FP32.
- La conversión FP32→BF16 usa redondeo al par más cercano.
- `--dtype fp32` sigue siendo el valor por defecto.

## Validación

Tests en GPU real (`#[cfg(feature = "cuda")]`, se omiten sin dispositivo):

- `bf16_linear_accumulates_in_fp32_and_matches_fp32_within_tolerance`: una
  proyección BF16 se compara con la misma proyección FP32; error absoluto máximo
  < `0.02` en la configuración del test.
- `cuda_bf16_inference_matches_fp32_logits_within_tolerance_when_cuda_is_available`:
  un GPT pequeño completo (prefill cacheado) se ejecuta en FP32 y BF16; la
  diferencia máxima de logits es < `0.1`.

La tolerancia es mayor que la paridad FP32 porque BF16 tiene 8 bits de
mantisa. No se afirma igualdad bit a bit ni que la secuencia greedy sea siempre
idéntica; en la prueba de humo coincide, pero no es una garantía.

## Límites

- **Entrenamiento sigue en FP32.** `CudaGPT::backward*` rechaza un modelo
  construido en BF16: no hay backward BF16 ni actualización de maestros con
  gradientes de baja precisión.
- TTC (`--ttc-cycles`) usa la ruta `forward` del bloque, que permanece FP32; el
  modo BF16 acelera el decode cacheado, no los ciclos recurrentes.
- Las copias BF16 **añaden** memoria (1.5× el tamaño de los pesos con maestros
  FP32), no la reducen. El ahorro sería para un modo de almacenamiento sin
  maestros, que no es lo que se implementa aquí.
- No se ha implementado FP16 (`half`); solo BF16.
- La caché de buffers del contexto retiene hasta 256 MiB de bloques libres por
  tamaño exacto para evitar `cuMemAlloc/cuMemFree` repetidos. Se libera al
  destruir el contexto.
