# Arquitectura CUDA

## Estado actual

La integración CUDA es opcional mediante `--features cuda` y está habilitada
en Linux. El build por defecto continúa siendo CPU-only y no requiere CUDA
Toolkit para compilar.

| Capa | Estado |
|---|---|
| CUDA Driver API dinámica, contexto RAII y streams | Implementada |
| Buffers FP32/BF16 y pool de asignaciones por tamaño exacto | Implementados |
| cuBLAS SGEMM FP32 y GEMM BF16 con acumulación FP32 | Implementados |
| NVRTC, carga de módulos y lanzamiento de kernels | Implementados |
| Operaciones tensoriales, softmax y LayerNorm | Implementadas |
| Atención causal multi-cabeza y TransformerBlock | Implementados |
| Forward GPT y backward completo | Implementados |
| ActivationTape y gradient checkpointing recurrente CUDA | Implementados |
| AdamW residente, clipping y entrenamiento CUDA | Implementados |
| KV cache CPU/CUDA para inferencia incremental | Implementada |
| Sampling residente en GPU | Implementado |
| BF16 de inferencia | Implementado; entrenamiento FP32 |
| Selección `--device auto|cpu|cuda` en CLI | Implementada |
| Monitor de entrenamiento | Implementado |
| AdamW 8-bit y offload del optimizador | No implementados |
| BF16 en entrenamiento | No implementado |
| Checkpoint transaccional de varios artefactos | Implementado (`<modelo>.ckpt`) |

## Diseño y memoria

- `CudaRuntime` carga dinámicamente el driver NVIDIA y enumera dispositivos.
- `CudaContext` posee un contexto RAII y buffers explícitos.
- El pool reutiliza asignaciones de tamaño exacto y retiene como máximo 256 MiB
  de bloques libres por contexto. No es memoria libre para el modelo: es VRAM
  reservada por el allocator para evitar llamadas repetidas a `cuMemAlloc`.
- `CudaTensor` envuelve un buffer y su forma; las operaciones encadenan
  kernels/cuBLAS sobre el dispositivo.
- `CudaBf16Tensor` contiene copias BF16 para GEMM de inferencia; los pesos
  maestros FP32 permanecen residentes. Por tanto, este modo añade memoria de
  pesos en lugar de reducirla.
- `ActivationTape` contabiliza bytes vivos, pico y liberados para activaciones
  retenidas explícitamente. Ese contador no incluye pesos, gradientes, estados
  AdamW, KV cache, workspaces, pool allocator ni memoria externa del driver;
  no equivale al pico total de VRAM de `nvidia-smi`.
- Para backward recurrente con más de un ciclo, CUDA guarda entradas de
  bloque/ciclo y recomputa una cinta temporal por bloque, reduciendo el pico de
  activaciones a cambio de trabajo adicional.

## Backward y optimizador

`CudaGPT::backward` retrocede desde la cross-entropy hasta embeddings y acumula
un gradiente por parámetro en el orden canónico de `GPT::parameter(index)`.
Las matrices usan cuBLAS con transposición para calcular gradientes de entrada
y pesos. `CudaOptimizerState` mantiene momentos AdamW en VRAM, actualiza los
pesos y aplica clipping global. El export de checkpoints a CPU es explícito.

## Inferencia y precisión

- KV cache por capa almacena K/V con forma `[batch, heads, capacity, head_dim]`.
- Prefill procesa el prompt y decode añade un token por paso.
- El sampling CUDA reutiliza un workspace y devuelve solo el token elegido.
- BF16 está limitado a las proyecciones lineales de inferencia; acumulación,
  atención, normalización, activaciones y estado maestro permanecen FP32.
- El modelo sigue siendo GPT denso con atención causal multi-cabeza, LayerNorm
  y MLP Linear → GELU → Linear. GQA, RoPE y SwiGLU son experimentos futuros,
  no parte de la arquitectura actual.

## Qué significa validar

La CI host con `--all-features` verifica compilación y pruebas que pueden
ejecutarse sin GPU. No certifica que NVRTC haya compilado todos los kernels ni
que estos hayan corrido en una NVIDIA física. La validación numérica registrada
en RTX 4060 se resume en [CUDA_VALIDATION.md](CUDA_VALIDATION.md).
