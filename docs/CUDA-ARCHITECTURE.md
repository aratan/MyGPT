# Arquitectura CUDA

## Estado

La integración CUDA es optativa mediante `--features cuda` y actualmente solo se habilita en Linux. El build por defecto continúa siendo CPU-only y no requiere CUDA Toolkit.

| Capa | Estado |
|---|---|
| CUDA Driver API dinámica | Implementada |
| Descubrimiento de dispositivos, contexto, buffers FP32 y streams | Implementada |
| cuBLAS SGEMM FP32 | Implementada |
| Asociación cuBLAS a streams explícitos | Implementada |
| NVRTC: CUDA C++ → PTX en ejecución | Implementada en código; requiere runtime NVIDIA |
| Carga de módulos y lanzamiento de kernels | Implementada en código |
| Elementwise add/mul y escala FP32 | Implementadas en código |
| Reducción FP32 a escalar | Implementada en código |
| Softmax estable por fila | Implementada en código |
| LayerNorm por fila (varianza en dos pasadas) | Implementada en código |
| Validación numérica real en RTX 4060 Laptop (sm_89) | Realizada |
| Integración con Tensor/Transformer | Implementada |
| Cinta de activaciones residente (`ActivationTape`) | Implementada |
| Backward de bloque y GPT completo | Implementado |
| Clipping y AdamW con estado residente | Implementados (`CudaOptimizerState`) |
| Entrenamiento e inferencia GPU | Implementados a nivel de API |
| Selección de dispositivo en `gpt_train`/`gpt_chat` | Implementada (`--device`) |
| Monitor de entrenamiento y parada de emergencia | Implementado (`TrainingMonitor`) |

## Diseño

- `CudaRuntime` carga el driver NVIDIA dinámicamente y enumera dispositivos.
- `CudaContext` posee un contexto RAII.
- `CudaBuffer` mantiene los datos FP32 en VRAM. Las transferencias host/device son explícitas.
- `CudaStream` controla la cola de trabajo.
- `CudaBlas` ejecuta SGEMM sobre buffers residentes; el handle puede asociarse a un stream explícito.
- `CudaKernelModule` compila fuentes CUDA con NVRTC, carga el PTX y expone funciones.
- `CudaKernelModule::compile_builtin_ops` compila los kernels iniciales. Sus operaciones encolan trabajo sin copiar datos a RAM ni sincronizar automáticamente.
- `CudaTensor` (backend residente) envuelve un `CudaBuffer` y su forma; las operaciones encadenan kernels y cuBLAS sobre el mismo stream.

## Cinta de activaciones y backward

El forward con cinta (`TransformerBlockTape`) guarda en VRAM las activaciones que el
backward necesita: entrada del bloque, salidas normalizadas, Q/K/V, contexto de
atención, proyección, residuales, preactivación y salida del MLP. Cada tensor se
referencia con un `TapeRef` estable y se libera explícitamente al terminar el
backward; `ActivationTape` contabiliza bytes vivos, pico y liberados. Las
probabilidades de atención no se almacenan: se recalculan en el kernel backward
desde Q/K, ahorrando VRAM a cambio de repetición de trabajo.

`CudaGPT::backward` retrocede desde la cross-entropy hasta los embeddings y acumula
un gradiente por parámetro en `CudaGPT::gradients`, en el mismo orden canónico que
`GPT::parameter(index)`. Las matrices usan cuBLAS con flags de transposición para
`dX = dY·Wᵀ` y `dW = Xᵀ·dY`. `CudaOptimizerState` mantiene solo los momentos AdamW en
VRAM y actualiza los buffers del modelo sin descargarlos; el checkpoint se exporta
explícitamente con `CudaGPT::copy_parameters_to_cpu`.

## Arquitectura objetivo

La RTX 4060 usa compute capability 8.9, por tanto NVRTC recibe `compute_89`. FP32 es la referencia inicial. FP16/BF16 se evaluarán después, con acumulación FP32 y pruebas de tolerancia.

## Validación requerida

1. Ejecutar en GPU real la compilación NVRTC y cada kernel.
2. Comparar resultados con las operaciones CPU usando entradas aleatorias, casos límite y tolerancias explícitas.
3. Medir errores numéricos de LayerNorm/softmax y tamaños no múltiplos de 256.
4. Integrar un tensor CUDA residente sin transferencias por operación.
5. Conectar forward, backward y AdamW antes de declarar entrenamiento/inferencia CUDA disponibles. (Completado a nivel de API; falta el selector de dispositivo en el CLI.)

La CI CPU con `--all-features` solo verifica compilación y tests que no necesitan GPU. No demuestra que NVRTC o los kernels se hayan ejecutado físicamente.
