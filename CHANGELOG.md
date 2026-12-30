# Changelog

## [v0.1.15] - 2026-12-09

## What's Changed
* feat: introduce validated Looped Transformer topology by @aratan in https://github.com/aratan/MyGPT/pull/38


**Full Changelog**: https://github.com/aratan/MyGPT/compare/v0.1.14...v0.1.15



## [v0.1.14] - 2026-12-06

## What's Changed
* refactor: remove unused experimental checkpoint manifest by @aratan in https://github.com/aratan/MyGPT/pull/25
* Integrate streaming data pipeline and transactional checkpoints into CUDA training by @aratan in https://github.com/aratan/MyGPT/pull/23
* fix(data): complete bounded JSONL import contract by @aratan in https://github.com/aratan/MyGPT/pull/28
* fix(data): reject duplicate JSONL object keys by @aratan in https://github.com/aratan/MyGPT/pull/29
* feat(data): train BPE directly from JSONL streams by @aratan in https://github.com/aratan/MyGPT/pull/31
* perf(cuda): cache resolved kernel function handles by @aratan in https://github.com/aratan/MyGPT/pull/32
* fix(cli): accept checkpoint bundle path when resuming by @aratan in https://github.com/aratan/MyGPT/pull/36
* feat(cuda): resident training, CLI device selection and safety monitor by @aratan in https://github.com/aratan/MyGPT/pull/19


**Full Changelog**: https://github.com/aratan/MyGPT/compare/v0.1.13...v0.1.14



## [v0.1.13] - 2026-11-28

## What's Changed
* Fix NVRTC kernel compilation and add example training data by @aratan in https://github.com/aratan/MyGPT/pull/18


**Full Changelog**: https://github.com/aratan/MyGPT/compare/v0.1.12...v0.1.13



## [v0.1.12] - 2026-11-28

## What's Changed
* feat(cuda): add autoregressive GPT generation by @aratan in https://github.com/aratan/MyGPT/pull/17


**Full Changelog**: https://github.com/aratan/MyGPT/compare/v0.1.11...v0.1.12



## [Unreleased]

### Documentation
- Cerrada sin fusionar la PR #41: sus kernels auxiliares no completaban el port CUDA de GQA/SwiGLU ni MuonAdamW; la rama se conserva para rescatar trabajo.
- README y documentos de estado alineados con el código de `main`: CUDA MHA/GELU + AdamW para entrenamiento FP32 e inferencia FP32/BF16; GQA/SwiGLU y MuonAdamW siguen limitados a CPU.
- Issue #39 mantiene el trabajo pendiente; la issue #2 conserva la aceptación física final en RTX 4060.

### Documentation
- Actualizado el README para describir MyGPT como una aplicación funcional, documentar GQA/MQA + SwiGLU como arquitectura CPU predeterminada y separar claramente el alcance CUDA.
- Revisados el estado del proyecto y la matriz de compatibilidad para distinguir las funciones integradas de los trabajos CUDA aún abiertos.
- Added the Prelude/Core/Coda Looped Transformer roadmap and architecture addendum, including CPU benchmark methodology and measured results.
- Auditoría de memoria y rendimiento CUDA medida en RTX 4060 Laptop, en `docs/MEMORY-8GB.md`: pico de VRAM por batch (medido por PID), inventario de copias host-device por paso y análisis del defecto `O(seq·head_dim²)` del kernel de atención.
- Añadida la guía `docs/CUDA-TRAINING.md` con arquitectura del backend, compilación,
  selección `--device`, entrenamiento/reanudación, validación RTX 4060 y límites actuales.
- Corregida la descripción arquitectónica del documento TTC: el modelo actual usa
  atención causal multi-cabeza, LayerNorm y MLP GELU; no GQA/SwiGLU/RMSNorm/RoPE.
- README actualizado con la ruta CUDA real y enlaces a la documentación especializada.


### Added
- Added configurable Prelude/Core/Coda recurrence over existing physical Transformer blocks on CPU and CUDA, CLI flags `--prelude-layers/--core-layers/--coda-layers`, shared Core weights, CPU finite-difference gradient validation, CUDA parity coverage, and model-file v2 with v1 legacy loading.
- Added an equal-depth CPU benchmark comparing legacy TTC and Prelude/Core/Coda.
- CUDA caches resolved `CUfunction` handles per module instead of calling `cuModuleGetFunction` on every launch.
- `tokenizer_train` admite JSONL mediante el selector compartido y muestreo determinista de texto proyectado en dos pasadas.
- JSONL import hardened: `serde_json` parser isolated in `src/import`, explicit JSON Pointer selector for `gpt_train`, 8 MiB per-record bound, blank-line and duplicate-key rejection, and selector/version-aware cache identity.
- Fuentes JSONL sobre la misma caché tokenizada y el mismo cargador por bloques: se extrae el campo configurado mediante JSON Pointer, se concatena con salto de línea y se conserva el fingerprint SHA-256 del archivo crudo. `gpt_train` requiere `--cache-dir` y `--jsonl-text-field` para JSONL.
- Checkpoint transaccional: modelo, AdamW y estado del DataLoader se publican juntos en `<model>.ckpt` con un único `rename` atómico (checksums SHA-256 por sección). Los ficheros separados se mantienen como espejo y la reanudación y los rollbacks prefieren el bundle; los checkpoints antiguos siguen cargándose.
- Entrenamiento BPE acotado en memoria con `--max-train-bytes`: muestra determinista de 64 bloques equiespaciados, hash de la muestra y conteo del train completo por streaming. Medido con 128 MiB de corpus y 32 MiB de muestra: 220 MiB de RSS.
- Caché tokenizada por split y cargador por bloques con RAM acotada (`src/streaming.rs`): cabecera autodescriptiva con fingerprints SHA-256 de fuente y tokenizador, checksum del payload, publicación atómica y lectura por bloques barajados. Se activa con `--cache-dir` y `--block-size`; el camino en memoria se conserva para corpus pequeños.
- Estado de entrenamiento v3 con `LoaderState::{Memory, Streaming}`, compatible con la lectura de checkpoints v1/v2; la reanudación valida identidad de caché, bloque, cursor y RNG.
- SHA-256 incremental sin dependencias (`src/sha256.rs`) y `AtomicFile` reutilizable para cachés de gran tamaño.
- Medición real del pipeline streaming en RTX 4060 con 64 MiB, 128 MiB y el split oficial completo de 1,92 GB de TinyStories (584,8 M tokens, 538,2 MiB de RSS pico, ~40 000 tokens/s por paso CUDA) y reanudación CUDA; ver `docs/STREAMING-RESULTS.md`.
- KV cache de K/V por capa para generación incremental en CPU y CUDA; el prompt se procesa una vez y cada token nuevo evalúa solo una posición.
- Best-of-N por verosimilitud media (`GPT::generate_best_of_n`, `--best-of-n`) y scoring teacher-forced (`mean_log_probability`).
- Sampling en GPU (`sample_token_f32`): penalización por repetición, temperatura y top-k en VRAM; solo se descarga el ID del token. Incluye `CudaSamplingWorkspace` reutilizable.
- Benchmark reproducible CPU/CUDA en `examples/inference_bench.rs` y `docs/BENCHMARKS.md`.
- BF16 de inferencia para proyecciones lineales CUDA (`--dtype bf16`) con pesos maestros FP32, `cublasGemmEx` y acumulación FP32; validación de logits contra FP32 en `docs/MIXED-PRECISION.md`.
- Caché de buffers por contexto (hasta 256 MiB) para reutilizar asignaciones exactas y evitar `cuMemAlloc`/`cuMemFree` por operación.
- Kernel fusionado `add_layer_norm_rows_f32`: suma residual y LayerNorm por fila en un solo lanzamiento, usado en el decode cacheado FP32/BF16. Validado contra las operaciones separadas; bajo la GPU compartida no se midió mejora (ver `docs/BENCHMARKS.md`).
- Experimento histórico de TinyStories con BPE 1024 y 5000 pasos CUDA. **Advertencia añadida posteriormente:** se entrenó usando `TinyStories-valid.txt` como corpus único y un split interno; la perplejidad 13,8 no es una evaluación estándar del split oficial. El protocolo corregido usa train/validation oficiales separados y requiere repetir el experimento.
- Experimento de TinyStories repetido con los splits oficiales completos: 5000 pasos CUDA (5 282 304 parámetros, dos tramos de LR), caché de 584,8 M tokens reutilizada y validación final 2,8417 (perplejidad 17,14) en el paso 5000, con 719,2 MiB de RSS pico. Ver `docs/DATASET-TINYSTORIES.md`.

### Fixed
- El rollback del monitor en CUDA suelta el trainer anterior antes de reconstruirlo; antes ambos conjuntos de pesos, gradientes y momentos AdamW coexistían en VRAM durante la restauración (pico medido de 424 a 312 MiB con la misma trayectoria de entrenamiento).
- `gpt_train --lr` al reanudar aplica ahora el learning rate indicado; antes se ignoraba en silencio y el tramo continuaba con el valor guardado en AdamW, lo que impedía reproducir schedules por tramos.
- Rollback del monitor restaura también el estado del data loader cuando el checkpoint lo contiene, evitando saltar batches tras volver a pesos anteriores.
- `write_atomic` sincroniza el directorio tras el `rename` en Unix, y el test de fallo comprueba que no quedan temporales ni se reemplaza el destino.
- Gradient checkpointing en el backward recurrente CUDA (`cycles > 1`): solo se retienen entradas de bloque/ciclo y se recomputan activaciones, reduciendo el pico de VRAM del bucle.
- Entrenamiento con profundidad recurrente aleatoria (`--train-ttc-cycles`) y backward a través de varios ciclos con pesos compartidos, en CPU y CUDA.
- Test-time compute por profundidad recurrente: `TestTimeConfig` reutiliza la pila de bloques con inyección residual y parada adaptativa opcional, sin cambiar pesos ni checkpoints. Disponible en CPU y CUDA, y en `gpt_chat` con `--ttc-cycles`/`--ttc-tolerance`.
- `--device auto|cpu|cuda` en `gpt_train` y `gpt_chat`: entrenamiento GPU completo (backward, clipping, AdamW, evaluación y checkpoints/reanudación) y generación GPU, con error explícito si se pide CUDA sin soporte.
- `TrainingMonitor` (`src/monitor.rs`): EMA de pérdida con desviación estándar, detección de NaN/Inf y picos, límite de norma de gradientes, divergencia de validación y colapso de entropía, con `SkipStep`, `Rollback`, `EarlyStop` y `Abort`.
- Entropía de la softmax final: helper CPU `mean_softmax_entropy` y kernel CUDA `softmax_entropy_rows_f32`, con test de paridad.
- Rollback del monitor al último checkpoint de disco con reducción del learning rate, y early stopping por validación/entropía en `gpt_train`.
- `AdamW::moments`/`moments_mut`, `set_learning_rate` y sincronización de momentos GPU↔host para reanudar AdamW sin reiniciar contadores.
- CUDA backward end-to-end: activations stay resident in VRAM through an `ActivationTape`, and gradients are accumulated in per-parameter device buffers with the same canonical order as the CPU model.
- CUDA kernels for linear backward (transposed cuBLAS), GELU, LayerNorm, causal attention, cross-entropy with mask, embedding scatter-add, accumulation and in-place scaling.
- `CudaOptimizerState`: AdamW moments resident in VRAM, operating directly on `CudaGPT` parameters and gradients, plus global gradient norm and clipping.
- `CudaGPT::copy_parameters_to_cpu` for explicit GPU→CPU checkpoint export.
- Physical validation on an RTX 4060 Laptop GPU (sm_89, driver 13.5): CPU/CUDA weight-gradient parity below `2e-4`, AdamW step parity below `2e-5`, GPU loss reduction over 30 steps, and inference parity with the repository checkpoint (logits max diff `1e-6`, identical greedy generation).

### Fixed
- `ActivationTape::clear` ahora suma al contador acumulado los bytes de activaciones que libera; antes el contador podía quedar por debajo de los bytes realmente liberados.
- El benchmark CUDA sincroniza explícitamente antes y después del tramo de decode para incluir el trabajo encolado en el tiempo medido.
- `add_position_embeddings_f32` did not declare its output pointer, so the kernel wrote into the embedding buffer and left the output uninitialized. This broke full GPT forward on real hardware and is now covered by the CPU/CUDA parity tests.

### Notes
- CUDA inference includes KV cache CPU/CUDA and GPU-resident sampling; only the selected token ID returns to host. BF16 is available for inference projections with FP32 accumulation; training remains FP32.
- Transactional checkpoint bundle `<model>.ckpt` (model + AdamW + DataLoader state with SHA-256) is implemented alongside legacy file mirrors. BF16 training, AdamW 8-bit and optimizer offload remain unimplemented.
- Automatic release is already wired to pushes on `main` associated with a merged PR; `release:major`, `release:minor` and `release:skip` control SemVer behavior.
- `gpt_train` and `gpt_chat` accept `--device auto|cpu|cuda`; CUDA is used only when built with `--features cuda` and a device is available.
- The training monitor checks loss and gradients every step, and validation/entropy every `--eval-every`; rollbacks restore the last on-disk checkpoint.

## [v0.1.11] - 2026-11-28

## What's Changed
* feat(cuda): execute full TransformerBlock on GPU by @aratan in https://github.com/aratan/MyGPT/pull/16


**Full Changelog**: https://github.com/aratan/MyGPT/compare/v0.1.10...v0.1.11



## [v0.1.10] - 2026-11-28

## What's Changed
* feat(cuda): compose multi-head attention on GPU by @aratan in https://github.com/aratan/MyGPT/pull/15


**Full Changelog**: https://github.com/aratan/MyGPT/compare/v0.1.9...v0.1.10



## [v0.1.9] - 2026-11-28

## What's Changed
* feat(cuda): implement causal multi-head attention by @aratan in https://github.com/aratan/MyGPT/pull/14


**Full Changelog**: https://github.com/aratan/MyGPT/compare/v0.1.8...v0.1.9



## [v0.1.8] - 2026-11-28

## What's Changed
* fix(release): create annotated tags through GitHub API by @aratan in https://github.com/aratan/MyGPT/pull/12
* fix(release): repair automatic tag workflow YAML by @aratan in https://github.com/aratan/MyGPT/pull/13


**Full Changelog**: https://github.com/aratan/MyGPT/compare/v0.1.7...v0.1.8



## [v0.1.7] - 2026-11-28

## What's Changed
* feat(cuda): add GELU activation for GPT MLP by @aratan in https://github.com/aratan/MyGPT/pull/10


**Full Changelog**: https://github.com/aratan/MyGPT/compare/v0.1.6...v0.1.7



## [v0.1.6] - 2026-11-28

## What's Changed
* feat(cuda): add linear bias and positional embeddings by @aratan in https://github.com/aratan/MyGPT/pull/9


**Full Changelog**: https://github.com/aratan/MyGPT/compare/v0.1.5...v0.1.6



## [v0.1.5] - 2026-11-28

## What's Changed
* feat(cuda): añadir embeddings y proyecciones lineales GPU by @aratan in https://github.com/aratan/MyGPT/pull/8


**Full Changelog**: https://github.com/aratan/MyGPT/compare/v0.1.4...v0.1.5



## [v0.1.4] - 2026-11-28

## What's Changed
* feat(cuda): añadir backend tensorial residente FP32 by @aratan in https://github.com/aratan/MyGPT/pull/7


**Full Changelog**: https://github.com/aratan/MyGPT/compare/v0.1.3...v0.1.4



## [v0.1.3] - 2026-11-28

## What's Changed
* feat(cuda): integrar NVRTC y kernels FP32 en main by @aratan in https://github.com/aratan/MyGPT/pull/6


**Full Changelog**: https://github.com/aratan/MyGPT/compare/v0.1.2...v0.1.3



## [v0.1.2] - 2026-11-28

**Full Changelog**: https://github.com/aratan/MyGPT/compare/v0.1.1...v0.1.2



## [v0.1.1] - 2026-11-28

## What's Changed
* Endurecer persistencia y validación de checkpoints by @aratan in https://github.com/aratan/MyGPT/pull/1


**Full Changelog**: https://github.com/aratan/MyGPT/compare/v0.1.0...v0.1.1



El historial de cambios por versión se genera automáticamente al publicar cada GitHub Release.
Consulta [Releases](https://github.com/aratan/MyGPT/releases) para las novedades, correcciones,
cambios incompatibles, artefactos y hashes SHA-256 de cada versión.

Las etiquetas de PR controlan el incremento SemVer:
- `release:major`: cambio incompatible.
- `release:minor`: funcionalidad compatible.
- `release:patch` o sin etiqueta: corrección o mejora compatible.
- `release:skip`: no publicar una versión para esa PR.
