# Auditoría de arquitectura AS-IS de MyGPT

**Fecha:** 2026-12-01  
**Rama auditada:** `feature/cuda-training-state`  
**HEAD de código auditado:** `79e8b6d0cae4139e845692eeeb84a20f6dec4380`  
**Alcance:** código Rust, pipeline de datos, tokenización, GPT, entrenamiento, CUDA, persistencia y dependencias. Esta auditoría distingue las capacidades implementadas de los formatos y contratos todavía propuestos.

## 1. Resumen ejecutivo

MyGPT es un motor GPT propio en Rust, con backend CPU y backend CUDA opcional para Linux. Mantiene dependencias de formato aisladas (`serde`/`serde_json`) para importar JSONL; el núcleo ML no depende de frameworks externos. Incluye entrenamiento GPT, BPE byte-level, generación, importación JSONL mediante `serde_json` aislado, caché/loader streaming y checkpoints transaccionales.

No es todavía un framework genérico de entrenamiento de modelos externos. El contrato de datos admite texto plano y JSONL proyectado a texto antes de BPE; los datos se convierten a IDs y secuencias `u32`; el modelo es la arquitectura GPT propia. No hay un importador general de pesos Safetensors/GGUF ni un runtime de modelos de embeddings semánticos externos.

**Conclusión:** conservar el núcleo actual. Generalizar primero los contratos de dataset y tokenizer, sin añadir formatos ni traits vacíos. Los adaptadores de pesos/modelos deben ser una capa posterior e independiente.

## Addendum 2026-12-08 — Topología Looped Transformer

Este documento conserva la auditoría histórica del 2026-12-01. El estado actual de la rama `feature/looped-transformer-architecture` incorpora además la topología recurrente configurable (PR #38, todavía abierta):

- `src/looped.rs`: `LoopedTopology` valida una partición contigua de los bloques físicos en Prelude, Core y Coda. Core no puede estar vacío.
- CPU: Prelude una vez, Core una vez por ciclo y Coda una vez; el backward manual acumula gradientes sobre los mismos bloques Core e incorpora el gradiente de las inyecciones.
- CUDA: `CudaGPT` conserva la topología importada del GPT CPU; forward y backward con gradient checkpointing reutilizan los kernels y bloques existentes.
- Persistencia: archivo del modelo v2 guarda P/K/C; v1 se interpreta como legacy (P=0, K=todas las capas, C=0). El bundle transaccional mantiene sus secciones y formato.
- Validación: CI de la rama pasa Clippy, tests, compilación Release y benchmark CPU. El gradiente del Core se contrasta por diferencias finitas. La prueba CPU/CUDA está añadida, pero no sustituye la aceptación física en RTX 4060 (issue #2).
- Benchmark de igual profundidad lógica (12 aplicaciones de bloques): dos ejecuciones `ubuntu-latest` dieron diferencias relativas de mediana de +0,18 % y +0,15 % para Prelude/Core/Coda frente a legacy. La latencia absoluta varió entre ejecuciones del runner; no hay evidencia para cambiar el default legacy.

La topología actual reutiliza los bloques físicos existentes; no crea una segunda pila de parámetros ni altera el formato del bundle de checkpoint.

## 2. Inventario del código actual

| Responsabilidad | Implementación | Observación |
|---|---|---|
| Tensor CPU | `src/tensor.rs` | Tensor denso FP32 propio |
| Operaciones/autograd manual | `src/ops.rs`, `src/backprop.rs` | Backward implementado en Rust |
| Modelo | `src/gpt.rs`, `src/embedding.rs`, `src/attention.rs`, `src/transformer.rs` | GPT propio; vocabulario y parámetros ligados al modelo |
| Tokenizador | `src/tokenizer.rs` | Byte-level BPE, formato binario propio `MINIGPTB` |
| Importación | `src/import/jsonl.rs` | Selector JSON Pointer, parser `serde_json`, rechazo de claves duplicadas, errores por split/línea y límite 8 MiB |
| Loader en memoria | `src/data.rs` | Materializa texto, IDs y secuencias |
| Loader streaming | `src/streaming.rs` | Caché tokenizada por split y bloques; acepta texto plano y JSONL con selector explícito; RAM acotada por bloque y línea JSONL (8 MiB máx.) |
| Estado de entrenamiento | `src/training_state.rs` | Versiones v1-v4; cursor/RNG, fingerprints SHA-256 en memoria y metadatos de loader |
| Checkpoint | `src/checkpoint.rs`, `src/serialize.rs` | Bundle modelo + AdamW + loader, checksums SHA-256 y publicación atómica |
| Optimizador CPU | `src/adamw.rs` | AdamW FP32, clipping y serialización propia |
| CUDA | `src/cuda.rs`, `src/cuda/*.rs` | Driver API dinámica, NVRTC, cuBLAS, kernels propios, cache de CUfunction por módulo y snapshot de memoria global/contextual |
| Selección de dispositivo | `src/device.rs` | `auto/cpu/cuda`; CUDA solicitada falla explícitamente si no está disponible |
| Monitor | `src/monitor.rs` | Detección de anomalías, rollback y early stopping |
| CLI | `src/bin/*.rs`, `src/cli.rs` | Entrenamiento, tokenizador, chat y datos sintéticos |

## 3. Dependencias y límites de plataforma

- `Cargo.toml` declara `serde = 1.0.229` (visitor) y `serde_json = 1.0.154` (parser) como dependencias de borde para JSONL; no se filtran al núcleo tensorial, GPT ni CUDA.
- La feature `cuda` es opcional; `src/lib.rs` limita CUDA a Linux.
- CUDA Driver API se carga dinámicamente; NVRTC compila los kernels y cuBLAS realiza operaciones matriciales.
- El host, los loaders, la serialización, el modelo y los optimizadores están escritos en Rust. Los kernels del dispositivo son código CUDA compilado por NVRTC; por tanto, “todo Rust” no describe literalmente el código que ejecuta la GPU.
- No hay runtime Python, PyTorch, Transformers ni LangChain.

## 4. Contratos reales y acoplamientos

### 4.1 Datos

`SequenceBatch` en `src/data.rs` contiene `inputs/targets: Vec<u32>`, máscara, batch, longitud y recuento de tokens reales. El contrato que consume el entrenamiento ya está razonablemente desacoplado del origen: `SequenceLoader` puede envolver el loader en memoria o el streaming.

El origen, sin embargo, es texto UTF-8. No existe aún un registro tipado genérico de campos ni un descriptor persistente de dataset con licencia, procedencia, versión de esquema y configuración de transformación.

### 4.2 Tokenizador y modelo

`BpeTokenizer` tiene vocabulario byte-level propio, tokens especiales fijos y serialización versionada. `GPT` requiere que el tamaño del vocabulario coincida con el modelo. Cambiar tokenizer o IDs sin transformar embeddings y cabeza de salida invalida los pesos.

Los embeddings de token del GPT no son embeddings semánticos de recuperación. No existe aún un contrato `EmbeddingModel` independiente ni un vector store.

### 4.3 Checkpoints

`CheckpointBundle` publica tres secciones: modelo, AdamW y estado del loader. El bundle es la fuente de verdad y los ficheros separados son espejos de compatibilidad. La cabecera versionada contiene tamaños y SHA-256 por sección; el archivo se publica mediante `AtomicFile`.



**Actualización de cierre (2026-12-01):** `gpt_train --resume` normaliza tanto la ruta del modelo como la del bundle (PR #36). `tests/cli_resume.rs` ejecuta en CPU el flujo tokenizer → entrenamiento → bundle → eliminación de espejos legacy → reanudación desde bundle → inferencia con `gpt_chat`; CI #267 pasó formato, Clippy, tests y release. La prueba repite explícitamente `--context-length` y `--batch-size` porque esos parámetros aún no se persisten en `TrainingState`.
El estado de entrenamiento guarda rutas, época, tokens procesados y estado del loader. Desde la versión 4 guarda además SHA-256 de train, validation y tokenizer en modo memoria; streaming mantiene esos hashes en `CacheIdentity`. El tokenizer no se incrusta como sección independiente del bundle: se referencia por ruta y su identidad se verifica, pero el artefacto sigue siendo externo. La CLI `gpt_train --resume` acepta tanto la ruta del modelo (`model.bin`) como la del bundle (`model.bin.ckpt`); normaliza ambas antes de resolver bundle, espejos legacy y nombres de salida (PR #36).

## 5. Hallazgos y riesgos priorizados

### P1 — Identidad del dataset en modo memoria — RESUELTO

La auditoría detectó que `DataLoaderState` conservaba orden, cursores y RNG, pero no la identidad del contenido. Un reemplazo de corpus en la misma ruta podía restaurar el muestreo sobre datos distintos.

**Corrección implementada en TrainingState v4 (issue #26):** se persisten SHA-256 independientes de train, validation y tokenizer en modo memoria. Antes de restaurar, `gpt_train` compara los fingerprints además de las rutas. Si falta la identidad (estados legacy v1-v3) o algún contenido cambió, conserva modelo/AdamW y reinicia ambos loaders y los contadores. El camino de rollback aplica la misma validación. Streaming mantiene su `CacheIdentity` con SHA-256.

**Validación:** tests de round-trip v4, compatibilidad v1-v3, identidad estable y sustitución de train/validation/tokenizer manteniendo ruta y tamaño. CI run `46319586484`: Clippy, tests y compilación release completados con éxito. La issue #26 está cerrada.

### P1 — El checkpoint no incluye el artefacto tokenizer

El estado conserva la ruta del tokenizer y el loader streaming guarda su fingerprint. No se incrusta el archivo tokenizer en el bundle. Si el fichero desaparece o cambia, la reanudación depende de una ruta externa y de las validaciones del loader.

**Corrección futura:** incluir identidad SHA-256 y metadatos de tokenizer en el estado común; estudiar incluir el artefacto en un formato de checkpoint futuro, manteniendo compatibilidad legacy.

### P1 — Soporte CUDA y validación física

CI comprueba calidad, tests y compilación en host, pero no certifica ejecución CUDA. La ruta CUDA solo está soportada en Linux y depende del driver NVIDIA y de NVRTC/cuBLAS disponibles en ejecución. `CudaContext::memory_snapshot()` consulta memoria libre/total del dispositivo y bytes activos, pool y pico de buffers del contexto; `gpt_train` imprime snapshots inicial/final.

**Evidencia física existente:** `docs/CUDA_VALIDATION.md` registra forward/backward, AdamW, entrenamiento, reanudación, inferencia y paridad en RTX 4060. `docs/MEMORY-8GB.md` contiene mediciones de RAM/VRAM con `nvidia-smi`; por tanto, no es correcto afirmar que falta toda validación física.

**Pendiente:** correlacionar el snapshot del contexto con `nvidia-smi` durante la misma ejecución, desglosar picos por fase/categoría de buffer y repetir benchmarks tras las optimizaciones. BF16 de entrenamiento con acumulación FP32 no está integrado en esta rama; PR #34 contiene una implementación en draft que requiere validación física. CI verde no sustituye esas mediciones.

### P2 — Descriptor persistente de dataset pendiente

Texto/UTF-8 y JSONL están implementados en `gpt_train` y `tokenizer_train`. JSONL usa `serde_json`, visitor `serde` que rechaza claves duplicadas, selector JSON Pointer y fingerprint de bytes originales en la caché streaming. Parquet, Arrow, audio, imagen y multimodal no están implementados.

**Evolución mínima:** descriptor persistente de dataset/split, procedencia/licencia y transformaciones versionadas.

### P2 — Interoperabilidad de pesos/modelos no implementada

La serialización actual es propia. No hay importador general de Safetensors/GGUF ni perfiles de arquitectura externos. Leer un contenedor no implica soportar su arquitectura, tokenizer, RoPE, normalización, cuantización o backward.

**Evolución mínima:** lector de contenedor aislado, mapa canónico de tensores y perfil explícito de arquitectura; primera conversión solo para una variante GPT que tenga tests de equivalencia.

### P2 — Escalado de entrenamiento

El entrenamiento actual es FP32; BF16 está limitado a proyecciones de inferencia. AdamW 8-bit, offload, paralelismo distribuido y entrenamiento multimodal no están implementados. Una RTX 4060 de 8 GB permite validar modelos pequeños, no entrenar un modelo de frontera a escala.

## 6. Arquitectura objetivo incremental (TO-BE)

1. **Dataset descriptor:** identidad, revisión, licencia, procedencia, schema, split y hashes.
2. **SampleReader:** lectura incremental con errores explícitos; adaptadores concretos para texto y JSONL.
3. **Tokenizer contract:** identidad, versión, vocabulario, tokens especiales y encode/decode; conservar BPE como primera implementación.
4. **Batch contract:** mantener `SequenceBatch` como entrada de entrenamiento y aislar las conversiones de formatos externos antes de llegar a él.
5. **Model profile:** arquitectura, dimensiones, tokenizer, dtype y convenciones; rechazo estricto de tensores incompatibles.
6. **Weight adapters:** formato de contenedor separado de conversión de tensores y soporte de arquitectura.
7. **Semantic embeddings:** subsistema independiente del embedding de tokens GPT.

No introducir simultáneamente todos los formatos. Cada adaptador debe tener un consumidor real, fixtures pequeños, pruebas negativas, procedencia y benchmark cuando afecte al rendimiento.

## 7. Secuencia técnica recomendada

| Prioridad | Trabajo | Criterio de salida |
|---|---|---|
| 1 | Fingerprints para loader en memoria y TrainingState v4 | **Completado** — issue #26 cerrada; CI verde |
| 2 | DatasetDescriptor persistente | Procedencia/licencia, revisión, esquema y splits versionados; JSONL ya entra en `gpt_train` |
| 3 | Contrato de tokenizer y metadata | Incompatibilidad de vocabulario/IDs rechazada |
| 4 | Auditoría de memoria y BF16 de entrenamiento | Instrumentación inicial implementada; medición física y desglose por fase pendientes |
| 5 | Importador de contenedor para una arquitectura | Tensores completos, nombres/formas/dtypes validados |
| 6 | EmbeddingModel semántico separado | Dimensión, pooling, tokenizer y versión declarados |

## 8. Referencias de código

- `Cargo.toml`: dependencias y feature CUDA.
- `src/lib.rs`: módulos y exports públicos.
- `src/data.rs`: `SequenceBatch`, `TextDataLoader`, `DataLoaderState`.
- `src/streaming.rs`: caché, `CacheIdentity`, `StreamingDataLoader`.
- `src/tokenizer.rs`: BPE y formato tokenizer.
- `src/import/jsonl.rs`: proyección de registros JSONL mediante JSON Pointer.
- `src/gpt.rs`, `src/transformer.rs`: arquitectura del modelo.
- `src/checkpoint.rs`, `src/training_state.rs`: persistencia y reanudación.
- `src/cuda/*.rs`: backend GPU.
- `docs/ARCHITECTURE-DECISIONS.md`: decisiones TO-BE e interoperabilidad.
- `docs/MEMORY-8GB.md`: límites actuales de memoria y precisión.
