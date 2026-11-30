# Decisiones de arquitectura e interoperabilidad

**Auditoría del código actual:** [ARCHITECTURE-AS-IS.md](ARCHITECTURE-AS-IS.md), actualizada el 30-11-2026 sobre `feat/cuda-bf16-training-final`, tras integrar PR #28, PR #29, PR #31 y PR #32; PR #33 y PR #34 siguen en draft. Ese documento separa capacidades verificadas, límites y riesgos P1/P2 del diseño objetivo de este archivo.

**Estado:** propuesta arquitectónica aprobada para guiar el trabajo; los contratos y adaptadores descritos aquí no implican que ya estén implementados.
**Ámbito:** rama de integración `feature/cuda-training-state` (PR #19), JSONL integrado por PR #28–#31 y propuestas CUDA en PR #33/34.
**Principio rector:** conservar y evolucionar el motor propio Rust/CUDA. Los formatos, datasets y modelos externos se conectan mediante adaptadores aislados; nunca se convierten en dependencias del motor de entrenamiento.

## 1. Objetivos y límites

1. Mantener en Rust el código de aplicación, control, gestión de datos, serialización, entrenamiento y adaptadores.
2. Mantener CUDA como backend acelerado opcional, con CPU como referencia funcional y numérica.
3. No introducir Python, PyTorch, Transformers, LangChain ni otro framework ML como runtime o motor delegado.
4. No reescribir componentes existentes sin demostrar una limitación y comparar la alternativa con pruebas y benchmarks.
5. Permitir interoperabilidad con datasets, tokenizadores, pesos y modelos de embeddings externos cuando exista compatibilidad verificable.
6. No prometer entrenamiento de cualquier modelo importado: importar un contenedor de tensores no equivale a soportar su arquitectura ni su ciclo de entrenamiento.

**Nota técnica CUDA:** el host y la lógica del motor son Rust. El backend actual compila kernels CUDA mediante NVRTC; el código de kernel es código CUDA, no Python. No se debe describir el proyecto como “100 % Rust” en el sentido literal de que el dispositivo no contiene código CUDA.

## 2. Arquitectura por responsabilidades

| Subsistema | Responsabilidad | Regla de separación |
|---|---|---|
| Núcleo tensorial | Tensores, operaciones, CPU y CUDA | No conoce proveedores ni formatos de dataset |
| Modelo | Arquitectura, configuración, parámetros y forward/backward | La identidad del modelo incluye arquitectura y tokenizer compatibles |
| Entrenamiento | Pérdida, gradientes, optimizador, precisión y planificación | Consume batches y modelo mediante contratos internos |
| Datos | Fuentes, splits, muestras, normalización y batching | No depende de GPT ni de CUDA |
| Tokenización | Codificación, decodificación, vocabulario y versión | Contrato separado; BPE actual se conserva como implementación |
| Embeddings semánticos | Generación/lectura de vectores para recuperación y búsqueda | No se confunde con embeddings de tokens del Transformer |
| Interoperabilidad | Lectores y convertidores externos | Adaptadores en el borde; formato canónico interno versionado |
| Checkpoints | Estado coherente de modelo, optimizador y loader | Una generación representa un estado recuperable completo |

Flujo de datos previsto:

`Fuente → lector → normalización → tokenizador → secuencias/batches → entrenamiento/evaluación`

Los adaptadores terminan en contratos internos estables. El núcleo no debe contener ramas específicas para Hugging Face, Google, un repositorio concreto o un formato externo.

## 3. Contratos que se deben diseñar

### 3.1 Datasets

Contrato conceptual mínimo:

- `DatasetDescriptor`: identificador, versión, procedencia, licencia, checksum, esquema y configuración de preprocesamiento.
- `DatasetSplit`: nombre y origen explícitos (`train`, `validation`, `test` u otros); no se infieren ni se mezclan.
- `Sample`: campos tipados y metadatos necesarios, sin asumir que todo registro es una cadena.
- `SampleReader`: lectura incremental y errores explícitos; el lector no carga obligatoriamente el dataset entero en RAM.
- `DatasetAdapter`: convierte un formato de origen a los registros internos sin modificar los datos originales.

Primera implementación: texto plano y JSONL. JSONL entra por `serde_json` desde un selector JSON Pointer configurable, con lectura incremental y caché streaming compartida por `gpt_train` y `tokenizer_train`; este último puede muestrear el flujo proyectado sin materializar el corpus completo. Parquet/Arrow se evalúan después de disponer de un caso real, medir coste y elegir una implementación Rust mantenible. La compatibilidad con Hugging Face Datasets se entiende inicialmente como lectura de exportaciones/formatos soportados, no como dependencia de su runtime Python.

### 3.2 Tokenizadores

- El tokenizador es un componente versionado independiente del modelo.
- El contrato debe exponer encode/decode, identidad, vocabulario y metadatos necesarios para reproducibilidad.
- El BPE propio actual es la implementación inicial y no se sustituye por defecto.
- Los pesos de un modelo externo solo se aceptan si el mapeo de IDs, vocabulario, tokens especiales y embeddings de entrada/salida es coherente.
- No se permite cambiar el tokenizer de un modelo importado sin conversión explícita y validada de sus embeddings y cabeza de salida.

### 3.3 Modelos y pesos externos

Separar tres operaciones que no son equivalentes:

1. **Leer contenedor:** interpretar tensores y metadatos (por ejemplo, Safetensors o GGUF).
2. **Convertir pesos:** mapear nombres, formas, orientación, dtype y convenciones al formato canónico.
3. **Soportar arquitectura:** implementar y validar las operaciones que definen el modelo.

Cada adaptador declara un perfil explícito: arquitectura y variante, dimensiones, número de capas/cabezas, normalización, sesgos, activaciones, atención, posiciones (absolutas, RoPE u otras), tokenizer, dtype y cuantización.

Un importador debe fallar de forma explícita ante campos desconocidos, tensores ausentes, dimensiones incompatibles, tokenizer no compatible o variantes no implementadas. No debe realizar conversiones silenciosas ni cargar parcialmente un modelo como si fuera funcional.

Safetensors y GGUF son candidatos de formato, no promesas de compatibilidad universal. GGUF puede contener pesos cuantizados orientados a inferencia; la importación no implica que esos pesos sean directamente entrenables. La primera arquitectura soportada será la arquitectura GPT propia actual, salvo decisión posterior documentada.

### 3.4 Embeddings semánticos

- Crear un subsistema separado, conceptualmente `EmbeddingModel`, con identidad/versionado, dimensión, dtype, pooling, normalización y tokenizer requerido.
- Permitir generar vectores con un modelo abierto mediante un adaptador Rust cuando su arquitectura y pesos estén soportados.
- Mantener separado el vector de recuperación del embedding de token usado por el Transformer.
- No exigir que el modelo de embeddings sea el mismo modelo que genera texto.
- La búsqueda/vector store se considera otra responsabilidad; no se introduce en el núcleo tensorial sin necesidad demostrada.

### 3.5 Checkpoints

Un checkpoint lógico debe identificar una generación completa e incluir manifiesto versionado, hashes y referencias a modelo, optimizador, estado del loader, configuración, tokenizer y dataset/splits. La publicación debe ser atómica a nivel de manifiesto/generación; no basta con que cada fichero sea atómico por separado. La recuperación debe detectar generaciones incompletas y conservar la última generación válida.

## 4. Dependencias y política de implementación

- Sin dependencias de Python ni frameworks externos de ML como motor.
- Preferir implementación Rust propia cuando el alcance sea razonable y la carga de mantenimiento esté justificada.
- Se permiten crates Rust pequeños y específicos solo tras revisar licencia, mantenimiento, seguridad, coste de compilación y aislamiento. `serde_json 1.0.154` es el parser JSONL y `serde 1.0.229` aporta el visitor que rechaza claves duplicadas; ambas dependencias quedan en el borde y no se filtran al núcleo.
- No implementar simultáneamente texto, JSONL, CSV, Parquet, Arrow, streaming distribuido y multimodal. Priorizar por necesidad y pruebas.
- No añadir abstracciones genéricas vacías ni traits que no tengan al menos una implementación real y un consumidor claro.

## 5. Rendimiento, precisión y escalado

El lenguaje de implementación no demuestra rendimiento. Toda mejora debe medirse frente a una referencia reproducible, separando CPU, transferencia, kernels, memoria y tiempo de entrenamiento.

La evolución prevista, no toda de implementación inmediata:

1. Medición fiable de RAM/VRAM y eliminación de copias evitables.
2. Kernels y benchmarks reproducibles con GPU en condiciones controladas.
3. BF16 de entrenamiento con acumulación FP32 — código en PR #34 (draft); falta validación física, estabilidad y paridad en RTX 4060.
4. Checkpoint transaccional y recuperación ante fallos.
5. Optimizador 8-bit/offload solo si las mediciones demuestran necesidad.
6. Diseño compatible con paralelismo de datos/modelo y múltiples GPU, sin introducir ahora complejidad distribuida sin pruebas.

La RTX 4060 Laptop de 8 GB sirve para desarrollar y validar componentes pequeños. No permite afirmar que el proyecto pueda entrenar modelos de frontera a escala por sí solo. Esa aspiración exige además cómputo, datos, evaluación y recursos distribuidos.

## 6. Criterios de aceptación arquitectónica

Una modificación estructural solo se acepta si cumple todos los puntos aplicables:

- [ ] Mantiene el motor de entrenamiento propio; no delega en Python/PyTorch/Transformers.
- [ ] No rompe los contratos CPU/CUDA ni los formatos/checkpoints existentes sin migración versionada.
- [ ] Aísla los formatos externos en adaptadores.
- [ ] Declara con precisión qué arquitectura, tokenizer, dtype y variantes soporta.
- [ ] Rechaza entradas incompatibles en vez de convertirlas silenciosamente.
- [ ] Conserva procedencia, licencia, checksum, versión y splits de los datos.
- [ ] Permite lectura incremental cuando el tamaño del dataset lo requiere.
- [ ] Incluye fixtures pequeños, pruebas negativas y pruebas de reproducibilidad.
- [ ] Aporta benchmarks antes/después si afirma una mejora de rendimiento o memoria.
- [ ] Actualiza documentación de capacidades reales, limitaciones y comandos.
- [ ] No duplica módulos ni introduce dependencias sin justificación documentada.

## 7. Secuencia de trabajo y relación con GitHub

| Orden | Seguimiento | Entregable |
|---|---|---|
| 1 | Issue #20 | **Completada** — auditoría AS-IS documentada |
| 2 | Issue #26 | **Completada** — fingerprints SHA-256 y TrainingState v4 |
| 3 | Issue #22 | **Completada** — TinyStories con splits oficiales independientes y métricas repetidas |
| 4 | Issue #21 | **Completada** — contrato mínimo de datasets aprobado |
| 5 | Issue #27 / PR #28–#31 | **Completada y fusionada** — JSONL compartido por `gpt_train` y `tokenizer_train`, claves duplicadas rechazadas y muestreo BPE de flujo |
| 6 | PR #19 | Snapshot de memoria implementado; falta correlacionar mediciones RAM/VRAM con `nvidia-smi` y desglosar picos por fase |
| 7 | PR #32 | **Integrado** — cache de handles `CUfunction` por módulo; pendiente medir impacto en host y GPU |
| 8 | PR #33 | Draft — atención shared-memory causal/KV; pendiente paridad física y benchmark |
| 9 | PR #34 | Draft — GEMM/backward BF16 y refresco tras AdamW; pendiente validación física |
| 10 | Trabajo posterior | Adaptadores de modelos/pesos y embeddings por perfiles concretos |


Esta secuencia no autoriza a fusionar la PR #19 ni a marcar issues como completadas antes de que sus criterios se verifiquen. Los cambios de código se harán en la rama de trabajo, tras revisar el HEAD y los diffs actuales, y con pruebas registradas.

## 8. Estado verificado y asuntos pendientes

En la revisión del 30-11-2026, PR #19 sigue abierta y en borrador. PR #28, #29 y #31 están integradas en `feature/cuda-training-state`; issue #27 está cerrada. BF16 de inferencia está implementado; BF16 de entrenamiento, AdamW 8-bit y offload siguen pendientes. El checkpoint es transaccional: modelo, AdamW y estado del DataLoader se publican juntos en `<modelo>.ckpt`, y los ficheros separados son espejos de compatibilidad. `TrainingState` v4 incorpora fingerprints SHA-256 para el loader en memoria; los estados legacy v1-v3 se leen pero reinician el muestreo. Issue #26 cerrada tras CI verde. La rama declara divergencia respecto a `main`; no debe sincronizarse a ciegas.

La auditoría de la issue #20 identificó que el loader en memoria materializa corpus/tokens, el BPE propio no es un motor de embeddings semánticos y no se encontró un importador general de pesos externos. La ruta streaming reduce la memoria del corpus mediante cachés por bloques. En CUDA se añadió un snapshot de memoria global/contextual, pero falta contrastarlo con una ejecución física y perfilar picos por fase.

El experimento de TinyStories se repitió el 29-11-2026 con los splits oficiales separados: BPE aprendido de una muestra determinista de `train`, GPT entrenado solo con `train` y evaluación solo con `validation`. Las métricas corregidas (validación 2,8417 y perplejidad 17,14 en el paso 5000) están en `docs/DATASET-TINYSTORIES.md`; las cifras antiguas siguen marcadas como no comparables porque usaban parte de validation para entrenar. Issue #22 queda cerrada tras revisar origen, revisión, licencia, hashes, comandos y resultados.

## 9. Documentos relacionados

- [README](../README.md)
- [Arquitectura CUDA](CUDA-ARCHITECTURE.md)
- [Entrenamiento CUDA](CUDA-TRAINING.md)
- [Benchmarks](BENCHMARKS.md)
- [Precisión mixta](MIXED-PRECISION.md)
- [Experimento TinyStories](DATASET-TINYSTORIES.md)
- [Contrato de datasets e importación](DATASET-CONTRACT.md)
- [Issue #20: auditoría](https://github.com/aratan/MyGPT/issues/20)
- [Issue #21: contrato de datasets](https://github.com/aratan/MyGPT/issues/21)
- [Issue #22: splits TinyStories](https://github.com/aratan/MyGPT/issues/22)
- [PR #19: backend CUDA](https://github.com/aratan/MyGPT/pull/19)
