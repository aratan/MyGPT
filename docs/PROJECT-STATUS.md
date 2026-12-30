# MyGPT — estado del proyecto

**Fecha de revisión:** 2026-12-30  
**Rama estable:** `main`  
**Versión declarada en Cargo.toml:** `0.1.15`  
**Estado:** funcional para entrenamiento e inferencia CPU; entrenamiento e inferencia CUDA FP32 disponibles para MHA + GELU + AdamW.

## Resumen ejecutivo

MyGPT ya es una aplicación funcional, no solo una prueba de concepto. El repositorio contiene un motor GPT propio en Rust, tokenizador BPE, entrenamiento, evaluación, checkpoints transaccionales y reanudables, inferencia, CLI y documentación operativa.

La arquitectura CPU actual para modelos nuevos es GQA/MQA + SwiGLU. Los checkpoints y modelos legacy MHA + GELU siguen siendo compatibles. MuonAdamW está disponible como optimizador híbrido opcional; AdamW continúa siendo la ruta predeterminada.

## Funcionalidad integrada en main

- [x] Entrenamiento GPT e inferencia CPU.
- [x] Tokenizador BPE byte-level y formato binario versionado.
- [x] Importación de corpus UTF-8 y JSONL con selección de campo mediante JSON Pointer.
- [x] Pipeline de datos en memoria y streaming, cachés tokenizadas e identidad del dataset.
- [x] Checkpoints transaccionales con modelo, optimizador y estado del loader; publicación atómica y checksums.
- [x] Reanudación y compatibilidad con checkpoints legacy.
- [x] CLI: `synth_data`, `tokenizer_train`, `gpt_train` y `gpt_chat`.
- [x] Arquitectura CPU GQA/MQA + SwiGLU para modelos nuevos.
- [x] Compatibilidad con MHA + GELU para checkpoints legacy y selección explícita.
- [x] MuonAdamW híbrido opcional y AdamW.
- [x] Topología recurrente Prelude/Core/Coda y Test-Time Compute.
- [x] KV cache, sampling, evaluación y herramientas de interpretabilidad.
- [x] Backend CUDA FP32 para MHA + GELU + AdamW, con entrenamiento e inferencia residentes en GPU.
- [x] Inferencia CUDA BF16 para proyecciones lineales, con pesos maestros y acumulación FP32.
- [x] CI y generación automatizada de releases Linux x86_64.

## Límites que deben mantenerse explícitos

- **CUDA GQA/MQA + SwiGLU y Muon:** no están integrados en CUDA. La PR #41 se cerró sin fusionar porque solo contenía kernels auxiliares; la rama se conserva, pero no constituye un port funcional. El trabajo restante se mantiene en [issue #39](https://github.com/aratan/MyGPT/issues/39). El código debe rechazar estas combinaciones, sin fallback silencioso.
- **Aceptación RTX 4060 de la arquitectura más reciente:** permanece en [issue #2](https://github.com/aratan/MyGPT/issues/2). La validación CUDA histórica de la ruta anterior no sustituye la aceptación de la arquitectura nueva.
- **BF16:** disponible para determinadas proyecciones de inferencia CUDA; el entrenamiento continúa en FP32.
- **AdamW 8-bit, offload del optimizador y FP16 de entrenamiento:** no están implementados.
- **Ctrl+C:** el entrenamiento no captura la interrupción para guardar automáticamente; configurar `--save-every`.

## Documentación de referencia

| Tema | Documento |
|---|---|
| Arquitectura real | [ARCHITECTURE-AS-IS.md](ARCHITECTURE-AS-IS.md) |
| Decisiones estructurales | [ARCHITECTURE-DECISIONS.md](ARCHITECTURE-DECISIONS.md) |
| Atención GQA/MQA y SwiGLU | [ATTENTION-ARCHITECTURE-STATUS.md](ATTENTION-ARCHITECTURE-STATUS.md) |
| Entrenamiento CUDA | [CUDA-TRAINING.md](CUDA-TRAINING.md) |
| Validación CUDA física | [CUDA_VALIDATION.md](CUDA_VALIDATION.md) |
| Presupuesto de memoria 8 GB | [MEMORY-8GB.md](MEMORY-8GB.md) |
| Pipeline streaming | [STREAMING-DATA-PIPELINE.md](STREAMING-DATA-PIPELINE.md) |
| Monitor de entrenamiento | [TRAINING-MONITOR.md](TRAINING-MONITOR.md) |
| Test-Time Compute | [TEST_TIME_COMPUTE.md](TEST_TIME_COMPUTE.md) |

## Comprobaciones recomendadas

En Linux con Rust estable:

```bash
cargo fmt --all -- --check
cargo clippy --all-targets --all-features --locked
cargo test --all-targets --all-features --locked -- --test-threads=1
cargo build --release --all-features --locked
```

Para validar CUDA se necesita una GPU NVIDIA y ejecutar las pruebas con el dispositivo disponible. Una CI sin GPU solo acredita compilación y tests que realmente se hayan ejecutado en ese runner.

## Criterio de estado

El producto base se considera funcional para entrenamiento e inferencia CPU y para la ruta CUDA ya integrada. Las capacidades aún en desarrollo se identifican por separado; no bloquean el uso de las rutas funcionales ni justifican describir todo el proyecto como experimental.
