# MyGPT — estado del proyecto

**Fecha de revisión:** 2026-12-06  
**Rama de integración:** `feature/cuda-training-state`  
**PR principal:** [#19](https://github.com/aratan/MyGPT/pull/19)  
**Única aceptación pendiente:** [issue #2 — CUDA en RTX 4060](https://github.com/aratan/MyGPT/issues/2)

## Estado ejecutivo

**Implementación y CI: completadas. Integración en `main`: pendiente. Validación física CUDA local: último paso.**

El motor Rust, los flujos CPU/CUDA FP32, las herramientas CLI, los datasets, el loader, los checkpoints reanudables y la documentación funcional están implementados. No quedan tareas de desarrollo funcional abiertas para el MVP. La CI #275 pasó en el commit `df8caa6f98a6e4c33bdc6422ca0386a17ad79ee1`: formato, Clippy, tests y compilación release.

La revisión final de infraestructura detectó que el workflow de publicación compilaba los binarios sin activar la feature `cuda`. Se ha corregido en esta rama: la publicación compila con `--features cuda`, y la fase previa de versionado valida `cargo check` y tests con todas las features. El backend usa carga dinámica de CUDA Driver API, NVRTC y cuBLAS; no necesita CUDA Toolkit para compilar, pero sí un driver NVIDIA compatible al ejecutarse.

## Implementado

- [x] GPT propio en Rust: entrenamiento e inferencia CPU.
- [x] Backend CUDA FP32: forward/backward, atención, MLP, loss y AdamW residente.
- [x] CLI `tokenizer_train`, `gpt_train` y `gpt_chat`, con selección explícita CPU/CUDA y sin fallback silencioso cuando se solicita CUDA.
- [x] Tokenizer BPE propio.
- [x] Texto UTF-8 y JSONL en entrenamiento/tokenización.
- [x] Loader en memoria y streaming, caché tokenizada, fingerprints y estado reanudable.
- [x] Checkpoint bundle transaccional con modelo, AdamW y estado del loader; checksums y publicación atómica.
- [x] Espejos legacy compatibles y reanudación desde ruta del modelo o bundle.
- [x] Flujo end-to-end CPU: tokenizer → entrenamiento → bundle → reanudación → inferencia.
- [x] Pruebas de robustez de checkpoint, incluida la conservación de la generación anterior ante un fallo real al publicar mediante rename.
- [x] Documentación de arquitectura, contrato JSONL, entrenamiento CUDA y estado.
- [x] CI host: formato, Clippy, tests y compilación release.
- [x] Infraestructura de release: versionado automático, changelog, tag, binarios Linux x86_64 y checksums SHA-256. Los binarios publicados se compilan con soporte CUDA habilitado.

## Evidencia CI

| Ejecución | Commit | Resultado |
|---|---|---|
| #272 | `ae76be4d767378874bc591ccac7714dc0fd54c5f` | Verde: Clippy, tests y release |
| #275 | `df8caa6f98a6e4c33bdc6422ca0386a17ad79ee1` | Verde: formato, Clippy, tests y compilación release |

La CI host comprueba que el código CUDA compila, pero no sustituye la ejecución física sobre una GPU NVIDIA.

## Integración

La PR #19 integra la rama `feature/cuda-training-state` en `main`. La divergencia histórica de dos commits de `main` está identificada: corresponden a un prototipo CUDA antiguo, sustituido por la implementación actual. No deben cherry-pickearse ni reintroducirse mediante rebase. La comparación vigente y la estrategia de integración se verifican en la PR; no hay una segunda línea de desarrollo pendiente.

## Restricciones conocidas, no bloqueantes del MVP

- Al reanudar entrenamientos configurados con valores no predeterminados de `context_length` o `batch_size`, deben repetirse esos argumentos en la CLI. El formato actual y su comportamiento están documentados y cubiertos por las pruebas existentes; no se amplía el formato de checkpoint como parte del cierre actual.
- Los binarios automáticos de release están orientados a Linux x86_64. CUDA requiere un driver NVIDIA disponible en el equipo de ejecución.
- Atención CUDA optimizada (PR #33), BF16 de entrenamiento (PR #34), AdamW 8-bit, offload, FP16 de entrenamiento y multimodal permanecen fuera del MVP; no reabrirlos antes de completar la aceptación física.

## Último paso: aceptación física en RTX 4060

La issue #2 contiene el checklist y debe ser la única tarea abierta después de integrar la PR #19:

- [ ] Registrar GPU, compute capability, driver, runtime CUDA y versión de compilación.
- [ ] Entrenar en CUDA FP32 y confirmar que no hay fallback silencioso a CPU.
- [ ] Comparar loss y gradientes con CPU dentro de tolerancias documentadas.
- [ ] Guardar checkpoint, interrumpir y reanudar desde el bundle sin espejos legacy.
- [ ] Ejecutar inferencia CUDA y contrastar con CPU.
- [ ] Registrar VRAM/RAM, rendimiento y latencias; contrastar memoria con `nvidia-smi`.
- [ ] Repetir la ejecución y adjuntar logs reproducibles.
- [ ] Actualizar `docs/CUDA_VALIDATION.md` y cerrar la issue #2 solo sobre el SHA integrado en `main`.

**Regla de cierre:** no abrir nuevas tareas de desarrollo para el MVP. Primero integrar la PR #19; después ejecutar esta validación local CUDA y cerrar la issue #2.
