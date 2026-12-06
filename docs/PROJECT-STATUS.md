# MyGPT — estado del proyecto

**Fecha de revisión:** 2026-12-06  
**Rama estable:** `main`  
**Integración:** [PR #19 fusionada](https://github.com/aratan/MyGPT/pull/19)  
**Release:** [v0.1.14](https://github.com/aratan/MyGPT/releases/tag/v0.1.14)  
**Única tarea pendiente:** [issue #2 — aceptación CUDA en RTX 4060](https://github.com/aratan/MyGPT/issues/2)

## Estado ejecutivo

**MVP integrado y publicado. Solo falta la validación física CUDA local.**

La implementación Rust, los flujos CPU/CUDA FP32, CLI, datasets, loader, checkpoints reanudables, documentación, CI e infraestructura de publicación están integrados en `main`.

- Merge de PR #19: `463194b927dad804612cbbc9235e82de01342f61`.
- CI sobre el commit integrado: **success** (formato, Clippy, tests y compilación release).
- Release automático: **v0.1.14 publicada** con binarios Linux x86_64 y checksums SHA-256.
- El binario de release se compiló con `--features cuda`; el backend carga dinámicamente CUDA Driver API, NVRTC y cuBLAS. No necesita CUDA Toolkit para compilar, pero sí un driver NVIDIA compatible en ejecución.

## Funcionalidad completada

- [x] GPT propio en Rust: entrenamiento e inferencia CPU.
- [x] Backend CUDA FP32: forward/backward, atención, MLP, loss y AdamW residente.
- [x] CLI `tokenizer_train`, `gpt_train` y `gpt_chat`, selección CPU/CUDA y error explícito cuando CUDA no está disponible.
- [x] Tokenizer BPE propio.
- [x] Texto UTF-8 y JSONL en entrenamiento/tokenización.
- [x] Loader en memoria y streaming, caché tokenizada, fingerprints y estado reanudable.
- [x] Checkpoint bundle transaccional con modelo, AdamW y estado del loader; checksums y publicación atómica.
- [x] Compatibilidad legacy y reanudación desde ruta del modelo o bundle.
- [x] Flujo end-to-end CPU: tokenizer → entrenamiento → bundle → reanudación → inferencia.
- [x] Pruebas de robustez del checkpoint, incluida la conservación de la generación anterior ante fallo de publicación atómica.
- [x] Documentación de arquitectura, contrato JSONL, entrenamiento CUDA y estado.
- [x] CI host: formato, Clippy, tests y compilación release.
- [x] Release automático: versionado, changelog, tag, artefactos Linux x86_64 y SHA-256.

## Evidencia de integración y publicación

| Evidencia | SHA / versión | Resultado |
|---|---|---|
| CI PR #19 | `4ad129ea53482e77f0128d6db7878e0d66b3a491` | Verde: formato, Clippy, tests, release |
| Merge PR #19 | `463194b927dad804612cbbc9235e82de01342f61` | Integrado en `main` |
| CI sobre merge | `463194b927dad804612cbbc9235e82de01342f61` | Verde |
| Release | `v0.1.14` | Publicada; binario CUDA-enabled y SHA-256 |

## Restricciones conocidas, no bloqueantes

- Al reanudar entrenamientos configurados con valores no predeterminados de `context_length` o `batch_size`, deben repetirse esos argumentos en la CLI. El comportamiento está documentado y cubierto por las pruebas existentes.
- Los binarios automáticos de release están orientados a Linux x86_64. CUDA requiere un driver NVIDIA compatible en el equipo de ejecución.
- Atención CUDA optimizada (PR #33), BF16 de entrenamiento (PR #34), AdamW 8-bit, offload, FP16 de entrenamiento y multimodal permanecen fuera del MVP. No reabrirlos antes de la aceptación física.

## Único paso pendiente: aceptación física RTX 4060

La issue #2 conserva el checklist. Debe cerrarse solo con evidencia/logs sobre el SHA integrado en `main`:

- [ ] Registrar GPU, compute capability, driver, runtime CUDA y versión de compilación.
- [ ] Entrenar en CUDA FP32 y confirmar que no hay fallback silencioso a CPU.
- [ ] Comparar loss y gradientes con CPU dentro de tolerancias documentadas.
- [ ] Guardar checkpoint, interrumpir y reanudar desde el bundle sin espejos legacy.
- [ ] Ejecutar inferencia CUDA y contrastar con CPU.
- [ ] Registrar VRAM/RAM, rendimiento y latencias; contrastar memoria con `nvidia-smi`.
- [ ] Repetir la ejecución y adjuntar logs reproducibles.
- [ ] Actualizar `docs/CUDA_VALIDATION.md` y cerrar la issue #2.

**Regla de cierre:** no abrir nuevas tareas de desarrollo para el MVP. El trabajo restante es ejecutar la aceptación CUDA local y documentar sus resultados.
