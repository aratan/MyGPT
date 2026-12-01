# MyGPT — estado del proyecto

**Fecha de revisión:** 2026-12-01  
**Rama de integración:** `feature/cuda-training-state`  
**PR principal:** [#19](https://github.com/aratan/MyGPT/pull/19)  
**Issue de aceptación GPU:** [#2](https://github.com/aratan/MyGPT/issues/2)

Este documento es la referencia única del estado de cierre. No usar descripciones antiguas de PRs o ramas como estado actual.

## Estado ejecutivo

**MVP funcional: en cierre, no terminado.** El flujo completo de tokenizer, entrenamiento CPU, checkpoint, reanudación e inferencia tiene cobertura de extremo a extremo en CI. El backend CUDA FP32 está implementado en la rama de integración; falta cerrar revisión, pruebas de robustez de checkpoint e integración controlada en `main`. La prueba física final en RTX 4060 se reserva para el último hito.

## Integrado en la rama principal de trabajo

- [x] GPT propio en Rust: entrenamiento e inferencia CPU.
- [x] Backend CUDA FP32: forward/backward, atención, MLP, loss y AdamW residente.
- [x] CLI `tokenizer_train`, `gpt_train` y `gpt_chat`, con selección CPU/CUDA.
- [x] Tokenizer BPE propio.
- [x] Texto UTF-8 y JSONL en `gpt_train` y `tokenizer_train`.
- [x] Loader en memoria y streaming, caché tokenizada, fingerprints y estado reanudable.
- [x] Checkpoint bundle con modelo, AdamW y estado del loader, checksums y publicación atómica; espejos legacy compatibles.
- [x] PR #36 integrada: `--resume` acepta ruta del modelo o del bundle.
- [x] Test CLI real en CPU: tokenizer → train → bundle → borrar espejos → resume desde bundle → inferencia con `gpt_chat`.
- [x] Documentación de arquitectura, contrato JSONL y estado del proyecto actualizados.

## Evidencia CI

| Ejecución | Commit | Resultado |
|---|---|---|
| #266 | `91c1c937d707adedb7d3a3ec905227735eedef04` | Verde: formato, Clippy, tests, release |
| #267 | `79e8b6d0cae4139e845692eeeb84a20f6dec4380` | Verde: incluye resume desde bundle e inferencia CPU |
| #268 | `f6a6fce4d70b71531852a1afad5d63050d42e68b` | Verde: validación documental completa |
| #272 | `ae76be4d767378874bc591ccac7714dc0fd54c5f` | Verde: checksum en lectura desde disco, conservación de generación previa ante aborto de escritura, Clippy y release |

La CI host no demuestra por sí sola el funcionamiento físico de CUDA.

## Pendiente obligatorio antes de integrar en main

- [~] Robustez parcial del checkpoint: CI #272 valida checksum al leer desde disco y que abortar una escritura temporal antes del rename conserva el fichero anterior y limpia el temporal. Falta prueba de fallo real de I/O y reproducción del artefacto FP32 afectado.
- [ ] Revisar compatibilidad de formatos, mensajes de error y documentación de instalación/uso.
- [ ] Revisión final de los 60 ficheros modificados en la PR #19; resolver defectos reales, no reformatear masivamente archivos ajenos.
- [ ] Confirmar que el merge no reintroduce el prototipo CUDA antiguo y que la CI queda verde sobre el resultado integrado.
- [ ] Integrar en `main` tras revisión controlada.

### Limitación conocida de reanudación

El bundle conserva modelo, estado AdamW y estado del DataLoader, pero `TrainingState` todavía no persiste `context_length` ni `batch_size`. Si se entrenó con valores no predeterminados, deben repetirse en `--resume`. La prueba de CI lo hace explícitamente. Decidir si se amplía el formato de estado a v5 o si se mantiene esta limitación documentada para el MVP; no cambiar el formato sin tests de compatibilidad v1-v4.

## Divergencia de ramas: identificada, no resuelta por rebase

Comparación actual de `main` con `feature/cuda-training-state`:

- Rama feature: **151 commits por delante y 2 por detrás**.
- Merge base: `cfacd9fae2c68f55ff27a0905a356af85929c2ad`.
- Commit `9691b951391d54aa48a305db6cae8736936212d8`: añadió un prototipo `CudaTrainingState` que solo almacenaba layout y copias host/GPU.
- Commit `d3f67054ab508c4d39683476c7beafb15fc6ec66`: retiró ese prototipo de `main` para mantener CUDA en la rama feature.
- La rama actual contiene una implementación posterior en `src/cuda/training.rs`, integrada con `CudaGPT` y `CudaOptimizerState`.

Estos dos commits están identificados como trabajo antiguo sustituido. No cherry-pickearlos ni hacer rebase automático. La integración final debe revisar el diff completo y preservar la implementación actual.

## Aplazado — no forma parte del MVP FP32

- PR #33 (atención CUDA optimizada): cerrada como aplazada; rama `perf/cuda-attention-shared-softmax` conservada.
- PR #34 (entrenamiento BF16): cerrada como aplazada; rama `feat/cuda-bf16-training-final` conservada.
- AdamW 8-bit, offload, FP16 y multimodal: fuera de alcance.
- Reabrir #33/#34 solo después de la validación GPU y si aportan una mejora demostrada.

## Última fase: aceptación RTX 4060

La issue #2 contiene el checklist físico: entrenamiento FP32, ausencia de fallback silencioso, paridad CPU/CUDA, reanudación, inferencia, memoria contrastada con `nvidia-smi`, rendimiento y repetición reproducible. Cerrar la issue únicamente con evidencia/logs sobre el SHA final integrado en `main`.

## Regla de control

- Una sola PR de integración abierta: #19.
- Una sola issue de aceptación final GPU: #2.
- Las mejoras experimentales aplazadas permanecen cerradas, con sus ramas conservadas.
- No abrir nuevas líneas de trabajo ni declarar el proyecto terminado hasta cerrar los pendientes obligatorios.
