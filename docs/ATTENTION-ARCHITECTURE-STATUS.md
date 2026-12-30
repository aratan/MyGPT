# Estado de arquitectura de atención y optimizador

**Revisión:** 2026-12-30

## Decisión vigente

Para los modelos nuevos entrenados en CPU, la arquitectura predeterminada es **GQA/MQA + SwiGLU**. MQA se expresa como el caso límite de GQA con un único KV head. La arquitectura legacy **MHA + GELU** se conserva para checkpoints antiguos y mediante selección explícita de arquitectura.

El optimizador híbrido **MuonAdamW** está integrado en CPU como opción. AdamW sigue disponible y es la opción predeterminada.

## Matriz de compatibilidad

| Capacidad | CPU | CUDA |
|---|---|---|
| MHA + GELU (legacy) | Integrada | Ruta CUDA FP32 integrada |
| GQA/MQA + SwiGLU | Integrada | No integrado; rechazo explícito |
| AdamW | Integrado | Integrado en la ruta CUDA compatible |
| MuonAdamW híbrido | Integrado, opt-in | No integrado; rechazo explícito |
| Checkpoints legacy | Compatibles | Sujetos a la ruta de arquitectura compatible |

## CUDA: estado del port

La [PR #41](https://github.com/aratan/MyGPT/pull/41) se cerró sin fusionar. Su rama `feature/cuda-gqa-swiglu-muon` se conserva como material de trabajo: contiene kernels auxiliares de mapeo de cabezas KV y SiLU, pero no integra GQA en el forward/cached forward/backward de `CudaTransformerBlock`, no completa SwiGLU y sus gradientes, no extiende el inventario de parámetros/checkpoints y no integra MuonAdamW CUDA. El código de `main` es la única fuente de verdad sobre compatibilidad ejecutable.

Hasta que esos pasos estén completos y verificados:
- La CLI y la conversión CUDA deben rechazar explícitamente arquitecturas u optimizadores no soportados.
- No se permite fallback silencioso a MHA/GELU ni a AdamW cuando el usuario haya solicitado otra ruta.
- Los tests condicionados a GPU deben distinguirse de los tests omitidos por ausencia de dispositivo.

## Qué no debe inferirse

- GQA comparte cabezas de clave/valor entre varias cabezas query; MQA es el caso con una sola cabeza KV.
- GQA/MQA no son equivalentes a GDN/Gated DeltaNet.
- QSA no está definido en el repositorio y no debe asumirse una expansión.
- La integración CPU no demuestra automáticamente compatibilidad CUDA ni una mejora de calidad del modelo.

## Aceptación

La aceptación de la arquitectura CUDA más reciente en hardware NVIDIA está registrada en [issue #2](https://github.com/aratan/MyGPT/issues/2). Debe ejecutarse sobre una release identificable e incluir entrenamiento, paridad, checkpoint/reanudación, inferencia, memoria y logs reproducibles. La evidencia histórica de la ruta CUDA anterior se conserva en [CUDA_VALIDATION.md](CUDA_VALIDATION.md), pero no debe presentarse como aceptación de GQA/SwiGLU + Muon en CUDA.
