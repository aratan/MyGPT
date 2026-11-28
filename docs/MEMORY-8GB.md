# Entrenar modelos grandes en 8 GB: qué tiene MyGPT y qué falta

Este documento separa lo implementado de lo que sería necesario para entrenar
un modelo de ~1B en una RTX 4060 de 8 GB. No se presenta como soportado algo que
el motor todavía no hace.

## Estado actual del motor

| Técnica | Estado |
|---|---|
| Gradient accumulation | Implementado (`--grad-accum`). |
| Gradient checkpointing CPU | La ruta recurrente guarda solo la entrada de cada bloque; `transformer_block_backward` recomputa el forward del bloque. |
| Gradient checkpointing CUDA | Implementado para `cycles > 1`: se retiene la entrada de cada bloque/ciclo y se recomputa con una cinta por bloque durante el backward. |
| KV cache | Implementado en CPU/CUDA para inferencia. |
| BF16 / FP16 | **No implementado**. Todo el backend es FP32. |
| AdamW 8-bit | **No implementado**. |
| Offload del optimizador a RAM | **No implementado**. `CudaOptimizerState` mantiene los momentos en VRAM; existen export/import para checkpoints, no para cada paso. |

## Presupuesto de memoria de un 1B

Para 1.15B parámetros:

- Pesos FP32: `1.15e9 × 4 B ≈ 4.6 GB`.
- Gradientes FP32: otros `4.6 GB`.
- AdamW FP32 (media + varianza): `9.2 GB`.
- Activaciones: dependen de `T × L × batch × seq × hidden`; el bucle recurrente
  las multiplica por `T`.

Solo pesos + gradientes + AdamW FP32 superan los 18 GB. Por eso el plan de
BF16 + AdamW 8-bit + offload es correcto: BF16 baja pesos/gradientes a ~2.3 GB
cada uno, AdamW 8-bit a ~2.3 GB, y el offload libera esos estados de la VRAM.
Aun así, con 8 GB el margen para activaciones es pequeño y hace falta
checkpointing, batch 1 y secuencias cortas.

## Qué reduce el checkpointing implementado

En CUDA, antes se retenía una `ActivationTape` completa por ciclo. Ahora, para
más de un ciclo:

- Se guardan las entradas de cada bloque y ciclo: `O(T × L × B × S × d)`.
- Durante el backward se recomputa el forward de cada bloque y se usa una cinta
  temporal: `O(activaciones de un bloque)`.
- Coste: un forward extra por bloque (aproximadamente 2× cómputo en el backward
  recurrente).

Esto no reduce pesos, gradientes ni estados del optimizador; solo activaciones.

## Por qué no se añaden BF16 ni AdamW 8-bit en este cambio

- BF16 exige kernels y llamadas cuBLAS con otro tipo en todo el backend
  (atención, LayerNorm, GELU, cross-entropy, backward, AdamW), además de pesos
  maestros FP32 y conversiones. Es un cambio de backend completo, no un flag.
- AdamW 8-bit requiere cuantización/descuantización de momentos y cuidado con la
  estabilidad; no hay aún una ruta FP32 validada de referencia para compararlo.
- El offload real necesita que el paso de AdamW ocurra en host sobre pesos
  maestros, o transferir momentos en cada paso; lo primero cambia la propiedad
  residente del entrenamiento y lo segundo es más lento que entrenar en CPU.

Añadir un `TrainingMemoryConfig` con `use_bf16 = true` sin kernels BF16 daría
una falsa sensación de soporte. Prefiero dejar estas tres piezas como trabajo
explícito y mantener la corrección FP32.

## Orden recomendado para un 1B real

1. BF16 con pesos maestros FP32 y validación numérica contra FP32.
2. Gradient checkpointing por capas (ya hay base para el bucle).
3. AdamW 8-bit validado contra FP32 en un modelo pequeño.
4. Offload de momentos a RAM con *pinning* y solapamiento de transferencias.
5. Sólo entonces plantear 1B; antes, medir tokens/s y VRAM pico por paso.
