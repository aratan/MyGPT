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
| BF16 | Implementado solo para proyecciones lineales de inferencia CUDA; entrenamiento BF16 no implementado. |
| FP16 | **No implementado**. |
| AdamW 8-bit | **No implementado**. |
| Offload del optimizador a RAM | **No implementado**. `CudaOptimizerState` mantiene los momentos en VRAM; existen export/import para checkpoints, no para cada paso. |

## Auditoría de contabilidad de VRAM

La contabilidad de `ActivationTape` mide únicamente los payloads FP32 que la
cinta conserva: bytes vivos, pico y bytes liberados. No representa por sí sola
el consumo total del proceso CUDA.

Se ha añadido `CudaContext::memory_snapshot()` y el backend expone la misma
consulta. El snapshot registra:
- memoria libre/total del dispositivo mediante `cuMemGetInfo_v2` (global al
  dispositivo; puede incluir otros procesos);
- bytes activos de buffers creados por ese contexto;
- bytes retenidos en el pool de reutilización;
- pico de bytes activos desde la creación del contexto.

`gpt_train --device cuda` imprime snapshots al inicio (después de cargar
modelo/AdamW) y al final. Los contadores activos incluyen pesos, gradientes,
momentos, activaciones, KV cache y workspaces siempre que estén respaldados por
`CudaBuffer`/`CudaBf16Buffer`. No desglosan cada categoría ni capturan
memoria externa al allocator, módulos, driver o reservas internas de CUDA.
Tampoco son un perfil por fase ni sustituyen una medición de VRAM pico con
`nvidia-smi`.

Al soltar un `CudaBuffer`, el allocator puede reciclar su bloque en el pool del
contexto. El pool conserva hasta 256 MiB de bloques libres por contexto para
reutilización. Por eso los bytes activos pueden bajar sin que la VRAM global
libre aumente en la misma cantidad: la memoria pasa al pool, no necesariamente
al driver.

La KV cache CUDA usa K y V FP32 por capa. Su coste aproximado es:

```text
bytes = 2 × capas × batch × contexto_cache × embedding_dim × 4
```

Por ejemplo, 6 capas, batch 1, contexto 256 y dimensión 256 consumen unos
24 MiB. El tamaño crece linealmente con batch, contexto y dimensión; en
generación con ventanas largas puede ser un componente relevante del presupuesto.

El modo BF16 actual es de inferencia y mantiene pesos maestros FP32 además de
las copias BF16 de las matrices proyectadas. No debe contarse como una técnica
de ahorro de VRAM para entrenamiento.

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

## Por qué no se añade BF16 de entrenamiento ni AdamW 8-bit en este cambio

- BF16 de entrenamiento exige ampliar la ruta actual de inferencia BF16 a
  backward, gradientes y actualización de pesos maestros FP32, con acumulación
  FP32 y validación numérica. No basta con activar `--dtype bf16`.
- AdamW 8-bit requiere cuantización/descuantización de momentos y cuidado con la
  estabilidad; no hay aún una ruta FP32 validada de referencia para compararlo.
- El offload real necesita que el paso de AdamW ocurra en host sobre pesos
  maestros, o transferir momentos en cada paso; lo primero cambia la propiedad
  residente del entrenamiento y lo segundo es más lento que entrenar en CPU.

Añadir un `TrainingMemoryConfig` con `use_bf16 = true` sin kernels BF16 daría
una falsa sensación de soporte. Prefiero dejar estas tres piezas como trabajo
explícito y mantener la corrección FP32.

## Orden recomendado para un 1B real

1. BF16 de entrenamiento con pesos maestros FP32, acumulación FP32 y validación numérica contra FP32.
2. Gradient checkpointing por capas (ya hay base para el bucle).
3. AdamW 8-bit validado contra FP32 en un modelo pequeño.
4. Offload de momentos a RAM con *pinning* y solapamiento de transferencias.
5. Sólo entonces plantear 1B; antes, medir tokens/s y VRAM pico por paso.
