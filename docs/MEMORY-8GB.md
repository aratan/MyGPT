# Entrenar modelos grandes en 8 GB: qué tiene MyGPT y qué falta

Este documento separa lo implementado de lo que sería necesario para entrenar
un modelo de ~1B en una RTX 4060 de 8 GB. No se presenta como soportado algo que
el motor todavía no hace.

**BF16 de entrenamiento:** la implementación está en PR #34 (draft), fuera de la rama de integración. Mantiene maestros/momentos FP32 y copias BF16 para proyecciones; aumenta VRAM y requiere medir estabilidad, paridad, tokens/s y pico de memoria en RTX 4060 antes de integrar.

## Estado actual del motor

| Técnica | Estado |
|---|---|
| Gradient accumulation | Implementado (`--grad-accum`). |
| Gradient checkpointing CPU | La ruta recurrente guarda solo la entrada de cada bloque; `transformer_block_backward` recomputa el forward del bloque. |
| Gradient checkpointing CUDA | Implementado para `cycles > 1`: se retiene la entrada de cada bloque/ciclo y se recomputa con una cinta por bloque durante el backward. |
| KV cache | Implementado en CPU/CUDA para inferencia. |
| BF16 | Implementación mixta en PR #34 (draft), fuera de la integración: GEMM BF16, acumulación FP32 y maestros/gradientes/AdamW FP32; validación física pendiente. |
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

El modo BF16 mixto de PR #34 mantiene pesos maestros, gradientes y momentos
AdamW FP32, además de copias BF16 de las matrices proyectadas. Las activaciones,
la cinta y la KV cache siguen en FP32. Por tanto, las copias BF16 añaden
aproximadamente un 50% del tamaño de las matrices proyectadas y no reducen el
consumo de VRAM en esta implementación. El beneficio esperado es cómputo Tensor
Core, aún sin benchmark físico de entrenamiento.

### Medición real (RTX 4060 Laptop, 8 GiB)

Las cifras de esta sección se midieron sobre la GPU física, no en CI. Método: se
muestrea `nvidia-smi --query-compute-apps=pid,used_memory` filtrando el PID de
`gpt_train` cada 50–100 ms. Es importante filtrar por PID: la VRAM total del
dispositivo incluye el escritorio y navegadores (en esta máquina, 500–950 MiB
variables), así que restar una línea base tomada antes del proceso produce
deltas falsos de cientos de MiB.

Configuración: `--embedding-dim 256 --num-layers 4 --num-heads 4
--mlp-hidden-dim 1024 --context-length 128`, vocabulario 512, FP32, binario
`--release --features cuda`, 3 445 248 parámetros (13,1 MiB de pesos).

| Batch | Pico del proceso |
|---|---|
| 1 | 174 MiB |
| 8 | 268 MiB |
| 16 | 376 MiB |
| 32 | 590 MiB |
| 64 | 1018 MiB |

La serie se ajusta a `≈ 161 MiB + 13,4 MiB × batch`. El término fijo incluye
contexto CUDA, módulos, handles de cuBLAS, el pool y los 52,5 MiB de estado del
modelo (pesos + gradientes + dos momentos AdamW). El término variable son
activaciones y gradientes intermedios: a esta escala **el pico lo dominan las
activaciones, no los pesos** (13,1 MiB de pesos frente a ~107 MiB de
activaciones con batch 8).

Observaciones verificadas en ejecuciones de 200 pasos:

- No hay crecimiento sostenido. El pico sube de 268 a 312 MiB durante los
  primeros pasos (el pool incorpora tamaños nuevos) y se queda plano: mismo
  pico inicial y final en las tres configuraciones medidas.
- `--eval-every` no sube el pico: validación usa las mismas formas que el
  entrenamiento y reutiliza los bloques del pool (312 MiB con y sin evaluación).
- `--save-every` tampoco sube el pico: la exportación del checkpoint ocurre en
  host y los buffers del dispositivo no se duplican.
- `--train-ttc-cycles 2` mantiene el mismo pico que un ciclo (268 MiB), lo que
  confirma que el gradient checkpointing de la ruta recurrente evita retener dos
  cintas de activaciones.
- La ruta de **rollback** sí duplicaba estado: al restaurar, el trainer nuevo se
  construía antes de liberar el viejo, de modo que ambos conjuntos de pesos,
  gradientes y momentos coexistían. Medido en la misma ejecución con 3 rollbacks:
  424 MiB antes, 312 MiB después de soltar el trainer anterior antes de
  reconstruirlo. La trayectoria de entrenamiento no cambia.

## Copias host-device por paso

En el bucle de entrenamiento solo se transfieren identificadores, máscaras y
escalares; los pesos nunca se mueven durante un paso.

| Momento | Dirección | Bytes por llamada |
|---|---|---|
| `embedding_lookup` (IDs como f32) | H2D | `4 × batch × seq` |
| Máscara subida como f32 | H2D | `4 × batch × seq` |
| `targets` de cross-entropy como f32 | H2D | `4 × batch × seq` |
| Pérdida (escalar) | D2H | 4 |
| Norma global de gradientes | D2H | 4 |
| Checkpoint (`serialized`) | D2H | pesos + momentos (≈ 39,4 MiB aquí) |

Con batch 8 y secuencia 128 eso son ~12 KiB de subida por microbatch y 4 bytes
de bajada. El ancho de banda es irrelevante (≈ 0,06 KiB por token a ~5 000
tokens/s). Lo que cuesta no son los bytes sino la **sincronización** implícita en
cada D2H: una por microbatch para la pérdida y otra por paso para la norma. Con
`--grad-accum G` se realizan `G` descargas de pérdida por paso en lugar de una;
sería evitable acumular la pérdida en VRAM y descargarla una sola vez, pero la
medición no separa ese coste del coste por microbatch (lanzamientos y menor
ocupación), así que no se ha cambiado.

## Defecto de rendimiento detectado en la atención

`causal_attention_f32` recalcula el producto `q·k` tres veces por par
consulta/clave y, en la fase de salida, itera `head_dim` dentro de otro bucle de
`head_dim`. El coste por consulta es `O(seq · head_dim²)` en lugar de
`O(seq · head_dim)`: con `emb = heads × head_dim` fijo, el trabajo crece como
`emb² / heads`, así que **menos cabezas resulta más lento**.

Medido con 1 capa, batch 1, `emb 256` (dos repeticiones, s/paso):

| Cabezas | head_dim | s/paso |
|---|---|---|
| 1 | 256 | 0,419 / 0,422 |
| 4 | 64 | 0,0433 / 0,0430 |
| 8 | 32 | 0,0138 / 0,0139 |

El tiempo también es plano respecto al batch (b1–b8 rinden ~0,17 s/paso en
4 capas) y crece de forma lineal con el número de capas (0,043 s por capa y
paso), ambos síntomas de coste por lanzamiento más que por datos. Además,
`CudaKernelModule::function` llamaba a `cuModuleGetFunction` en cada
lanzamiento. La rama de integración ya cachea `CUfunction` por módulo para eliminar esas
búsquedas repetidas; su impacto en tiempo de host aún no se ha medido en la
RTX 4060.

No se ha modificado el kernel en esta auditoría: reescribirlo con softmax en
una pasada reduce el trabajo por score de `O(head_dim²)` a `O(head_dim)` a
igualdad numérica pendiente de validar, y exige ejecutar la paridad CPU/CUDA en
GPU antes de darlo por bueno. Como mitigación inmediata, con el mismo número de
parámetros, subir de 4 a 8 cabezas es ~3× más rápido en esta medición.

## Presupuesto de memoria de un 1B

Para 1.15B parámetros:

- Pesos FP32: `1.15e9 × 4 B ≈ 4.6 GB`.
- Gradientes FP32: otros `4.6 GB`.
- AdamW FP32 (media + varianza): `9.2 GB`.
- Activaciones: dependen de `T × L × batch × seq × hidden`; el bucle recurrente
  las multiplica por `T`.

Solo pesos + gradientes + AdamW FP32 superan los 18 GB. La ruta BF16 mixta de
PR #34 no resuelve ese límite: conserva maestros y gradientes FP32 y añade
copias BF16 de las matrices proyectadas. Para un modelo de 1B harían falta
reducción real del almacenamiento de pesos/gradientes, AdamW 8-bit validado,
offload de estados y checkpointing; incluso entonces, con 8 GB el margen para
activaciones sería pequeño y exigiría batch 1 y secuencias cortas.

## Qué reduce el checkpointing implementado

En CUDA, antes se retenía una `ActivationTape` completa por ciclo. Ahora, para
más de un ciclo:

- Se guardan las entradas de cada bloque y ciclo: `O(T × L × B × S × d)`.
- Durante el backward se recomputa el forward de cada bloque y se usa una cinta
  temporal: `O(activaciones de un bloque)`.
- Coste: un forward extra por bloque (aproximadamente 2× cómputo en el backward
  recurrente).

Esto no reduce pesos, gradientes ni estados del optimizador; solo activaciones.

## Qué falta para validar BF16 y entrenar en 8 GB

- La ruta de entrenamiento BF16 está implementada en PR #34 (draft): GEMM
  BF16, acumulación FP32, maestros/gradientes/momentos FP32 y refresco de copias
  tras AdamW. Todavía no está integrada en `feature/cuda-training-state`.
- Faltan pruebas físicas en RTX 4060: estabilidad durante varios cientos/miles
  de pasos, paridad de pérdida/gradientes, tokens/s, pico VRAM y comparación con
  FP32. Los tests condicionales de CI no sustituyen esa ejecución.
- Esta ruta no es una optimización de memoria: mantiene activaciones y estados
  FP32 y añade copias BF16. No debe usarse como argumento para afirmar que un
  modelo de 1B cabe en 8 GB.
- AdamW 8-bit requiere cuantización/descuantización de momentos y comparación de
  estabilidad contra la referencia FP32; no está implementado.
- El offload real necesita que AdamW opere en host sobre pesos maestros o
  transferir momentos por paso; no está implementado y debe medirse frente al
  coste de transferencias.

No añadir un `TrainingMemoryConfig` que prometa ahorro de memoria sin medirlo.
Mantener explícitos el dtype de los maestros, activaciones, gradientes y estados
del optimizador.

## Orden recomendado para un 1B real

1. Validación física de la ruta BF16 mixta de PR #34: estabilidad, paridad, tokens/s y VRAM pico en RTX 4060.
2. Gradient checkpointing por capas (ya hay base para el bucle).
3. AdamW 8-bit validado contra FP32 en un modelo pequeño.
4. Offload de momentos a RAM con *pinning* y solapamiento de transferencias.
5. Sólo entonces plantear 1B; antes, medir tokens/s y VRAM pico por paso.
