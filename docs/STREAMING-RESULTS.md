# Resultados del pipeline streaming (medición local)

**Fecha:** 2026-11-29
**Commit probado:** `b46966a` (rama `feature/streaming-data-loader`, rebasada sobre `d0eafcc`)
**Estado:** etapas A, B, C y D implementadas y verificadas en hardware real. La etapa D usa una muestra determinista con presupuesto de bytes, no un BPE exacto del corpus completo.

Este documento registra una ejecución concreta. No es un benchmark del dataset
completo ni una comparación de rendimiento frente al cargador en memoria.

## Entorno

| Elemento | Valor |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop, 8188 MiB, sm_89 |
| Driver | 620.73.04 |
| CPU / RAM | 24 hilos / 30 GiB |
| Rust | nightly 1.101 |
| Build | `cargo build --release --features cuda` |

## Datos

Fuente fijada: `roneneldan/TinyStories`, revisión
`5485261731eaac25dd8e5ebbc3839d0a9870b185`.

| Split | Contenido | Bytes | SHA-256 |
|---|---|---:|---|
| train | prefijo determinista de `TinyStories-train.txt` (bytes 0..67 108 864) | 67 108 864 | `1aa3e81618481ba1bd7eab1bd092232bcb3c42699f7c7ab011fe4b7488788d82` |
| validation | `TinyStories-valid.txt` completo | 19 447 282 | `94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4` |

El hash de validation coincide con el publicado en `docs/DATASET-TINYSTORIES.md`.
El hash de train corresponde al recorte usado, no al archivo oficial completo
(1,92 GB). Los corpus no se versionan en Git.

El tokenizador BPE (vocabulario 1024, 764 merges) se entrenó **solo con el
recorte de train**; validation solo se codificó para métricas. Es una decisión
explícita de la etapa D: el vocabulario no es el que produciría el train
completo.

| Métrica del tokenizador | Valor |
|---|---:|
| Tokens de train | 20 343 916 |
| Tokens de validation | 5 883 970 |
| Bytes por token (train) | 3,3002 |
| Tiempo de entrenamiento BPE | 521,5 s |
| Pico de RSS del entrenamiento BPE | 418,4 MiB |

## Construcción de caché y carga por bloques

`gpt_train --cache-dir ... --block-size 2048` construyó ambas cachés y entrenó
en la misma ejecución.

| Caché | Registros | Tamaño | Tiempo |
|---|---:|---:|---:|
| train | 158 937 | 78,21 MiB | 141,5 s |
| validation | 45 969 | 22,62 MiB | 36,3 s |

- Bloque activo: 2048 registros, ~1,01 MiB de buffer reutilizado.
- Tiempo total del proceso (construcción + 30 pasos CUDA): 179,6 s.
- **Pico de RSS del proceso completo: 523,8 MiB.**
- Cada caché lleva cabecera con fingerprints SHA-256 de fuente y tokenizador y
  checksum del payload; una caché truncada o de otra identidad se rechaza.

El pico de RSS no crece con el número de registros: lo fijan el vocabulario, la
cabecera, el bloque activo, el modelo y el optimizador. La construcción de la
caché sí es lineal en el corpus y sigue siendo CPU-bound.

## Entrenamiento CUDA

Modelo: 673 024 parámetros, `embedding-dim 128`, 4 cabezas, 2 capas,
`mlp-hidden-dim 512`, contexto 128, batch 4, lr 3e-4.

| Métrica | Valor |
|---|---:|
| Pasos | 30 |
| Tiempo de los 30 pasos (sin preparación) | 1,35 s |
| Throughput por paso | ~20 400 tokens/s |
| Loss paso 1 | 6,9370 |
| Loss paso 30 | 6,4727 |
| Validation loss inicial | 6,9412 |
| Validation loss final | 6,4666 |
| Perplexity final | 643,28 |
| Pico de VRAM (total del sistema) | 469 MiB |

El pico de VRAM incluye ~315 MiB de escritorio; el incremento atribuible al
entrenamiento es de ~154 MiB. El log confirma `Dispositivo: CUDA`; no hubo
fallback silencioso.

## Reanudación

Se reanudó desde `model.bin` con su estado v3 (`model.bin.data`) durante 10
pasos adicionales, en CUDA y con la misma caché:

- AdamW pasó del paso 30 al 40.
- La validación inicial de la reanudación fue exactamente 6,466586, igual al
  valor final de la ejecución anterior.
- Validation loss final: 6,3792 (perplexity 589,46).
- Sin advertencias de estado incompatible: se restauraron orden de bloques,
  bloque activo, cursor y RNG.

## Etapa D: BPE acotado sobre un corpus mayor

Corpus: primeros 134 217 728 bytes de `TinyStories-train.txt`
(SHA-256 `d37cd3af93083e3504803f4f836755bfafb8b32cd046165f85ad91d6bdd2a1b5`).
Presupuesto `--max-train-bytes 33554432` (32 MiB): 64 bloques de 524 288
bytes, paso 2 122 118, SHA-256 de la muestra
`619fc40e96921f969f565ef1d2b48ba033922151684cbac0e1eeeff1f61288fb`.

| Métrica | Valor |
|---|---:|
| Tiempo total | 535,3 s |
| Pico de RSS | 220,0 MiB |
| Tokens de train (contados por streaming) | 40 723 181 |
| Tokens de validation | 5 887 720 |
| Bytes por token | 3,2968 |

El corpus de 128 MiB no se materializa: solo se retienen la muestra de 32 MiB,
validation (19 MiB) y las estructuras del tokenizador. El pico de RSS baja a
220 MiB frente a los 418 MiB del BPE sobre 64 MiB completos, pese a procesar el
doble de corpus: la memoria ya no escala con el tamaño del archivo.

El conteo de tokens de train se hace con `encode_reader` y un sink; no se
guarda el vector completo de IDs. La comprobación encode/decode cubre la muestra
y validation, no el train completo.

**Nota sobre la ejecución completa:** la prueba de 128 MiB fue un paso intermedio; la ejecución completa de extremo a extremo sobre el archivo oficial de 1,92 GB (`TinyStories-train.txt`) figura más abajo.

### End-to-end con el tokenizador de muestra

El mismo corpus de 128 MiB, tokenizado con el vocabulario de 1024 aprendido de
la muestra de 32 MiB:

| Métrica | Valor |
|---|---:|
| Registros de caché (train / validation) | 318 150 / 45 998 |
| Bloque | 4096 registros (~2,02 MiB) |
| Tiempo total (caché + 5 pasos) | 355,4 s |
| Pico de RSS | 534,5 MiB |
| Throughput CUDA por paso | ~19 400 tokens/s |
| Loss (5 pasos) | 6,9399 → 6,8712 |
| Checkpoint | bundle `<model>.ckpt` |

El pico de RSS corresponde sobre todo a la construcción de la caché (tokenizador,
buffer de bloque y solapamiento de codificación), no al tamaño del corpus. El
entrenamiento usa el mismo contrato `SequenceBatch` y no toca kernels CUDA.

## Ejecución completa sobre TinyStories oficial (1,92 GB)

Corpus oficial completo de `roneneldan/TinyStories` (revisión `5485261731eaac25dd8e5ebbc3839d0a9870b185`):

- `data/tinystories-train.txt`: 1 924 281 556 bytes, SHA-256 `c5cf5e22ff13614e830afbe61a99fbcbe8bcb7dd72252b989fa1117a368d401f`.
- `data/tinystories-valid.txt`: 19 447 282 bytes, SHA-256 `94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4`.
- Tokenizador usado: vocabulario 1024 aprendido en la muestra determinista de 32 MiB (`37cf6e740e698a154a8a14cde5ebc16024149770997b540c3f3a169cc1699738`).

Comando ejecutado: `gpt_train --cache-dir ... --block-size 4096 --device cuda --steps 30 --batch-size 8 --embedding-dim 128 --num-heads 4 --num-layers 2 --mlp-hidden-dim 512 --context-length 128 --eval-every 10 --save-every 30 --log-every 5`.

| Métrica | Valor |
|---|---:|
| Caché train (`train-6503be9490b8ce78.mgptc`) | 4 568 812 registros, 584 807 830 tokens, 2248,29 MiB, 4554,7 s |
| Caché validation (`validation-b88e40cc7edb6a02.mgptc`) | 45 998 registros, 5 887 720 tokens, 22,64 MiB, 54,7 s |
| Bloque activo | 4096 registros (~2,02 MiB) |
| Tiempo total del proceso (cachés + 30 pasos CUDA) | 4611,1 s (exit 0) |
| **Pico de RSS del proceso completo** | **538,2 MiB** |
| Pasos CUDA (batch 8, contexto 128, 673 024 parámetros) | 30 pasos en 1,47 s (~40 000 tokens/s por paso, 20 884,27 tokens/s medio) |
| Loss (paso 5 → paso 30) | 6,8469 → 6,4382 |
| Validation loss (inicial → final) | 6,9457 → 6,4470 |
| Perplexity (inicial → final) | 1038,72 → 630,78 |
| Rollbacks del monitor | 0 |
| Checkpoint | bundle `<model>.ckpt` (8 121 218 bytes) |

Comparando 128 MiB (`534,5 MiB` RSS) frente a 1,92 GB (`538,2 MiB` RSS), la
memoria residente permanece prácticamente constante al multiplicar por 15 el
tamaño del corpus. La construcción inicial de la caché sí sigue siendo lineal en
el número de bytes (~0,42 MB/s en CPU single-thread), mientras que las
reanudaciones posteriores reutilizan la caché sin reconstruirla.

La misma caché se reutilizó el 2026-11-29 para el experimento corregido de 5000
pasos con splits oficiales (sin reconstruirla): ver
[DATASET-TINYSTORIES.md](DATASET-TINYSTORIES.md).

## Límites de esta medición

- El tokenizador de las pruebas de 128 MiB y 1,92 GB se aprendió sobre la
  muestra determinista de 32 MiB (`--max-train-bytes`), no sobre el train
  completo; la etapa de convergencia larga (miles de pasos) queda fuera de esta
  prueba de humo de 30 pasos.
- Solo se midió una GPU y una configuración de modelo.
- No se comparó contra el cargador en memoria con el mismo corpus; el objetivo
  de esta tanda era demostrar corrección y RAM acotada, no una mejora de
  throughput.
- El throughput por paso excluye la preparación de caché; el promedio que
  imprime el log incluye arranque y evaluación.
- `artifacts/` no se versiona; las cachés y pesos se regeneran con los comandos
  de `docs/DATASET-TINYSTORIES.md`.
