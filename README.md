# mini GPT en Rust

[![CI](https://github.com/aratan/MyGPT/actions/workflows/ci.yml/badge.svg)](https://github.com/aratan/MyGPT/actions/workflows/ci.yml)

[![Rust](https://img.shields.io/badge/Rust-implemented-dea584?logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![CUDA](https://img.shields.io/badge/CUDA-FP32-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![NVIDIA RTX 4060](https://img.shields.io/badge/NVIDIA-RTX%204060%20target-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/geforce/graphics-cards/40-series/rtx-4060-4060ti/)

Motor GPT propio escrito desde cero en Rust, con entrenamiento, inferencia y herramientas CLI para experimentar y ejecutar modelos pequeños. Incluye la librería, cuatro
herramientas de CLI (`synth_data`, `tokenizer_train`, `gpt_train`, `gpt_chat`)
y un visor de interpretabilidad.

**Estado del proyecto: funcional.** MyGPT es una implementación propia de GPT en Rust con entrenamiento, checkpoints reanudables e inferencia por CLI. La ruta CPU incorpora GQA/MQA + SwiGLU como arquitectura predeterminada para modelos nuevos, mantiene compatibilidad con checkpoints MHA + GELU y ofrece el optimizador híbrido MuonAdamW como opción. Incluye BPE byte-level, importación de texto y JSONL, procesamiento streaming, generación de datos sintéticos, chat/completion y herramientas de interpretabilidad. La ruta CUDA FP32 de entrenamiento e inferencia está implementada para MHA + GELU, con AdamW; la inferencia también admite BF16 en proyecciones. GQA/MQA + SwiGLU y MuonAdamW están implementados en CPU, pero no están integrados en CUDA. El código rechaza esas combinaciones explícitamente: no hay conversión ni fallback silencioso. La aceptación física de la combinación más reciente en la RTX 4060 se documenta por separado en [issue #2](https://github.com/aratan/MyGPT/issues/2).

El código de aplicación y las herramientas están escritos en Rust. El backend CUDA
carga dinámicamente CUDA Driver API, NVRTC y cuBLAS, y compila kernels en runtime:
no requiere `nvcc`, `build.rs` ni CMake para compilar. El entrenamiento CUDA
mantiene pesos, activaciones, gradientes y momentos AdamW en VRAM. La inferencia
CUDA usa KV cache por capa y sampling residente en GPU; `--dtype bf16` acelera las
proyecciones lineales de inferencia con acumulación FP32, pero el entrenamiento
sigue siendo FP32. La CI host no sustituye una prueba ejecutada en GPU NVIDIA física.

---

## Arquitectura y decisiones de interoperabilidad

Consulta [docs/ARCHITECTURE-DECISIONS.md](docs/ARCHITECTURE-DECISIONS.md) para las reglas que mantienen el motor Rust/CUDA independiente de datasets, tokenizadores, pesos y modelos externos. El documento distingue capacidades implementadas de propuestas y fija criterios para aceptar cambios estructurales. El diseño de lectura incremental, cachés tokenizadas y batches por bloques está en [docs/STREAMING-DATA-PIPELINE.md](docs/STREAMING-DATA-PIPELINE.md); las etapas A-D están implementadas. BPE aprende merges de una muestra determinista con presupuesto de bytes (no del train completo), mientras que la codificación y el conteo de tokens recorren el train completo por streaming. Hay una ejecución end-to-end registrada sobre TinyStories train (1,92 GB), con límites y métricas en [resultados](docs/STREAMING-RESULTS.md).

---

## 1. Visión general

```mermaid
flowchart LR
    subgraph Datos
        C[corpus.txt<br/>texto UTF-8]
    end

    subgraph Tokenizador
        TT[tokenizer_train]
        BPE[tokenizer.bpe]
    end

    subgraph Entrenamiento
        GT[gpt_train]
        M[model.bin]
        O[model_adamw.bin]
        S[model.bin.data]
    end

    subgraph Consulta
        GC[gpt_chat]
    end

    C --> TT --> BPE
    BPE --> GT
    BPE --> GC
    GT --> M
    GT --> O
    GT --> S
    M --> GC
    S -. reanudar .-> GT
    O -. reanudar .-> GT
```

`gpt_train` guarda tres artefactos que van juntos y publica además un bundle
transaccional con su contenido:

| Archivo | Contenido |
|---|---|
| `model.bin.ckpt` | Bundle transaccional: modelo + AdamW + estado del data loader |
| `model.bin` | Pesos del modelo (`MINIGPTM`) |
| `model_adamw.bin` | Estado de AdamW (`MINIADAM`) |
| `model.bin.data` | Estado del data loader y metadatos (texto) |

Los formatos binarios son estables y se conservan byte a byte, incluido el
orden de los tensores, para que los checkpoints guardados sigan siendo
legibles entre versiones. El bundle escribe las tres secciones con un único
`rename` atómico y checksums SHA-256 por sección; la reanudación y los
rollbacks lo prefieren, mientras que los archivos separados quedan como espejo
de compatibilidad.

## 2. Arquitectura del modelo

```mermaid
flowchart TB
    T[tokens de entrada] --> E[Embedding de token<br/>+ embedding posicional]
    E --> B1[Transformer Block 1]
    B1 --> B2[Transformer Block 2]
    B2 --> BN[... N bloques]
    BN --> LN[LayerNorm final]
    LN --> OUT[Proyección de salida<br/>embedding_dim → vocab_size]
    OUT --> LOGITS[logits por token]
    LOGITS --> SM[softmax + muestreo]

    subgraph Bloque["Transformer Block — arquitectura nueva"]
        direction TB
        X[entrada] --> N1[LayerNorm]
        N1 --> A[Atención causal GQA / MQA]
        A --> R1[+ residual]
        R1 --> N2[LayerNorm]
        N2 --> MLP[SwiGLU: gate × SiLU × up → down]
        MLP --> R2[+ residual]
        R2 --> Y[salida]
    end

```

## 3. Ciclo de entrenamiento

```mermaid
sequenceDiagram
    autonumber
    participant CLI as gpt_train
    participant DL as DataLoader
    participant M as GPT
    participant BP as Backprop
    participant Optimizer as AdamW
    participant CK as Checkpoints

    CLI->>DL: next_batch()
    DL-->>CLI: inputs, targets, mask
    CLI->>M: forward(inputs)
    M-->>CLI: logits
    CLI->>CLI: cross_entropy(logits, targets, mask)
    CLI->>BP: backward()
    BP-->>M: gradientes
    CLI->>BP: clip_gradients(norma global)
    CLI->>Optimizer: step(model)
    Optimizer-->>M: pesos actualizados
    alt cada eval_every
        CLI->>M: evaluar subset de validación
    end
    alt cada save_every
        CLI->>CK: model.bin + adamw.bin + .data
    end
```

El data loader divide el corpus en entrenamiento/validación, muestrea
secuencias de `context_length` tokens y conserva su estado para que reanudar
produzca exactamente la misma secuencia de batches.

## 4. Consulta (inferencia)

```mermaid
flowchart TD
    P[prompt] --> MODE{modo}
    MODE -->|completion| RAW[tokenizar el texto tal cual]
    MODE -->|chat| TPL["plantilla de chat: user + prompt + assistant"]
    RAW --> F[forward con contexto]
    TPL --> F
    F --> L[logits del último token]
    L --> ADJ{ajustes}
    ADJ --> TEMP[temperature]
    ADJ --> TOPK[top-k]
    ADJ --> REP[repetition penalty]
    TEMP --> PICK{estrategia}
    TOPK --> PICK
    REP --> PICK
    PICK -->|greedy| ARGMAX[argmax]
    PICK -->|sampling| SAMPLE[muestreo multinomial]
    ARGMAX --> NEXT[siguiente token]
    SAMPLE --> NEXT
    NEXT --> STOP["¿fin de turno o límite?"]
    STOP -->|no| F
    STOP -->|sí| OUT[detokenizar y mostrar]
```

En modo `chat` se detiene al generar `<|eot|>`; en `completion` no se añaden
tokens especiales. `--show-top N` muestra las N predicciones más probables del
primer paso, con los logits originales o ajustados (`--show-adjusted`).

---

## 5. Requisitos

**CPU (arquitectura actual completa)**

- Rust estable reciente (`cargo`, `rustc`).

**CUDA (entrenamiento e inferencia implementados para MHA + GELU + AdamW)**

- GPU NVIDIA compatible con CUDA; objetivo de validación: RTX 4060 de 8 GB (compute capability 8.9).
- Driver NVIDIA y bibliotecas CUDA Driver API, NVRTC y cuBLAS disponibles en runtime.
- La CI estándar usa `ubuntu-latest` sin GPU garantizada: comprueba compilación, Clippy y tests host; no demuestra ejecución CUDA física. La ruta GPU no implica que todas las arquitecturas u optimizadores estén disponibles en CUDA.
- La inferencia CPU sigue disponible como referencia y fallback.
- El entrenamiento GPU mantiene pesos, activaciones, gradientes y momentos AdamW en VRAM; solo salen de la GPU el escalar de pérdida y, explícitamente, los checkpoints.
- La generación usa KV cache residente en VRAM: el prompt se procesa una vez y cada paso evalúa solo el token nuevo. El sampling se ejecuta en GPU (penalización, temperatura y top-k) y solo devuelve el ID elegido; no se descargan los logits del vocabulario.
- `gpt_chat --device cuda --dtype bf16` ejecuta las proyecciones lineales en BF16 con acumulación FP32, manteniendo los pesos maestros en FP32. El entrenamiento sigue siendo FP32 (ver [docs/MIXED-PRECISION.md](docs/MIXED-PRECISION.md)).
- `gpt_train` y `gpt_chat` aceptan `--device auto|cpu|cuda`. `auto` usa CUDA si el binario se compiló con `--features cuda` y hay dispositivo; `cuda` falla de forma explícita si no está disponible (nunca hay fallback silencioso).
- El monitor de entrenamiento (`docs/TRAINING-MONITOR.md`) detecta NaN/Inf, picos de pérdida, divergencia de validación y colapso de entropía, con rollback al último checkpoint y reducción del learning rate.

Consulta [docs/CUDA-TRAINING.md](docs/CUDA-TRAINING.md) para compilar, seleccionar dispositivo, entrenar/reanudar en GPU y ejecutar las pruebas físicas, y [docs/BENCHMARKS.md](docs/BENCHMARKS.md) para la metodología y los resultados CPU/CUDA; [docs/MIXED-PRECISION.md](docs/MIXED-PRECISION.md) detalla BF16 y sus límites.
El flujo reproducible de TinyStories con splits oficiales independientes está documentado en [docs/DATASET-TINYSTORIES.md](docs/DATASET-TINYSTORIES.md): el experimento corregido de 5000 pasos obtuvo validación 2,8417 (perplejidad 17,14) en el paso 5000; las métricas antiguas se conservan solo como referencia histórica.

## 6. Compilación

```bash
cargo build --release
cargo test
```

Los cuatro binarios quedan en `target/release/`:

```
target/release/synth_data
target/release/tokenizer_train
target/release/gpt_train
target/release/gpt_chat
```

Para desarrollo también puedes usar `cargo run --release --bin <nombre> -- <args>`.

## 7. Uso paso a paso

### 7.1 Generar datos sintéticos

Incluye un generador de conversaciones en español (13 categorías: saludos,
capitales, aritmética, animales, colores, conteo, paridad, traducciones,
letras, tiempo, cortesía, identidad y preguntas sin respuesta):

```bash
./target/release/synth_data \
  --output data/synthetic.txt \
  --count 2000 --seed 42
```

- `--count` es el número de conversaciones; `--seed` hace la generación
  determinista; `--overwrite` permite reemplazar el archivo.
- Cada línea sigue el formato de `gpt_chat`:
  `<|user|> pregunta <|eot|>` / `<|assistant|> respuesta <|eot|>`.
- Con `--seed 42 --count 2000` se obtienen 433 conversaciones únicas y unas
  27 900 palabras.

También puedes usar tu propio corpus: cualquier archivo UTF-8 con el mismo
formato de tokens especiales.

### 7.2 Entrenar el tokenizador BPE

```bash
./target/release/tokenizer_train \
  --corpus data/conversations.txt \
  --vocab-size 512 \
  --output artifacts/tokenizer.bpe \
  --progress-every 100
```

Sustituye `data/conversations.txt` por tu corpus (UTF-8, una conversación o
frase por línea). El vocabulario base tiene 260 tokens y cada merge añade uno.

### 7.3 Entrenar el modelo

Ejemplo pequeño para comprobar que todo funciona entrena en GPU:

```bash
# Compilar una vez con CUDA habilitado:
cargo build --release --features cuda --bin gpt_train

./target/release/gpt_train \
  --corpus data/conversations.txt \
  --tokenizer artifacts/tokenizer.bpe \
  --device cuda \
  --steps 20 --batch-size 2 --context-length 64 \
  --embedding-dim 128 --num-heads 4 --num-layers 2 --mlp-hidden-dim 256 \
  --max-seq-len 64 \
  --output-model artifacts/model.bin \
  --output-optimizer artifacts/model_adamw.bin \
  --output-state artifacts/model.bin.data
```

Configuración mayor (entrenamiento en CPU; tarda más):

```bash
./target/release/gpt_train \
  --corpus data/synthetic.txt \
  --tokenizer artifacts/tokenizer.bpe \
  --steps 2000 --batch-size 8 --context-length 128 \
  --embedding-dim 256 --num-heads 4 --num-layers 4 --mlp-hidden-dim 1024 \
  --max-seq-len 128 --lr 0.0003 \
  --save-every 100 --eval-every 50 --validation-samples 16 \
  --output-model artifacts/model.bin \
  --output-optimizer artifacts/model_adamw.bin \
  --output-state artifacts/model.bin.data
```

Para modelos mayores sube `--embedding-dim`, `--num-layers` o `--batch-size`.
Si el equipo se queda sin memoria, reduce el batch o usa `--grad-accum`.

**Reanudar** (lee corpus, tokenizer y configuración del `.data`):

```bash
./target/release/gpt_train \
  --resume artifacts/model.bin \
  --steps 500 \
  --output-model artifacts/model_next.bin \
  --output-optimizer artifacts/model_next_adamw.bin \
  --output-state artifacts/model_next.data
```

Sin `--overwrite`, nunca se sobrescribe el checkpoint de entrada; se generan
rutas `*_next.*`.

**Acumulación de gradientes** (más batch efectivo sin multiplicar la memoria
de activaciones):

```bash
./target/release/gpt_train ... --batch-size 2 --grad-accum 8
```

Cada paso de optimizador promedia 8 micro-batches de 2 secuencias (batch
efectivo 16). `--steps` cuenta pasos de AdamW, no micro-batches.

### 7.4 Consultas e inferencia

**Continuar texto (completion):**

```bash
./target/release/gpt_chat \
  --model artifacts/model.bin \
  --tokenizer artifacts/tokenizer.bpe \
  --mode completion \
  --prompt "Había una vez" \
  --max-tokens 40 \
  --strategy sampling --temperature 0.8 --top-k 40 \
  --repetition-penalty 1.1
```

**Una pregunta en modo chat:**

```bash
./target/release/gpt_chat \
  --model artifacts/model.bin \
  --tokenizer artifacts/tokenizer.bpe \
  --mode chat \
  --prompt "hola, ¿qué puedes hacer?" \
  --max-tokens 32 \
  --show-top 5
```

**Evaluar una continuación esperada** (no genera; compara con `--expected`):

```bash
./target/release/gpt_chat \
  --model artifacts/model.bin \
  --tokenizer artifacts/tokenizer.bpe \
  --prompt "hola" \
  --expected "hola, ¿en qué puedo ayudarte?"
```

**Modo interactivo** (sin `--prompt`): escribe mensajes y usa `/reset` para
limpiar el contexto o `/exit` para salir.

| Opción | Valores | Defecto |
|---|---|---|
| `--mode` | `chat`, `completion` | `chat` |
| `--strategy` | `greedy`, `sampling` | `greedy` |
| `--temperature` | > 0 | `1.0` |
| `--top-k` | 0 = desactivado | `0` |
| `--repetition-penalty` | ≥ 1 | `1.0` |
| `--max-tokens` | entero | `16` |
| `--seed` | entero | `42` |
| `--show-top` | entero | `0` |

`greedy` es determinista y sirve para comprobar el aprendizaje; `sampling` con
temperatura y top-k produce respuestas más variadas.

---

## 8. Ver cómo piensa el modelo

`gpt_chat` puede capturar la telemetría interna de un prompt y mostrarla en el
terminal o exportarla a un visor HTML interactivo:

```bash
./target/release/gpt_chat \
  --model artifacts/model.bin \
  --tokenizer artifacts/tokenizer.bpe \
  --mode chat --prompt "hola, ¿qué puedes hacer?" \
  --trace --trace-html artifacts/trace.html
```

El HTML es un único archivo autocontenido (sin servidor ni dependencias) que se
abre directamente en el navegador. Incluye selector de capa y cabeza, mapa de
atención con tooltip por token, entropía por cabeza, normas del flujo residual,
neuronas MLP más activas y logit lens.

Para explorar sin salir de la terminal usa `--trace-tui`: muestra el mismo
informe y permite navegar con `n`/`p` (capa siguiente/anterior), `h`/`l`
(cabeza siguiente/anterior), `"capa cabeza"` para saltar a una vista concreta y
`q` para salir.

```mermaid
flowchart LR
    IN[residual de entrada] --> N1[LayerNorm]
    N1 --> AT[atención causal]
    AT --> W["captura: pesos por cabeza"]
    AT --> R1[+ residual]
    R1 --> M["captura: ‖residual‖"]
    R1 --> N2[LayerNorm]
    N2 --> MLP[MLP + GELU]
    MLP --> A["captura: activaciones y neuronas top"]
    MLP --> R2[+ residual]
    R2 --> M2["captura: ‖residual‖"]
    R2 --> LL["logit lens: LayerNorm final + unembedding"]
    M2 --> NEXT[siguiente capa]
```

Qué muestra cada señal:

| Señal | Para qué sirve |
|---|---|
| Pesos de atención | A qué tokens anteriores mira cada cabeza al predecir |
| Norma del residual | Qué capas cambian más el vector y cuáles apenas lo tocan |
| Activaciones MLP | Qué neuronas se disparan tras GELU (conocimiento factual) |
| Logit lens | En qué capa el modelo ya "adivina" la respuesta |

Opciones específicas:

| Opción | Efecto |
|---|---|
| `--trace` | Imprime el informe en el terminal |
| `--trace-tui` | Explorador interactivo de capas y cabezas en el terminal |
| `--trace-html <ruta>` | Escribe el visor HTML autocontenido |
| `--trace-layer <N>` | Capa del mapa de atención en terminal (defecto: última) |
| `--trace-head <N>` | Cabeza del mapa de atención (defecto: 0) |

La traza se calcula con un forward extra solo cuando se pide, requiere lote 1 y
no afecta a la generación normal. El HTML incluye las etiquetas de los tokens
del prompt y de las predicciones del logit lens.

## 9. Guía de los binarios compilados

Tras `cargo build --release`, todos los ejecutables están en `target/release/`:

| Binario | Para qué sirve |
|---|---|
| `synth_data` | Genera un corpus de conversaciones sintéticas |
| `tokenizer_train` | Entrena el vocabulario BPE |
| `gpt_train` | Entrena o reanuda el modelo |
| `gpt_chat` | Consultas, chat interactivo y trazas |

Cada uno muestra su ayuda con `--help`:

```bash
./target/release/synth_data --help
./target/release/tokenizer_train --help
./target/release/gpt_train --help
./target/release/gpt_chat --help
```

También puedes ejecutarlos sin compilar aparte:

```bash
cargo run --release --bin synth_data -- --count 100
```

### 9.1 `synth_data`

Genera conversaciones con el formato exacto de `gpt_chat`:

```bash
./target/release/synth_data \
  --output artifacts/synthetic.txt \
  --count 4000 \
  --seed 42 \
  --overwrite
```

Salida típica:

```
Conversaciones generadas: 4000
Conversaciones únicas: 563
Bytes: 374919
Categorías:
  animales: 317
  ...
Salida: artifacts/synthetic.txt
```

| Opción | Defecto | Descripción |
|---|---|---|
| `--output` | `data/synthetic.txt` | Archivo de salida |
| `--count` | `2000` | Número de conversaciones |
| `--seed` | `42` | Semilla determinista |
| `--overwrite` | desactivado | Permite reemplazar la salida |

### 9.2 `tokenizer_train`

Entrena el BPE byte-level; el vocabulario base es 260 y cada merge añade uno.

```bash
./target/release/tokenizer_train \
  --corpus artifacts/synthetic.txt \
  --vocab-size 512 \
  --output artifacts/tokenizer.bpe \
  --progress-every 100 \
  --overwrite
```

| Opción | Defecto | Descripción |
|---|---|---|
| `--corpus` | obligatorio | Corpus UTF-8 |
| `--vocab-size` | `2048` | Tamaño máximo del vocabulario |
| `--output` | `tokenizer.bpe` | Archivo de salida |
| `--validation-ratio` | `0.1` | Fracción reservada para validación |
| `--progress-every` | `25` | Progreso cada N merges |
| `--overwrite` | desactivado | Permite reemplazar la salida |

### 9.3 `gpt_train`

Entrenamiento desde cero, con evaluación y checkpoints:

```bash
./target/release/gpt_train \
  --corpus artifacts/synthetic.txt \
  --tokenizer artifacts/tokenizer.bpe \
  --steps 200 --batch-size 4 --context-length 64 \
  --embedding-dim 128 --num-heads 4 --num-layers 2 --mlp-hidden-dim 256 \
  --max-seq-len 64 --lr 0.0003 \
  --eval-every 25 --save-every 50 \
  --output-model artifacts/model.bin \
  --output-optimizer artifacts/model_adamw.bin \
  --output-state artifacts/model.bin.data
```

Reanudar leyendo corpus, tokenizer y configuración del `.data`:

```bash
./target/release/gpt_train \
  --resume artifacts/model.bin \
  --steps 200 \
  --output-model artifacts/model_next.bin \
  --output-optimizer artifacts/model_next_adamw.bin \
  --output-state artifacts/model_next.data
```

Batch efectivo grande sin multiplicar la memoria de activaciones:

```bash
./target/release/gpt_train ... --batch-size 2 --grad-accum 8
```

Entrenamiento en GPU (requiere `cargo build --release --features cuda`):

```bash
./target/release/gpt_train \
  --corpus artifacts/synthetic.txt --tokenizer artifacts/tokenizer.bpe \
  --device cuda --steps 200 --batch-size 4 --context-length 64 \
  --eval-every 25 --save-every 50 \
  --output-model artifacts/model.bin \
  --output-optimizer artifacts/model_adamw.bin \
  --output-state artifacts/model.bin.data
```

Entrenamiento desde JSONL (un objeto por línea, con el texto en un campo configurable):

```bash
./target/release/gpt_train \
  --train-corpus data/train.jsonl \
  --validation-corpus data/validation.jsonl \
  --cache-dir artifacts/cache \
  --jsonl-text-field /message/content \
  --tokenizer artifacts/tokenizer.bpe \
  --steps 200 --batch-size 4 --context-length 64
```

El selector es un JSON Pointer RFC 6901 (por ejemplo `/text` o `/message/content`). Los registros vacíos, inválidos o con un campo que no sea cadena detienen la importación. El límite por línea es 8 MiB. JSONL requiere splits explícitos, `--cache-dir` y `--jsonl-text-field`; `tokenizer_train` todavía recibe texto plano.

El monitor está activo por defecto y se puede ajustar o desactivar:

```bash
./target/release/gpt_train ... --loss-sigma 4.0 --grad-limit 10.0 \
  --min-entropy-ratio 0.05 --early-stop-patience 3 --max-rollbacks 3
# o desactivarlo:
./target/release/gpt_train ... --no-monitor
```

| Opción | Defecto | Descripción |
|---|---|---|
| `--corpus` o `--train-corpus` + `--validation-corpus`, y `--tokenizer` | obligatorios al empezar | Corpus único legacy o splits oficiales separados |
| `--cache-dir`, `--block-size` | – / `4096` | Caché tokenizada y lectura por bloques; obligatorio para JSONL |\n| `--jsonl-text-field` | – | JSON Pointer del campo de texto; obligatorio para JSONL |\n| `--resume` | – | Checkpoint a continuar |
| `--steps` | `20` | Pasos de optimizador |
| `--batch-size` | `2` | Secuencias por micro-batch |
| `--grad-accum` | `1` | Micro-batches por paso |
| `--context-length` | `128` | Tokens por secuencia |
| `--embedding-dim`, `--num-heads`, `--num-layers`, `--mlp-hidden-dim` | `256/4/4/1024` | Arquitectura (solo desde cero) |
| `--max-seq-len` | `128` | Longitud máxima (≤ 256) |
| `--lr`, `--clip`, `--weight-decay` | `0.0003/1.0/0.01` | Optimización; al reanudar, `--lr` solo se aplica si se indica |
| `--device` | `cpu` | `auto`, `cpu` o `cuda` |
| `--train-ttc-cycles` | `1` | Profundidad recurrente máxima muestreada por batch |
| `--loss-sigma`, `--grad-limit` | `4.0/10.0` | Umbrales del monitor |
| `--min-entropy-ratio`, `--early-stop-patience`, `--max-rollbacks` | `0.05/3/3` | Parada de emergencia |
| `--no-monitor` | desactivado | Desactiva el monitor |
| `--eval-every`, `--save-every` | `10/50` | Evaluación y checkpoints; `0` desactiva |
| `--overwrite` | desactivado | Permite reemplazar salidas |

### 9.4 `gpt_chat`

Pregunta única en modo chat:

```bash
./target/release/gpt_chat \
  --model artifacts/model.bin \
  --tokenizer artifacts/tokenizer.bpe \
  --mode chat \
  --prompt "¿Cuál es la capital de Francia?" \
  --max-tokens 24 \
  --show-top 3
```

Continuar texto en modo completion:

```bash
./target/release/gpt_chat \
  --model artifacts/model.bin \
  --tokenizer artifacts/tokenizer.bpe \
  --mode completion \
  --prompt "Había una vez" \
  --strategy sampling --temperature 0.8 --top-k 40 \
  --repetition-penalty 1.1 \
  --max-tokens 40
```

Evaluar una respuesta esperada sin generar:

```bash
./target/release/gpt_chat \
  --model artifacts/model.bin \
  --tokenizer artifacts/tokenizer.bpe \
  --prompt "hola" \
  --expected "Hola. ¿En qué puedo ayudarte?"
```

Chat interactivo (sin `--prompt`): escribe mensajes, `/reset` limpia el
contexto y `/exit` termina.

Ver la traza interna en terminal o en HTML:

```bash
./target/release/gpt_chat \
  --model artifacts/model.bin \
  --tokenizer artifacts/tokenizer.bpe \
  --mode chat --prompt "¿Cuál es la capital de Francia?" \
  --trace --trace-html artifacts/trace.html

./target/release/gpt_chat ... --trace-tui
```

Cómputo extra en inferencia (profundidad recurrente, mismos pesos):

```bash
./target/release/gpt_chat \
  --model artifacts/model.bin \
  --tokenizer artifacts/tokenizer.bpe \
  --prompt "hola" --ttc-cycles 2 --ttc-tolerance 0.01

# Best-of-N: varias muestras, se elige la más verosímil
./target/release/gpt_chat ... --strategy sampling --temperature 1.1 --best-of-n 4
```

| Opción | Defecto | Descripción |
|---|---|---|
| `--model`, `--tokenizer` | obligatorios | Checkpoint y vocabulario |
| `--device` | `cpu` | `auto`, `cpu` o `cuda`; los análisis y la traza usan la referencia CPU |
| `--mode` | `chat` | `chat` o `completion` |
| `--strategy` | `greedy` | `greedy` o `sampling` |
| `--temperature` | `1.0` | Temperatura de muestreo |
| `--top-k` | `0` | Candidatos; `0` desactiva |
| `--repetition-penalty` | `1.0` | Penalización (≥ 1) |
| `--max-tokens` | `16` | Tokens nuevos por turno |
| `--seed` | `42` | Semilla de muestreo |
| `--ttc-cycles` | `0` | Ciclos extra de cómputo por token (0–32) |
| `--ttc-tolerance` | `0` | Parada adaptativa si el estado cambia menos que `x`; `0` la desactiva |
| `--best-of-n` | `1` | Genera N candidatos y elige el de mayor verosimilitud |
| `--show-top` | `0` | Muestra las N predicciones |
| `--prompt`, `--expected` | – | Consulta única / evaluación |
| `--trace`, `--trace-tui`, `--trace-html` | desactivado | Interpretabilidad |

### 9.5 Flujo completo copiable

```bash
cargo build --release --features cuda

./target/release/synth_data \
  --output artifacts/synthetic.txt --count 4000 --seed 42 --overwrite

./target/release/tokenizer_train \
  --corpus artifacts/synthetic.txt --vocab-size 512 \
  --output artifacts/tokenizer.bpe --overwrite

./target/release/gpt_train \
  --corpus artifacts/synthetic.txt --tokenizer artifacts/tokenizer.bpe \
  --device cuda --steps 300 --batch-size 4 --context-length 64 \
  --embedding-dim 128 --num-heads 4 --num-layers 2 --mlp-hidden-dim 256 \
  --max-seq-len 64 --eval-every 50 --save-every 100 \
  --output-model artifacts/model.bin \
  --output-optimizer artifacts/model_adamw.bin \
  --output-state artifacts/model.bin.data

./target/release/gpt_chat \
  --model artifacts/model.bin --tokenizer artifacts/tokenizer.bpe \
  --mode chat --prompt "¿Cuál es la capital de Francia?" --max-tokens 24
```

### 9.6 Artefactos

| Archivo | Contenido |
|---|---|
| `artifacts/synthetic.txt` | Corpus generado |
| `artifacts/tokenizer.bpe` | Vocabulario BPE (`MINIGPTB`) |
| `artifacts/model.bin` | Pesos (`MINIGPTM`) |
| `artifacts/model_adamw.bin` | Estado de AdamW (`MINIADAM`) |
| `artifacts/model.bin.data` | Estado del data loader y metadatos |
| `artifacts/model.bin.ckpt` | Bundle transaccional de los tres artefactos |
| `artifacts/trace.html` | Visor de interpretabilidad |

`artifacts/`, `*.bin` y `*.bpe` están en `.gitignore`.

### 9.7 Descargar y verificar una release

Consulta [Releases](https://github.com/aratan/MyGPT/releases) para seleccionar
la versión publicada y sus artefactos. Las releases se generan automáticamente
mediante el workflow `Release` al publicar un tag `v*`. No fijes una versión
antigua en los comandos: sustituye `<VERSION>` por el tag que elijas.

```bash
curl -LO https://github.com/aratan/MyGPT/releases/download/<VERSION>/mini-gpt-rust-<VERSION>-x86_64-unknown-linux-gnu.tar.gz
curl -LO https://github.com/aratan/MyGPT/releases/download/<VERSION>/SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt
tar -xzf mini-gpt-rust-v0.1.0-x86_64-unknown-linux-gnu.tar.gz
./synth_data --help
```

Si `sha256sum -c` responde `OK`, el paquete coincide con el publicado. Para
la versión elegida, sustituye `<VERSION>` por su tag en ambas URLs.


## 10. Estructura del proyecto

```text
.
├── docs/                 # CUDA, monitor de entrenamiento y Test-Time Compute
├── examples/
│   └── matmul_bench.rs   # benchmark de matmul en CPU
├── src/
│   ├── tensor.rs         # tensor, matmul paralela en CPU, linear
│   ├── tokenizer.rs      # BPE byte-level, formato MINIGPTB
│   ├── embedding.rs      # embeddings de token y posición
│   ├── attention.rs      # self-attention causal
│   ├── transformer.rs    # bloque transformer + LayerNorm
│   ├── gpt.rs            # modelo, forward, generación, checkpoints
│   ├── loss.rs           # cross-entropy con máscara
│   ├── backprop.rs       # retropropagación de todas las capas
│   ├── adamw.rs          # AdamW + recorte de gradientes
│   ├── data.rs           # corpus, batches, estado del muestreo
│   ├── training_state.rs # metadatos y reanudación
│   ├── inference.rs      # softmax, muestreo, evaluación de expected
│   ├── trace.rs          # trazas: atención, residual, MLP, logit lens y HTML
│   ├── synthetic.rs      # generador de conversaciones sintéticas
│   └── bin/              # synth_data, tokenizer_train, gpt_train, gpt_chat
└── tests/core.rs         # tests de todas las piezas
```

## 11. Tests y verificación

```bash
cargo test
cargo build --release
```

Se comprobó además:

- Flujo completo tokenizer → entrenamiento → reanudación → chat.
- Carga y guardado de checkpoints con los formatos binarios documentados.
- Entrenamiento de extremo a extremo con el corpus sintético generado.

## 12. Limitaciones

- La ruta CUDA FP32 implementa operaciones residentes en VRAM
  (embeddings, linear/cuBLAS, bias, embeddings posicionales, elementwise,
  softmax, entropía, LayerNorm, GELU, backward y AdamW). `CudaGPT` ejecuta
  forward, loss, backward y entrenamiento en GPU, y `gpt_train`/`gpt_chat`
  lo seleccionan con `--device cuda` cuando el binario se compila con
  `--features cuda`. La validación física en una RTX 4060 Laptop confirma
  los kernels y la paridad CPU/CUDA; la CI host no la sustituye.
- BF16 está disponible solo para inferencia CUDA (`--dtype bf16`); el
  entrenamiento permanece FP32 y el backward rechaza modelos BF16. No hay FP16.
  La acumulación de gradientes sí está disponible (`--grad-accum`) para
  aumentar el batch efectivo sin multiplicar la memoria de activaciones.
- Los checkpoints se publican como bundle transaccional `<modelo>.ckpt`
  (modelo + AdamW + estado del data loader) con un único `rename` atómico y
  checksums SHA-256 por sección. Los ficheros separados se escriben después
  como espejo de compatibilidad y no participan en la reanudación cuando el
  bundle existe; una interrupción entre espejos no deja un estado parcial. Los
  checkpoints antiguos sin bundle siguen cargándose.
- El RNG de inicialización es `xoshiro256**`, determinista para una semilla
  dada.
- GELU usa una aproximación de `erf` (~1e-7 de error).
- No se incluyen las demos antiguas ni una segunda implementación del modelo:
  la lógica de aplicación permanece en Rust y CUDA se limita a kernels del backend.
- `gpt_train` no captura Ctrl+C; usa `--save-every` para checkpoints
  periódicos.
- El backward recurrente CUDA usa gradient checkpointing para más de un ciclo;
  BF16, AdamW 8-bit y offload del optimizador no están implementados. Consulta
  `docs/MEMORY-8GB.md` para el presupuesto real de un modelo de ~1B.
- Los rollbacks del monitor restauran el último checkpoint escrito en disco;
  con `--save-every 0` no hay checkpoint al que volver y solo se descarta el
  paso. Consulta `docs/TRAINING-MONITOR.md`.
- La monitorización de entropía y validación se ejecuta con `--eval-every`;
  con `--eval-every 0` solo se comprueban pérdida y gradientes por paso.
- El test-time compute recurrente es experimental: los ciclos extra ayudan si
  el modelo se entrenó con esa profundidad; aplicarlos a un checkpoint de una
  pasada cambia la salida sin garantía de mejora. La parada adaptativa es a
  nivel de secuencia y, en CUDA, descarga el estado oculto una vez por ciclo.
  Consulta `docs/TEST_TIME_COMPUTE.md`.

## 13. Licencia

Distribuido bajo la licencia MIT. Consulta [LICENSE](LICENSE).


## Estado de integración de atención y optimizador

La ruta CPU GQA/MQA + SwiGLU y el optimizador híbrido MuonAdamW (opt-in) están integrados y reanudables; PR #40 se fusionó en la rama Prelude/Core/Coda. Los modelos nuevos de `gpt_train` usan GQA+SwiGLU por defecto; `--architecture legacy` y los checkpoints antiguos conservan MHA+GELU. El port CUDA de GQA/SwiGLU y Muon sigue pendiente en issue #39. La PR #41 se cerró sin fusionar porque solo aportaba kernels auxiliares; su rama se conserva para rescatar ese trabajo. Estas funciones se rechazan explícitamente en CUDA hasta completar su integración. La nota histórica GDN+QSA no está especificada y no se mezcla con la decisión GQA actual; consulta [ATTENTION-ARCHITECTURE-STATUS.md](docs/ATTENTION-ARCHITECTURE-STATUS.md). La aceptación física RTX 4060 continúa en issue #2.
