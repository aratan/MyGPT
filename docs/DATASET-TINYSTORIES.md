# Entrenamiento con TinyStories

## Protocolo correcto: splits oficiales separados

TinyStories debe consumirse mediante sus archivos oficiales independientes:

- `TinyStories-train.txt`: entrenamiento del tokenizador BPE y del GPT.
- `TinyStories-valid.txt`: validación y evaluación exclusivamente; nunca participa en el aprendizaje de merges BPE ni en los batches de entrenamiento.

Fuente: [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). Para reproducibilidad se fija la revisión de los archivos en `5485261731eaac25dd8e5ebbc3839d0a9870b185` (commit `5485261`). Licencia declarada: `CDLA-Sharing-1.0`. No se versionan los corpus en Git.

Descarga de referencia:

```bash
mkdir -p data
curl -L --fail -o data/tinystories-train.txt \
  https://huggingface.co/datasets/roneneldan/TinyStories/resolve/5485261731eaac25dd8e5ebbc3839d0a9870b185/TinyStories-train.txt
curl -L --fail -o data/tinystories-valid.txt \
  https://huggingface.co/datasets/roneneldan/TinyStories/resolve/5485261731eaac25dd8e5ebbc3839d0a9870b185/TinyStories-valid.txt

sha256sum data/tinystories-train.txt data/tinystories-valid.txt
# SHA-256 publicado para esta revisión:
# train: c5cf5e22ff13614e830afbe61a99fbcbe8bcb7dd72252b989fa1117a368d401f
# valid: 94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4
```

Verifica los hashes localmente antes de entrenar. Los valores anteriores son los publicados para esa revisión; registra además la fecha de descarga, la revisión del dataset y la licencia en los metadatos del experimento.

## Limitación de memoria actual

El cargador por bloques ya está implementado: con `--cache-dir <dir>`, `gpt_train` construye una caché tokenizada por split y entrena leyendo bloques, sin materializar todos los tokens ni una permutación global. La memoria queda acotada por el bloque activo; hay una medición real de 64 MiB de train en [STREAMING-RESULTS.md](STREAMING-RESULTS.md).

El entrenamiento BPE ya admite un presupuesto de muestra determinista con `--max-train-bytes <N>`: toma 64 bloques equiespaciados del train, imprime su SHA-256 y aprende merges solo de esa muestra. El conteo de tokens del archivo completo se hace por streaming, sin retener IDs. El vocabulario **no** es equivalente al del corpus completo y el valor por defecto sigue siendo 0 (corpus completo en memoria).

```bash
./target/release/tokenizer_train \
  --train-corpus data/tinystories-train.txt \
  --validation-corpus data/tinystories-valid.txt \
  --max-train-bytes 33554432 --vocab-size 1024 \
  --output artifacts/tinystories/tokenizer.bpe --overwrite
```

La ruta completa de 1,92 GB ya se ejecutó de extremo a extremo (caché de 4 568 812 registros / 584,8 M tokens + 30 pasos CUDA con `538,2 MiB` de RSS pico); los detalles figuran en [STREAMING-RESULTS.md](STREAMING-RESULTS.md). El experimento corregido de 5000 pasos reutiliza esa misma caché y se documenta más abajo.

Si se indica `--lr` al reanudar, ese valor sustituye al learning rate guardado en el checkpoint (necesario para schedules por tramos); sin `--lr`, se conserva el del estado de AdamW.

## Entrenar el tokenizador

El CLI admite los dos splits explícitos. BPE aprende merges únicamente del archivo train; el archivo validation solo se codifica para comprobar round-trip y contabilizar tokens:

```bash
./target/release/tokenizer_train \
  --train-corpus data/tinystories-train.txt \
  --validation-corpus data/tinystories-valid.txt \
  --vocab-size 1024 \
  --output artifacts/tinystories/tokenizer.bpe \
  --overwrite
```

## Entrenar GPT

Pasa los mismos dos archivos al entrenamiento. El loader construye las secuencias de entrenamiento y validación por separado:

```bash
./target/release/gpt_train \
  --train-corpus data/tinystories-train.txt \
  --validation-corpus data/tinystories-valid.txt \
  --tokenizer artifacts/tinystories/tokenizer.bpe \
  --steps 2000 --batch-size 8 --context-length 128 \
  --embedding-dim 256 --num-heads 8 --num-layers 6 \
  --mlp-hidden-dim 1024 --max-seq-len 128 --lr 0.0006 \
  --save-every 500 --eval-every 100 --device cuda \
  --output-model artifacts/tinystories/model.bin \
  --output-optimizer artifacts/tinystories/adamw.bin \
  --output-state artifacts/tinystories/model.bin.data \
  --overwrite
```

Para reanudar, el estado de entrenamiento versión 2 conserva ambas rutas. Si se reanuda sin volver a pasar los argumentos de los corpus, se recuperan del checkpoint:

```bash
./target/release/gpt_train \
  --resume artifacts/tinystories/model.bin \
  --optimizer artifacts/tinystories/adamw.bin \
  --steps 2000 --batch-size 8 --context-length 128 \
  --lr 0.0004 \
  --device cuda --overwrite
```

Los checkpoints versión 1 siguen siendo legibles: representan el flujo antiguo de un único corpus dividido internamente. No se reinterpretan como dos archivos oficiales.

## Compatibilidad legacy

`--corpus <ruta>` continúa disponible en ambos ejecutables para experimentos antiguos que necesitan dividir un único archivo. En `tokenizer_train` se usa `--validation-ratio`; en `gpt_train` se mantiene el split interno 90/10. Este modo **no debe usarse para TinyStories cuando se disponga de los splits oficiales**.

Los argumentos `--train-corpus` y `--validation-corpus` deben proporcionarse juntos y no pueden combinarse con `--corpus`.

## Experimento corregido con splits oficiales (2026-11-29)

Repetición del experimento de 5000 pasos usando el `TinyStories-train.txt`
oficial completo para el tokenizador y el GPT, y `TinyStories-valid.txt` solo
para evaluación. Commit probado: `9bb6430` más el arreglo de `--lr` al
reanudar (contenido de `a3da268`). Hardware: RTX 4060 Laptop 8 GB, driver
620.73.04, 24 hilos y 30 GiB de RAM.

| Split | Bytes | SHA-256 |
|---|---:|---|
| train oficial completo | 1 924 281 556 | `c5cf5e22ff13614e830afbe61a99fbcbe8bcb7dd72252b989fa1117a368d401f` |
| validation oficial | 19 447 282 | `94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4` |

Tokenizador: BPE de 1024 tokens aprendido solo con una muestra determinista de
32 MiB de `train` (`--max-train-bytes 33554432`), fichero con SHA-256
`37cf6e740e698a154a8a14cde5ebc16024149770997b540c3f3a169cc1699738`. La muestra
tiene SHA-256 `619fc40e96921f969f565ef1d2b48ba033922151684cbac0e1eeeff1f61288fb`.
Ningún token de `validation` participó en los merges BPE.

Cachés reutilizadas sin reconstruir (los fingerprints de fuente y tokenizador
coincidieron): 4 568 812 registros / 584 807 830 tokens de train y 45 998
registros / 5 887 720 tokens de validation.

Modelo: 5 282 304 parámetros FP32, `embedding-dim 256`, 8 cabezas, 6 capas,
`mlp-hidden-dim 1024`, `max-seq-len` y contexto 128, batch 8, semilla 42,
monitor desactivado.

```bash
# Tramo 1: 2000 pasos con lr 6e-4
./target/release/gpt_train \
  --train-corpus data/tinystories-train.txt \
  --validation-corpus data/tinystories-valid.txt \
  --tokenizer artifacts/tinystories128m/tokenizer.bpe \
  --cache-dir artifacts/tinystories-full/cache --block-size 4096 \
  --device cuda --steps 2000 --batch-size 8 --context-length 128 \
  --embedding-dim 256 --num-heads 8 --num-layers 6 --mlp-hidden-dim 1024 \
  --max-seq-len 128 --lr 0.0006 --eval-every 100 --save-every 500 \
  --log-every 100 --validation-samples 16 --no-monitor --seed 42 \
  --output-model artifacts/tinystories-official/model.bin \
  --output-optimizer artifacts/tinystories-official/adamw.bin \
  --output-state artifacts/tinystories-official/state.bin

# Tramo 2: 3000 pasos adicionales con lr 4e-4
./target/release/gpt_train \
  --train-corpus data/tinystories-train.txt \
  --validation-corpus data/tinystories-valid.txt \
  --tokenizer artifacts/tinystories128m/tokenizer.bpe \
  --cache-dir artifacts/tinystories-full/cache --block-size 4096 \
  --resume artifacts/tinystories-official/model.bin \
  --device cuda --steps 3000 --batch-size 8 --context-length 128 \
  --lr 0.0004 --eval-every 100 --save-every 500 --log-every 100 \
  --validation-samples 16 --no-monitor --seed 42 --overwrite
```

| Métrica | Paso 100 | Paso 2000 | Paso 5000 |
|---|---:|---:|---:|
| Training loss | 6,2677 | 3,7841 | 3,0811 |
| Validation loss (oficial) | 6,2813 | 3,7477 | 2,8417 |
| Perplexity (oficial) | 534,47 | 42,42 | 17,14 |

La validación inicial del tramo 2 coincide con el valor del paso 2000
(3,747656), lo que confirma que la reanudación restaura pesos, AdamW y estado
del loader y aplica el nuevo learning rate.

| Medición | Valor |
|---|---:|
| Tramo 1 (2000 pasos, ~6 744 tokens/s medio) | 303,7 s |
| Tramo 2 (3000 pasos, ~6 764 tokens/s medio) | 454,1 s |
| Proceso completo (incluye verificación SHA-256 de 1,92 GB en cada arranque) | 798,2 s |
| Tiempo por paso en GPU | ~0,146 s |
| Pico de RSS del proceso | 719,2 MiB |
| Tokens procesados | ~5,12 M (≈0,88 % del train) |
| Bundle final | `model.bin.ckpt`, 63 432 944 bytes |

Los artefactos crudos (`train1.log`, `train2.log`, `metrics.txt`, pesos y
bundle) quedan en `artifacts/tinystories-official/`, ignorados por Git.

### Límites de esta medición

- La evaluación usa 16 secuencias de 128 tokens (2 048 tokens), como el
experimento histórico; el valor tiene ruido y no es una perplejidad sobre el
split completo.
- El tokenizador se aprendió de una muestra del 1,7 % del train, no del corpus
completo; el vocabulario no es el óptimo del dataset.
- 5000 pasos son ~0,88 % de una época del train oficial: mide el protocolo y la
curva inicial, no convergencia.
- Dos ejecuciones idénticas del tramo 1 (misma semilla) difirieron en la
validación del paso 100 (6,2284 frente a 6,2813), atribuible a la reducción
no determinista en CUDA; las cifras son reproducibles solo de forma aproximada.
- Una sola GPU y una sola configuración; no se compara con el cargador en
memoria ni se mide el pico de VRAM.

## Experimento histórico (no comparable)

El experimento anterior utilizó `TinyStories-valid.txt` como corpus único y volvió a dividirlo internamente. En consecuencia, una parte del split oficial de validación se usó para entrenar BPE y GPT. Sus métricas no son una evaluación estándar del dataset y se conservan únicamente como registro histórico; no deben presentarse como resultado del protocolo corregido.

| Métrica histórica | Paso 100 | Paso 2000 | Paso 5000 |
|---|---:|---:|---:|
| Training loss | 6,31 | 3,42 | 2,72 |
| Validation loss interna | 6,25 | 3,44 | 2,62 |
| Perplexity interna | 516,8 | 31,1 | 13,8 |

Estas cifras no deben compararse con las métricas limpias de la sección
anterior: el entrenamiento histórico vio parte del split de validación.

## Estado de reproducibilidad

- [x] Descargar los dos splits oficiales y registrar sus SHA-256 (verificados el 2026-11-29).
- [x] Entrenar BPE solo con `train`; el vocabulario actual usa una muestra determinista de 32 MiB del train oficial.
- [x] Entrenar GPT solo con `train` (caché de 4 568 812 registros).
- [x] Evaluar exclusivamente con `validation` (45 998 registros).
- [x] Registrar configuración, commit, semilla, dispositivo, precisión y resultados.
- [x] Repetir el experimento con 5000 pasos y sustituir las cifras antiguas por las nuevas; la convergencia larga sigue pendiente.
