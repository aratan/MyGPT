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

La ruta completa de 1,92 GB ya se ejecutó de extremo a extremo (caché de 4 568 812 registros / 584,8 M tokens + 30 pasos CUDA con `538,2 MiB` de RSS pico); los detalles figuran en [STREAMING-RESULTS.md](STREAMING-RESULTS.md).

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
  --device cuda --overwrite
```

Los checkpoints versión 1 siguen siendo legibles: representan el flujo antiguo de un único corpus dividido internamente. No se reinterpretan como dos archivos oficiales.

## Compatibilidad legacy

`--corpus <ruta>` continúa disponible en ambos ejecutables para experimentos antiguos que necesitan dividir un único archivo. En `tokenizer_train` se usa `--validation-ratio`; en `gpt_train` se mantiene el split interno 90/10. Este modo **no debe usarse para TinyStories cuando se disponga de los splits oficiales**.

Los argumentos `--train-corpus` y `--validation-corpus` deben proporcionarse juntos y no pueden combinarse con `--corpus`.

## Experimento histórico (no comparable)

El experimento anterior utilizó `TinyStories-valid.txt` como corpus único y volvió a dividirlo internamente. En consecuencia, una parte del split oficial de validación se usó para entrenar BPE y GPT. Sus métricas no son una evaluación estándar del dataset y se conservan únicamente como registro histórico; no deben presentarse como resultado del protocolo corregido.

| Métrica histórica | Paso 100 | Paso 2000 | Paso 5000 |
|---|---:|---:|---:|
| Training loss | 6,31 | 3,42 | 2,72 |
| Validation loss interna | 6,25 | 3,44 | 2,62 |
| Perplexity interna | 516,8 | 31,1 | 13,8 |

Estas cifras no deben compararse con futuras métricas calculadas usando los splits oficiales. El experimento correcto debe ejecutarse de nuevo y registrar sus propios resultados, hashes y configuración.

## Estado de reproducibilidad

- [ ] Descargar los dos splits oficiales y registrar sus SHA-256.
- [ ] Entrenar BPE solo con `train`.
- [ ] Entrenar GPT solo con `train`.
- [ ] Evaluar exclusivamente con `validation`.
- [ ] Registrar configuración, commit, semilla, dispositivo, precisión y resultados.
- [ ] Repetir el experimento y sustituir cualquier afirmación de rendimiento por mediciones nuevas.
