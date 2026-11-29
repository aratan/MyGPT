# Entrenamiento con TinyStories

> [!WARNING]
> **Experimento histórico pendiente de corrección (issue #22).** Este documento utiliza `TinyStories-valid.txt` como corpus de entrenamiento y vuelve a dividirlo internamente. Por tanto, el 90 % del split oficial de validación participa en el entrenamiento del tokenizador y del modelo. Las métricas y el comando de abajo solo describen ese experimento histórico; **no son una evaluación estándar de TinyStories ni deben compararse con resultados obtenidos usando los splits oficiales**.
>
> Protocolo correcto pendiente de implementar y repetir: entrenar el tokenizador y el modelo exclusivamente con el split oficial `train`; reservar `validation` para evaluación; registrar procedencia, licencia y SHA-256 de ambos archivos. No se deben reutilizar las cifras históricas como métricas corregidas.

## Dataset

- Fuente: [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
- Archivo usado: `TinyStories-valid.txt` (split de validación, 19 MB)
- URL directa: `https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt`
- Licencia: **CDLA-Sharing-1.0**
- SHA-256 del archivo descargado:
  `94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4`

El archivo no se versiona en el repositorio. Para reproducir:

```bash
curl -L --fail -o data/tinystories-valid.txt \
  https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt
```

Se usó el split de validación en lugar del train completo (1,92 GB) para mantener
la descarga y el tiempo de entrenamiento razonables. Es texto independiente del
split de entrenamiento original, pero aquí se usa como corpus único: el
tokenizador y `gpt_train` reservan su propia fracción de validación.

## Tokenizador

```bash
tokenizer_train --corpus data/tinystories-valid.txt \
  --vocab-size 1024 --validation-ratio 0.05 \
  --output artifacts/tinystories/tokenizer.bpe --overwrite
```

- Vocabulario: 1024
- Merges: 764
- Tokens de entrenamiento: 5.586.996
- Tokens de validación: 297.424
- Bytes por token: 3,31

## Modelo y entrenamiento

| Parámetro | Valor |
|---|---|
| Vocabulario | 1024 |
| `embedding_dim` | 256 |
| Cabezales | 8 |
| Capas | 6 |
| `mlp_hidden_dim` | 1024 |
| `max_seq_len` | 128 |
| Contexto | 128 |
| Batch | 8 |
| Pasos | 5000 |
| LR inicial | 6e-4 (primeros 2000), 4e-4 (resto) |
| Dispositivo | CUDA (RTX 4060 Laptop) |
| Tokens procesados | ~5,12 M (≈0,92 época) |

Comandos (equivalen al entrenamiento realizado, dividido en dos tramos):

```bash
gpt_train --corpus data/tinystories-valid.txt \
  --tokenizer artifacts/tinystories/tokenizer.bpe \
  --steps 2000 --batch-size 8 --context-length 128 \
  --embedding-dim 256 --num-heads 8 --num-layers 6 \
  --mlp-hidden-dim 1024 --max-seq-len 128 --lr 0.0006 \
  --save-every 500 --no-monitor --device cuda \
  --output-model /tmp/mygpt_tinystories/model.bin \
  --output-optimizer /tmp/mygpt_tinystories/adamw.bin \
  --output-state /tmp/mygpt_tinystories/state.data --overwrite

# Continuación hasta 5000 pasos
cp /tmp/mygpt_tinystories/state.data /tmp/mygpt_tinystories/model.bin.data
gpt_train --resume /tmp/mygpt_tinystories/model.bin \
  --optimizer /tmp/mygpt_tinystories/adamw.bin \
  --steps 3000 --batch-size 8 --context-length 128 --lr 0.0004 \
  --save-every 1000 --no-monitor --device cuda \
  --output-model artifacts/tinystories/model.bin \
  --output-optimizer artifacts/tinystories/adamw.bin \
  --output-state artifacts/tinystories/model.bin.data --overwrite
```

## Resultado

| Métrica | Paso 100 | Paso 2000 | Paso 5000 |
|---|---:|---:|---:|
| Training loss | 6,31 | 3,42 | 2,72 |
| Validation loss | 6,25 | 3,44 | 2,62 |
| Perplexity validación | 516,8 | 31,1 | 13,8 |

Tiempo de entrenamiento: ~0,145 s/paso, ~7.000 tokens/s en la RTX 4060
(con la GPU compartida con otro proceso).

Muestra greedy/sampling (`temperature=0.7`, `top-k=40`, penalización 1,1):

```bash
gpt_chat --model artifacts/tinystories/model.bin \
  --tokenizer artifacts/tinystories/tokenizer.bpe \
  --prompt "Once upon a time" --mode completion \
  --max-tokens 100 --device cuda --strategy sampling \
  --temperature 0.7 --top-k 40 --repetition-penalty 1.1
```

Salida observada:

> Once upon a time. It was a little girl and she could play with her. One day,
> her mom saw what it was. She asked her, "Where are your brother car wer?"
> Her mom replied, "Spologize and Mia, let's go to fit!" ...

Es inglés reconocible con errores gramaticales: el modelo tiene ~5,3 M de
parámetros y ha visto menos de una época. No se presenta como un modelo de
calidad; sirve como validación funcional del flujo completo.

## Artefactos

En `artifacts/tinystories/` (ignorados por Git):

- `model.bin`: pesos finales (SHA-256 `b0a9eda4…`).
- `tokenizer.bpe`: vocabulario BPE (SHA-256 `e19e1660…`).
- `adamw.bin`: estado del optimizador para reanudar.
- `model.bin.data`: estado del data loader.
