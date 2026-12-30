#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

CORPUS="${CORPUS:-data/synthetic.txt}"
TOKENIZER="${TOKENIZER:-artifacts/tokenizer.bpe}"
MODEL="${MODEL:-artifacts/model.bin}"
OPTIMIZER="${OPTIMIZER:-artifacts/model_adamw.bin}"
STATE="${STATE:-artifacts/model.bin.data}"
STEPS="${STEPS:-10000}"

echo "== gpt_train (CUDA) =="
./target/release/gpt_train \
  --corpus "$CORPUS" \
  --tokenizer "$TOKENIZER" \
  --device cuda \
  --steps "$STEPS" \
  --batch-size 2 \
  --context-length 64 \
  --embedding-dim 128 \
  --num-heads 4 \
  --num-layers 2 \
  --mlp-hidden-dim 256 \
  --max-seq-len 64 \
  --output-model "$MODEL" \
  --output-optimizer "$OPTIMIZER" \
  --output-state "$STATE" \
  --overwrite

echo "Modelo guardado en: $MODEL"
