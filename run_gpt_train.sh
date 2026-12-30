#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

CORPUS="${CORPUS:-data/conversations.txt}"
TOKENIZER="${TOKENIZER:-artifacts/tokenizer.bpe}"
MODEL="${MODEL:-artifacts/model.bin}"
OPTIMIZER="${OPTIMIZER:-artifacts/model_adamw.bin}"
STATE="${STATE:-artifacts/model.bin.data}"
OPTIMIZER_TYPE="${OPTIMIZER_TYPE:-muon-adamw}"
RESUME="${RESUME:-0}"
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-300}"

if [ "$RESUME" != "0" ] && [ -n "$RESUME" ]; then
  if [ "$RESUME" = "1" ]; then
    RESUME_MODEL="$MODEL"
  else
    RESUME_MODEL="$RESUME"
  fi
  # Al reanudar, por defecto se entrena con el doble de pasos (6000).
  STEPS="${STEPS:-6000}"
  echo "== gpt_train (CUDA, reanudando desde $RESUME_MODEL, $STEPS pasos) =="
  ./target/release/gpt_train \
    --resume "$RESUME_MODEL" \
    --device cuda \
    --steps "$STEPS" \
    --batch-size 2 \
    --context-length 256 \
    --validation-samples 2 \
    --grad-limit 50 \
    --early-stop-patience "$EARLY_STOP_PATIENCE" \
    --output-model "$MODEL" \
    --output-optimizer "$OPTIMIZER" \
    --output-state "$STATE" \
    --overwrite
else
  STEPS="${STEPS:-3000}"
  echo "== gpt_train (CUDA, $OPTIMIZER_TYPE, $STEPS pasos) =="
  ./target/release/gpt_train \
    --corpus "$CORPUS" \
    --tokenizer "$TOKENIZER" \
    --device cuda \
    --steps "$STEPS" \
    --batch-size 2 \
    --context-length 256 \
    --embedding-dim 128 \
    --num-heads 4 \
    --num-layers 2 \
    --mlp-hidden-dim 256 \
    --max-seq-len 256 \
    --optimizer-type "$OPTIMIZER_TYPE" \
    --validation-samples 2 \
    --grad-limit 50 \
    --early-stop-patience "$EARLY_STOP_PATIENCE" \
    --output-model "$MODEL" \
    --output-optimizer "$OPTIMIZER" \
    --output-state "$STATE" \
    --overwrite
fi

echo "Modelo guardado en: $MODEL"
