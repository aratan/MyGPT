#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

CORPUS="${CORPUS:-data/synthetic.txt}"
OUTPUT="${OUTPUT:-artifacts/tokenizer.bpe}"
VOCAB_SIZE="${VOCAB_SIZE:-512}"

echo "== tokenizer_train (CPU) =="
./target/release/tokenizer_train \
  --corpus "$CORPUS" \
  --vocab-size "$VOCAB_SIZE" \
  --output "$OUTPUT" \
  --progress-every 100 \
  --overwrite

echo "Generado: $OUTPUT"
