#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

MODEL="${MODEL:-artifacts/model.bin}"
TOKENIZER="${TOKENIZER:-artifacts/tokenizer.bpe}"
PROMPT="${1:-¿Qué es CUDA?}"
MAX_TOKENS="${MAX_TOKENS:-64}"
STRATEGY="${STRATEGY:-greedy}"

echo "== gpt_chat / inferencia (CUDA) =="
echo "Pregunta: $PROMPT"
./target/release/gpt_chat \
  --model "$MODEL" \
  --tokenizer "$TOKENIZER" \
  --device cuda \
  --mode chat \
  --prompt "$PROMPT" \
  --max-tokens "$MAX_TOKENS" \
  --strategy "$STRATEGY"
