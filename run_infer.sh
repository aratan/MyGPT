#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

MODEL="${MODEL:-artifacts/model.bin}"
TOKENIZER="${TOKENIZER:-artifacts/tokenizer.bpe}"
PROMPT="${1:-¿Qué es CUDA?}"
MAX_TOKENS="${MAX_TOKENS:-128}"
STRATEGY="${STRATEGY:-greedy}"
TEMPERATURE="${TEMPERATURE:-0.8}"
TOP_K="${TOP_K:-40}"
SEED="${SEED:-42}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1.1}"

echo "== gpt_chat / inferencia (CUDA) =="
echo "Pregunta: $PROMPT"
./target/release/gpt_chat \
  --model "$MODEL" \
  --tokenizer "$TOKENIZER" \
  --device cuda \
  --mode chat \
  --prompt "$PROMPT" \
  --max-tokens "$MAX_TOKENS" \
  --strategy "$STRATEGY" \
  --temperature "$TEMPERATURE" \
  --top-k "$TOP_K" \
  --seed "$SEED" \
  --repetition-penalty "$REPETITION_PENALTY"
