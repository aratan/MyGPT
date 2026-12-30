#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

STEPS="${STEPS:-1000}"
BIN="target/release"
DEDUP_CORPUS="$(mktemp "${TMPDIR:-/tmp}/mygpt_tokenizer_corpus.XXXXXX")"
trap 'rm -f "$DEDUP_CORPUS"' EXIT

echo "== 1/4 synth_data (CPU) =="
"$BIN/synth_data" \
  --output data/synthetic.txt \
  --count 200000 \
  --seed 42 \
  --overwrite

echo "== 2/4 tokenizer_train (CPU) =="
awk '!seen[$0]++' data/synthetic.txt > "$DEDUP_CORPUS"
"$BIN/tokenizer_train" \
  --corpus "$DEDUP_CORPUS" \
  --vocab-size 512 \
  --output artifacts/tokenizer.bpe \
  --progress-every 100 \
  --overwrite

echo "== 3/4 gpt_train (CUDA) =="
"$BIN/gpt_train" \
  --corpus data/synthetic.txt \
  --tokenizer artifacts/tokenizer.bpe \
  --device cuda \
  --steps "$STEPS" \
  --batch-size 2 \
  --context-length 64 \
  --embedding-dim 128 \
  --num-heads 4 \
  --num-layers 2 \
  --mlp-hidden-dim 256 \
  --max-seq-len 64 \
  --output-model artifacts/model.bin \
  --output-optimizer artifacts/model_adamw.bin \
  --output-state artifacts/model.bin.data \
  --overwrite

echo "== 4/4 gpt_chat (CUDA, inferencia) =="
"$BIN/gpt_chat" \
  --model artifacts/model.bin \
  --tokenizer artifacts/tokenizer.bpe \
  --device cuda \
  --mode chat \
  --prompt "Hola." \
  --max-tokens 24 \
  --strategy greedy

echo "Modelo guardado en: artifacts/model.bin"
