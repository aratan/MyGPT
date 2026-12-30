#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

CORPUS="${CORPUS:-data/synthetic.txt}"
OUTPUT="${OUTPUT:-artifacts/tokenizer.bpe}"
VOCAB_SIZE="${VOCAB_SIZE:-512}"
DEDUP_CORPUS="$(mktemp "${TMPDIR:-/tmp}/mygpt_tokenizer_corpus.XXXXXX")"
trap 'rm -f "$DEDUP_CORPUS"' EXIT
awk '!seen[$0]++' "$CORPUS" > "$DEDUP_CORPUS"

echo "== tokenizer_train (CPU) =="
echo "Corpus deduplicado para BPE: $(wc -l < "$DEDUP_CORPUS") líneas"
./target/release/tokenizer_train \
  --corpus "$DEDUP_CORPUS" \
  --vocab-size "$VOCAB_SIZE" \
  --output "$OUTPUT" \
  --progress-every 100 \
  --overwrite

echo "Generado: $OUTPUT"
