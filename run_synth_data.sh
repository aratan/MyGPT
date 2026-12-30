#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

OUTPUT="${OUTPUT:-data/synthetic.txt}"
COUNT="${COUNT:-200000}"
SEED="${SEED:-42}"

echo "== synth_data (CPU) =="
./target/release/synth_data \
  --output "$OUTPUT" \
  --count "$COUNT" \
  --seed "$SEED" \
  --overwrite

echo "Generado: $OUTPUT"
