#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

OUTPUT="${OUTPUT:-data/synthetic.txt}"
COUNT="${COUNT:-200000}"
SEED="${SEED:-42}"
GENERATED="$(mktemp "${TMPDIR:-/tmp}/mygpt_synth.XXXXXX")"
trap 'rm -f "$GENERATED"' EXIT

echo "== synth_data (CPU) =="
./target/release/synth_data \
  --output "$GENERATED" \
  --count "$COUNT" \
  --seed "$SEED" \
  --overwrite

# Las conversaciones curadas (GPU, CUDA, Rust, etc.) van primero para que
# entren en el split de entrenamiento y no solo en validation.
: > "$OUTPUT"
if [ -f data/conversations.txt ]; then
  grep '^<|user|>' data/conversations.txt >> "$OUTPUT" || true
fi
cat "$GENERATED" >> "$OUTPUT"

echo "Generado: $OUTPUT"
