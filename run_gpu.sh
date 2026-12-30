#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

OPTIMIZER_TYPE="${OPTIMIZER_TYPE:-muon-adamw}"
RESUME="${RESUME:-0}"

if [ "$RESUME" != "0" ] && [ -n "$RESUME" ]; then
  if [ "$RESUME" = "1" ]; then
    RESUME_MODEL="artifacts/model.bin"
  else
    RESUME_MODEL="$RESUME"
  fi
  # Al reanudar, por defecto se entrena con el doble de pasos (6000).
  STEPS="${STEPS:-6000}"
  echo "== 1/2 gpt_train (CUDA, reanudando desde $RESUME_MODEL, $STEPS pasos) =="
  RESUME="$RESUME_MODEL" STEPS="$STEPS" ./run_gpt_train.sh
  echo "== 2/2 gpt_chat (CUDA, inferencia) =="
else
  STEPS="${STEPS:-3000}"
  echo "== 1/4 synth_data (CPU) =="
  ./run_synth_data.sh

  echo "== 2/4 tokenizer_train (CPU) =="
  ./run_tokenizer_train.sh

  echo "== 3/4 gpt_train (CUDA, $OPTIMIZER_TYPE, $STEPS pasos) =="
  STEPS="$STEPS" OPTIMIZER_TYPE="$OPTIMIZER_TYPE" ./run_gpt_train.sh

  echo "== 4/4 gpt_chat (CUDA, inferencia) =="
fi

./run_infer.sh "¿Qué es una GPU?"
echo "Modelo guardado en: artifacts/model.bin"
