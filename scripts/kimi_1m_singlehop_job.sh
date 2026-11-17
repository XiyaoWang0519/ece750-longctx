#!/usr/bin/env bash
set -euo pipefail
: "${KIMI_DIAGNOSTIC_DIR:?Set isolated diagnostic directory}"
: "${KIMI_SNAPSHOT:?Set original frozen snapshot}"
: "${KIMI_MODEL_DIR:?Set fixed checkpoint directory}"
: "${KIMI_TEXT:?Set original corpus}"
: "${KIMI_PYTHON:?Set original CUDA Python}"
cd "$KIMI_DIAGNOSTIC_DIR"
sha256sum -c source.sha256
export TMPDIR="$KIMI_DIAGNOSTIC_DIR"
export PYTHONDONTWRITEBYTECODE=1
export HF_MODULES_CACHE="$KIMI_DIAGNOSTIC_DIR/hf-modules"
export TRITON_CACHE_DIR="$KIMI_DIAGNOSTIC_DIR/triton-cache"
export TORCHINDUCTOR_CACHE_DIR="$KIMI_DIAGNOSTIC_DIR/torchinductor-cache"
export OMP_NUM_THREADS=12
export OPENBLAS_NUM_THREADS=1
test ! -e events.jsonl
printf 'RUNNING\n' > status
trap 'code=$?; if [ "$code" -ne 0 ]; then printf "FAILED exit=%s\n" "$code" > status; fi' EXIT
nvidia-smi > nvidia-smi.txt
"$KIMI_PYTHON" -m pip freeze > environment.txt
timeout --signal=TERM --kill-after=15s 7050s "$KIMI_PYTHON" -u bench/kimi_1m_singlehop_diagnostic.py \
  --snapshot "$KIMI_SNAPSHOT" --model-dir "$KIMI_MODEL_DIR" --text "$KIMI_TEXT" \
  --protocol protocol.json --output events.jsonl
printf 'COMPLETE\n' > status
