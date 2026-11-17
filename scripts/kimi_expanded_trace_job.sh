#!/usr/bin/env bash
set -euo pipefail
cd "${KIMI_RUN_DIR:?}"
: "${KIMI_PREFIX:?}"
export PYTHONDONTWRITEBYTECODE=1 OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export TMPDIR="$PWD" HF_MODULES_CACHE="$PWD/hf" TRITON_CACHE_DIR="$PWD/triton" TORCHINDUCTOR_CACHE_DIR="$PWD/inductor"
trap 'code=$?; if [ "$code" -ne 0 ]; then printf "FAILED exit=%s\n" "$code" > status; fi' EXIT
printf 'RUNNING\n' > status
sha256sum -c source.sha256 > source-check.txt
nvidia-smi -q > gpu-before.txt
lscpu > cpu.txt
timeout --signal=TERM --kill-after=30s 1200s /home/group1/ece750-kimi-capacity/.venv/bin/python -u bench/kimi_expanded_trace.py --model-dir /home/group1/ece750-kimi-capacity/models/kimi-linear-bf16-e1df551 --index-format "${KIMI_INDEX_FORMAT:-bf16_exact}" --prefix "$KIMI_PREFIX" --output trace.jsonl
sha256sum -c source.sha256 > source-check-after.txt
printf 'COMPLETE\n' > status
