#!/usr/bin/env bash
set -euo pipefail
cd "${KIMI_RUN_DIR:?}"
: "${KIMI_RESUME:?}" "${KIMI_ARTIFACT_DIR:?}"
export PYTHONDONTWRITEBYTECODE=1 OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export TMPDIR="$PWD" HF_MODULES_CACHE="$PWD/hf" TRITON_CACHE_DIR="$PWD/triton" TORCHINDUCTOR_CACHE_DIR="$PWD/inductor"
trap 'code=$?; if [ "$code" -ne 0 ]; then printf "FAILED exit=%s\n" "$code" > status; fi' EXIT
printf 'RUNNING\n' > status
sha256sum -c source.sha256 > source-check.txt
nvidia-smi -q > gpu-before.txt
lscpu > cpu.txt
KIMI_PYTHON=/home/group1/ece750-kimi-capacity/.venv/bin/python
"$KIMI_PYTHON" -m unittest tests.test_kimi_expanded_capture > tests.log 2>&1
timeout --signal=TERM --kill-after=30s 18000s "$KIMI_PYTHON" -u bench/kimi_expanded_capture.py --model-dir /home/group1/ece750-kimi-capacity/models/kimi-linear-bf16-e1df551 --corpus /home/group1/ece750-kimi-capacity/data/war_and_peace.txt --artifacts "$KIMI_ARTIFACT_DIR" --output capture.jsonl --name train --lengths 1048064 1048544 --prefill reference --resume "$KIMI_RESUME"
sha256sum -c source.sha256 > source-check-after.txt
nvidia-smi -q > gpu-after.txt
printf 'COMPLETE\n' > status
