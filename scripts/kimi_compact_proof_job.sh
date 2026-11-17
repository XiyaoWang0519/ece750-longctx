#!/usr/bin/env bash
set -euo pipefail
cd "${KIMI_RUN_DIR:?}"
export PYTHONDONTWRITEBYTECODE=1 OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export TMPDIR="$PWD" HF_MODULES_CACHE="$PWD/hf" TRITON_CACHE_DIR="$PWD/triton" TORCHINDUCTOR_CACHE_DIR="$PWD/inductor"
trap 'code=$?; if [ "$code" -ne 0 ]; then printf "FAILED exit=%s\n" "$code" > status; fi' EXIT
printf 'RUNNING\n' > status
sha256sum -c source.sha256 > source-check.txt
nvidia-smi -q > gpu-before.txt
lscpu > cpu.txt
KIMI_PYTHON=/home/group1/ece750-kimi-capacity/.venv/bin/python
env KIMI_TEST_CUDA=1 "$KIMI_PYTHON" -m unittest tests.test_kimi_compact_index > tests.log 2>&1
timeout --signal=TERM --kill-after=30s 1800s "$KIMI_PYTHON" -u bench/kimi_compact_index_proof.py --model-dir /home/group1/ece750-kimi-capacity/models/kimi-linear-bf16-e1df551 --reference-index "${KIMI_REFERENCE_INDEX:-fp32}" --steps "${KIMI_PROOF_STEPS:-6}" --prefix "${KIMI_PREFIX:?}" --output proof.jsonl
sha256sum -c source.sha256 > source-check-after.txt
nvidia-smi -q > gpu-after.txt
printf 'COMPLETE\n' > status
