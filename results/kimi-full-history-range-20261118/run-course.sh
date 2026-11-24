#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
trap 'echo "EXIT $?" > job.status' EXIT
echo RUNNING > job.status
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$PWD" HF_MODULES_CACHE="$PWD/hf" TRITON_CACHE_DIR="$PWD/triton" TORCHINDUCTOR_CACHE_DIR="$PWD/inductor"
python=/home/group1/ece750-kimi-capacity/.venv/bin/python
model=/home/group1/ece750-kimi-capacity/models/kimi-linear-bf16-e1df551
sha256sum -c source.sha256 > source-check.txt
sha256sum -c prefix.sha256 > prefix-check.txt
nvidia-smi > gpu.txt
lscpu > cpu.txt
KIMI_TEST_CUDA=1 "$python" -m unittest -v tests.test_kimi_split tests.test_kimi_split_concurrent \
  tests.test_kimi_prefetch tests.test_kimi_cpu_attention > cuda-tests.txt 2>&1
"$python" -m bench.kimi_full_range_compare --model-dir "$model" \
  --prefix train-524288.pt --legacy-split legacy_split.py \
  --output measure.jsonl > measure.txt 2>&1
