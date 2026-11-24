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
corpus=/home/group1/ece750-kimi-capacity/data/war_and_peace.txt
sha256sum -c source.sha256 > source-check.txt
nvidia-smi > gpu.txt
lscpu > cpu.txt
KIMI_TEST_CUDA=1 "$python" -m unittest -v tests.test_kimi_split tests.test_kimi_split_concurrent \
  tests.test_kimi_prefetch tests.test_kimi_cpu_attention > cuda-tests.txt 2>&1
"$python" -m bench.kimi_expanded_capture --model-dir "$model" --corpus "$corpus" \
  --artifacts prefix --output capture.jsonl --name train --lengths 32768 131072 \
  --steps 16 --prefill flash_tiled > capture.txt 2>&1
"$python" -m bench.kimi_expanded_measure --model-dir "$model" \
  --prefix prefix/train-32768.pt prefix/train-131072.pt --configs calibration-configs.json \
  --output measure.jsonl --dataset train --threads 6 --steps 16 --repeats 6 --index-format bf16_exact \
  > measure.txt 2>&1
"$python" extract-tokens.py prefix/train-32768.pt prefix/train-131072.pt
