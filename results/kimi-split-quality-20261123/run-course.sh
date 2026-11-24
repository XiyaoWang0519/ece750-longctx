#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
# A redelivered queue entry must not overwrite a finished or running attempt.
if [ -e job.status ]; then
  exit 0
fi
trap 'echo "EXIT $?" > job.status' EXIT
echo RUNNING > job.status
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$PWD" HF_MODULES_CACHE="$PWD/hf" TRITON_CACHE_DIR="$PWD/triton" TORCHINDUCTOR_CACHE_DIR="$PWD/inductor"
export KIMI_NATIVE_DIR="$PWD/native" CC=gcc
python=/home/group1/ece750-kimi-capacity/.venv/bin/python
model=/home/group1/ece750-kimi-capacity/models/kimi-linear-bf16-e1df551
text=/home/group1/ece750-kimi-capacity/data/war_and_peace.txt
sha256sum -c source.sha256 > source-check.txt
nvidia-smi > gpu.txt
lscpu > cpu.txt
gcc --version > compiler.txt
KIMI_TEST_CUDA=1 timeout --signal=TERM --kill-after=30s 360s "$python" -m unittest -v \
  tests.test_kimi_native tests.test_kimi_split tests.test_kimi_split_concurrent \
  tests.test_kimi_prefetch tests.test_kimi_cpu_attention tests.test_kimi_two_ended \
  tests.test_kimi_split_quality > cuda-tests.txt 2>&1
status=0
timeout --signal=TERM --kill-after=30s 6300s "$python" -m bench.kimi_split_quality \
  --model-dir "$model" --text "$text" --reference-protocol reference-protocol.json \
  --output quality.jsonl > quality.txt 2>&1 || status=$?
# A partial record is still summarized, using only fully measured questions.
"$python" -m analysis.kimi_split_quality quality.jsonl --output summary.json > summary.txt 2>&1 \
  || echo "summary failed" > summary.failed
exit "$status"
