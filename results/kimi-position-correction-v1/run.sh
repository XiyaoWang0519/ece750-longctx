#!/usr/bin/env bash
set -euo pipefail
umask 077
trap 'echo "EXIT $?" > job.status' EXIT
echo RUNNING > job.status
export OMP_WAIT_POLICY=PASSIVE MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$PWD" HF_MODULES_CACHE="$PWD/hf" TRITON_CACHE_DIR="$PWD/triton" TORCHINDUCTOR_CACHE_DIR="$PWD/inductor" PYTHONDONTWRITEBYTECODE=1
sha256sum -c source.sha256 > source-check.txt
python=/home/group1/ece750-kimi-capacity/.venv/bin/python
model=/home/group1/ece750-kimi-capacity/models/kimi-linear-bf16-e1df551
"$python" -m bench.kimi_expanded_capture --model-dir "$model" --corpus corpus.txt --artifacts fresh --output capture.jsonl --name fresh --lengths 1048544 --steps 32 --prefill flash_tiled
for threads in 1 2; do
    "$python" -m bench.kimi_expanded_measure --model-dir "$model" --prefix fresh/fresh-1048544.pt --configs config.json --output "t$threads.jsonl" --dataset holdout --predictor predictions.json --threads "$threads" --steps 32 --repeats 6 --index-format bf16_exact
done
"$python" score.py > score.json
