#!/usr/bin/env bash
# Server round 5 on eceubuntu2: 9B at 128K with offloaded prefill + blockwise GQA prefill attention.
# Round 3 OOMed at 128K on an 872 MiB allocation: transformers' sdpa repeats K/V to all 16 query heads
# (~112K keys x 16 x 256 x 2 B). 64K is rerun with the same flag to see what it does to TTFT.
#   bash scripts/round5.sh
set -uo pipefail
cd "$(dirname "$0")/.."
ENV_DIR=${ECE750_ENV:-$HOME/ece750-venv}
MODEL_9B=${MODEL_9B:-Qwen/Qwen3.5-9B}
mkdir -p results/logs
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
[ "$ENV_DIR" != none ] && source "$ENV_DIR/bin/activate"
bash data/get_text.sh >/dev/null
for m in b2 b3; do
  echo "== 9b $m ($(date +%T)) =="
  timeout 120m python bench/run_decode.py --model "$MODEL_9B" --quant nf4 --offload-prefill --chunk 1024 \
    --blockwise-min-keys 32768 --context 65536 131072 --method $m 2>&1 \
    | tee "results/logs/9b-blockwise-$m.$(date +%m%d-%H%M%S).log" | tail -15
  echo "-- 9b $m exit ${PIPESTATUS[0]}"
done
python scripts/summarize.py
