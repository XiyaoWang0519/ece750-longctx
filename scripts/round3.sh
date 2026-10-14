#!/usr/bin/env bash
# Server round 3 on eceubuntu2: 9B with the full-attention KV on the CPU from the first prefill chunk,
# and RULER variable tracking again with a longer answer limit (round 2 cut answers off).
#   bash scripts/round3.sh
#   STEPS="9b" bash scripts/round3.sh
# Same conventions as round1.sh (env in $ECE750_ENV, timeouts, logs in results/logs/).
set -uo pipefail
cd "$(dirname "$0")/.."
ENV_DIR=${ECE750_ENV:-$HOME/ece750-venv}
STEPS=${STEPS:-"9b vt"}
MODEL_9B=${MODEL_9B:-Qwen/Qwen3.5-9B}
mkdir -p results/logs
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
[ "$ENV_DIR" != none ] && source "$ENV_DIR/bin/activate"

step() {
  local name=$1 t=$2; shift 2
  [[ " $STEPS " == *" $name "* ]] || return 0
  echo "== $name: $* ($(date +%T)) =="
  timeout "$t" "$@" 2>&1 | tee "results/logs/$name.$(date +%m%d-%H%M%S).log" | tail -25
  echo "-- $name exit ${PIPESTATUS[0]}"
}
bash data/get_text.sh >/dev/null

# 9B: B1 again now that prefill keeps only the last token's logits (longest context that fits on the GPU)
step 9b 40m python bench/run_decode.py --model "$MODEL_9B" --quant nf4 --context 16384 32768 --method b1
# 9B with KV on the CPU during prefill; chunk 1024 keeps the prefill attention workspace small
step 9b 90m python bench/run_decode.py --model "$MODEL_9B" --quant nf4 --offload-prefill --chunk 1024 \
  --context 32768 65536 131072 --method b2
step 9b 90m python bench/run_decode.py --model "$MODEL_9B" --quant nf4 --offload-prefill --chunk 1024 \
  --context 32768 65536 131072 --method b3

# variable tracking again (answer limit 30 -> 128 tokens); same samples as round 2
for M in Qwen/Qwen3-1.7B Qwen/Qwen3.5-2B; do
  step vt 90m python accuracy/ruler_lite.py eval --model "$M" --lengths 8192 16384 32768 --tasks vt
done

python scripts/summarize.py
