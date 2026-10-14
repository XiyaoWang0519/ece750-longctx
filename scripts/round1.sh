#!/usr/bin/env bash
# Server round 1, run on eceubuntu2 (RTX 2080 Ti) from the repo root:
#   bash scripts/round1.sh            # everything
#   STEPS="pcie cpu" bash scripts/round1.sh
# Long run: start it detached so an ssh drop does not kill it:
#   setsid nohup bash scripts/round1.sh > results/round1.out 2>&1 < /dev/null &
# Uses the Python env in $ECE750_ENV (default ~/ece750-venv); creates it if missing.
# If you already have the env that ran 2B at 128K, point ECE750_ENV at it (or activate it and set ECE750_ENV=none).
# Every step has a timeout and failures do not stop later steps. Results go to results/results.jsonl,
# logs to results/logs/.
set -uo pipefail
cd "$(dirname "$0")/.."
ENV_DIR=${ECE750_ENV:-$HOME/ece750-venv}
STEPS=${STEPS:-"env gdn pcie cpu b1 b2 b3"}
MODEL=${MODEL:-Qwen/Qwen3.5-2B}
CTX=${CTX:-"32768 65536 131072"}
mkdir -p results/logs

echo "== GPU status (check nobody else is running before continuing) =="
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=pid,used_memory --format=csv

if [ "$ENV_DIR" != none ]; then
  # (re)install unless the env can already import torch and transformers (a killed install leaves a venv without torch)
  if ! "$ENV_DIR/bin/python" -c "import torch, transformers" 2>/dev/null; then
    [ -x "$ENV_DIR/bin/python" ] || python3 -m venv "$ENV_DIR"
    "$ENV_DIR/bin/pip" install -q "torch>=2.7" --index-url https://download.pytorch.org/whl/cu126 || { echo "torch install failed"; exit 1; }
    "$ENV_DIR/bin/pip" install -q -r requirements.txt || { echo "requirements install failed"; exit 1; }
  fi
  # shellcheck disable=SC1091
  source "$ENV_DIR/bin/activate"
fi

step() {  # name, timeout, command...
  local name=$1 t=$2; shift 2
  [[ " $STEPS " == *" $name "* ]] || return 0
  echo "== $name ($(date +%T)) =="
  timeout "$t" "$@" 2>&1 | tee "results/logs/$name.$(date +%m%d-%H%M%S).log" | tail -25
  echo "-- $name exit ${PIPESTATUS[0]}"
}

# one package per pip call so one failed build does not take the others down
step env   10m pip install -q flash-linear-attention
step env   10m pip install -q bitsandbytes
# causal-conv1d compiles CUDA code: build against the installed cu126 torch, not a fresh isolated one
# CUDA 12.0's nvcc only accepts g++ < 13; use g++-12 if the server has it
if command -v g++-12 >/dev/null; then export CC=gcc-12 CXX=g++-12 NVCC_CCBIN=g++-12; fi
step env   30m pip install -q --no-build-isolation causal-conv1d
step env   1m  bash -c 'pip freeze | grep -i -E "^(torch|transformers|flash.linear|fla|causal.conv1d|bitsandbytes|triton)" ; nproc; lscpu | grep "Model name"'
step gdn   10m python bench/check_gdn.py
step pcie  5m  python bench/check_pcie.py
step cpu   15m python bench/cpu_attn_micro.py --threads 10
step cpu   20m python bench/cpu_attn_micro.py --threads 10 --keys 32768 65536 131072 --iters 20
bash data/get_text.sh >/dev/null
step b1    60m python bench/run_decode.py --model "$MODEL" --context $CTX --method b1
step b2    60m python bench/run_decode.py --model "$MODEL" --context $CTX --method b2
step b3    60m python bench/run_decode.py --model "$MODEL" --context $CTX --method b3

echo "== summary =="
python scripts/summarize.py
