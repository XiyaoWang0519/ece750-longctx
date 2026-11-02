#!/usr/bin/env bash
# Detached launcher for the authorized full 2B/32K run. No other GPU process is interrupted.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
exec 9>results/stage2.lock
flock -n 9 || { echo 'This run is already active'; exit 1; }
state() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1" > results/stage2.status; }
finish() {
  local code=$?
  trap - EXIT
  if [ "$code" = 0 ]; then state COMPLETED; else state "FAILED exit=$code"; fi
  printf '%s\n' "$code" > results/stage2.exit
}
trap finish EXIT
state PREFLIGHT
export ECE750_ENV=${ECE750_ENV:-/tmp/$(id -un)/venv}
export HF_HOME=${HF_HOME:-/tmp/$(id -un)/hf}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-10}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-10}
scratch_cache=/tmp/$(id -un)/ece750-cache
export TRITON_CACHE_DIR=$scratch_cache/triton
export TORCHINDUCTOR_CACHE_DIR=$scratch_cache/torchinductor
export CUDA_CACHE_PATH=$scratch_cache/cuda
export XDG_CACHE_HOME=$scratch_cache/xdg
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
"$ECE750_ENV/bin/python" -c 'import torch, transformers; print(torch.__version__, transformers.__version__)'
state WAITING_FOR_GPU
# Low-frequency server-side admission check; the assistant does not poll the run.
for ((attempt=0; attempt<48; attempt++)); do
  active_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
  if [[ ! "$active_pids" =~ [0-9] ]]; then
    state RUNNING
    bash scripts/stage2.sh
    # Fail acceptance if an OOM record was written even though the benchmark process exited 0.
    "$ECE750_ENV/bin/python" - <<'PY'
import json
from pathlib import Path
rows = [json.loads(line) for line in Path('results/results.jsonl').read_text().splitlines()]
decode = [r for r in rows if r['bench'] == 'decode']
ruler = [r for r in rows if r['bench'] == 'ruler']
assert len(decode) == 27, f'expected 27 speed runs, got {len(decode)}'
assert len(ruler) == 18, f'expected 18 accuracy task rows, got {len(ruler)}'
assert all(not r.get('oom') and not r.get('error') and r.get('ms_per_token', 0) > 0 for r in decode)
assert all(r['n'] == 25 and 0 <= r['score'] <= 100 for r in ruler)
assert len({(r['method'], r.get('retrieval_budget')) for r in decode}) == 9
assert len({(r['method'], r.get('retrieval_budget'), r['task']) for r in ruler}) == 18
print('Stage 2 completeness checks passed: 27 speed runs and 18 task scores.')
PY
    exit 0
  fi
  sleep 900
done
echo 'GPU remained occupied for 12 hours; no benchmark was started.' >&2
exit 75
