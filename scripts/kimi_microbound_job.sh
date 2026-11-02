#!/usr/bin/env bash
set -euo pipefail
task_repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$task_repo"
sha256sum -c snapshot.sha256
task_run="$task_repo/results/microbound/$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$task_run"
printf '%s\n' RUNNING > "$task_run/status"
trap 'task_code=$?; if [ "$task_code" -ne 0 ]; then printf "FAILED exit=%s\n" "$task_code" > "$task_run/status"; fi' EXIT
cp snapshot.sha256 "$task_run/source.sha256"
nvidia-smi > "$task_run/nvidia-smi.txt"
"$KIMI_PYTHON" -m pip freeze > "$task_run/environment.txt"
"$KIMI_PYTHON" -u bench/kimi_microbound_experiment.py --model-dir "$KIMI_MODEL_DIR" \
  --text "$KIMI_TEXT" --output "$task_run/events.jsonl" "$@" > "$task_run/console.log" 2>&1
printf '%s\n' COMPLETE > "$task_run/status"
