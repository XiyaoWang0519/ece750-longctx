#!/usr/bin/env bash
# Launch only as: gpu-submit bash /home/group1/.../scripts/kimi_capacity_job.sh
set -euo pipefail
task_repo="$(cd "$(dirname "$0")/.." && pwd)"
: "${KIMI_PYTHON:?Set KIMI_PYTHON to the checked CUDA Python executable}"
: "${KIMI_MODEL_DIR:?Set KIMI_MODEL_DIR to the prepared pinned checkpoint}"
: "${KIMI_TEXT:?Set KIMI_TEXT to the input text file}"
task_runs="${KIMI_RUNS_DIR:-$task_repo/results/kimi-capacity}"
mkdir -p "$task_runs"
# Covers this pilot only; does not kill or alter any other queued group job.
exec 9>"$task_runs/active.lock"
flock -n 9 || { echo 'A Kimi capacity pilot is already active' >&2; exit 75; }
task_run="$(date -u +%Y%m%dT%H%M%SZ)-$$"
task_output="$task_runs/$task_run"
mkdir "$task_output"
printf '%s\n' "RUNNING" > "$task_output/status"
printf '%s\n' "$$" > "$task_output/launcher.pid"
trap 'task_code=$?; if [ "$task_code" -ne 0 ]; then printf "FAILED exit=%s\n" "$task_code" > "$task_output/status"; fi' EXIT
cd "$task_repo"
if [ -f snapshot.sha256 ]; then sha256sum -c snapshot.sha256; fi
task_sources=(bench/kimi_capacity_probe.py kvoffload/kimi_capacity.py)
if [ -f kvoffload/kimi_latent.py ]; then task_sources+=(kvoffload/kimi_latent.py); fi
if [ -f kvoffload/kimi_profiling.py ]; then task_sources+=(kvoffload/kimi_profiling.py); fi
sha256sum "${task_sources[@]}" > "$task_output/source.sha256"
nvidia-smi > "$task_output/nvidia-smi.txt"
nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max \
  --format=csv > "$task_output/nvidia-smi-pcie.csv" 2>&1 || true
"$KIMI_PYTHON" -m pip freeze > "$task_output/environment.txt"
echo "Kimi capacity pilot logs: $task_output"
"$KIMI_PYTHON" -u bench/kimi_capacity_probe.py \
  --model-dir "$KIMI_MODEL_DIR" --text "$KIMI_TEXT" \
  --output "$task_output/events.jsonl" --query-tile 512 --key-tile 4096 \
  "$@" > "$task_output/console.log" 2>&1
printf '%s\n' "COMPLETE" > "$task_output/status"
echo "Capacity pilot complete: $task_output/events.jsonl"
