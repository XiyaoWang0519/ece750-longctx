#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
stage=$1
scratch=$2
case "$stage" in calibration|validation) ;; *) exit 2 ;; esac
task=$(sed -n 's/^Task ID *: *\([a-f0-9-]*\)$/\1/p' "$root/$stage-submission.txt")
[[ "$task" =~ ^[a-f0-9-]{36}$ ]]
[[ "$scratch" =~ ^/dev/shm/group1-kimi-range-v2-(cal|val)\.[a-zA-Z0-9]{8}$ ]]
ssh -T -S /private/tmp/kimi-range-v2-nebula.sock -o ProxyCommand=false group1@ece-nebula20.eng.uwaterloo.ca \
    "/opt/gpu-queue/venv/bin/python3 - '$scratch' '$task'" < "$root/monitor-course.py" |
    tee -a "$root/$stage-monitor.jsonl"
