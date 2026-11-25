#!/usr/bin/env bash
# The fine10_optimized run of ../kimi-fine10-optimized-20261124 on a rented RunPod
# machine, while that job waits in the nebula20 queue. Same cases, rounds and timeouts.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
if [ -e job.status ]; then
  exit 0
fi
trap 'echo "EXIT $?" > job.status' EXIT
echo RUNNING > job.status
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$PWD" HF_MODULES_CACHE="$PWD/hf" TRITON_CACHE_DIR="$PWD/triton" TORCHINDUCTOR_CACHE_DIR="$PWD/inductor"
export KIMI_NATIVE_DIR="$PWD/native" CC=gcc
# Host slots 0-5 and team slots 6-11 on two quiet CCDs of NUMA node 0, the GPU's node.
export KIMI_CPU_MAP="${KIMI_CPU_MAP:?set KIMI_CPU_MAP}"
python=/root/venv/bin/python
model=/root/model
prefix512=/root/prefix/train-524288.pt
prefix1m=/root/prefix/train-1048544.pt
sha256sum -c source.sha256 > source-check.txt
echo "337617b5c185e9de8ac993c840a6cfc9a512d9d62fb7618695921ac5f7ebb785  $prefix512" | sha256sum -c - > prefix-512k-check.txt
echo "e984b6b7abd0ae341dd3b7cf962378d48a056f80c33f7fa777828706f44cdafe  $prefix1m" | sha256sum -c - > prefix-1m-check.txt
echo "$KIMI_CPU_MAP" > cpu-map.txt
nvidia-smi > gpu.txt
lscpu > cpu.txt
cat /sys/fs/cgroup/cpu.max > cpu-quota.txt 2>&1 || true
gcc --version > compiler.txt
"$python" -m pip freeze > pip-freeze.txt
load() {
  { date -u +%FT%TZ; uptime; "$python" - <<'E'
import os, time
mapped = [int(c) for c in os.environ['KIMI_CPU_MAP'].split(',')]
def snap():
    out = {}
    for line in open('/proc/stat'):
        if line.startswith('cpu') and line[3].isdigit():
            f = line.split(); v = list(map(int, f[1:])); out[int(f[0][3:])] = (sum(v)-v[3]-v[4], sum(v))
    return out
a = snap(); time.sleep(5); b = snap()
busy = {c: 100*(b[c][0]-a[c][0])/max(1, b[c][1]-a[c][1]) for c in a}
print('host-wide busy % on mapped CPUs:', {c: round(busy[c]) for c in mapped})
print('host-wide busy % on their SMT siblings:', {c+128: round(busy[c+128]) for c in mapped})
print('host CPUs above 20% busy:', sum(x > 20 for x in busy.values()), 'of', len(busy))
E
  } > "$1" 2>&1
}
KIMI_TEST_CUDA=1 timeout --signal=TERM --kill-after=30s 360s "$python" -m unittest -v \
  tests.test_kimi_native tests.test_kimi_split tests.test_kimi_split_concurrent \
  tests.test_kimi_prefetch tests.test_kimi_cpu_attention tests.test_kimi_two_ended > cuda-tests.txt 2>&1
load load-before.txt
timeout --signal=TERM --kill-after=30s 1500s "$python" -m bench.kimi_overhead_probe \
  --case-set fine10_optimized --repeats 12 --profile-rounds 4 --model-dir "$model" --prefix "$prefix512" \
  --output measure-512k.jsonl > measure-512k.txt 2>&1
"$python" -m analysis.kimi_merge_probe measure-512k.jsonl --output summary-512k.json > summary-512k.txt 2>&1 \
  || echo "summary failed" > summary-512k.failed
load load-between.txt
timeout --signal=TERM --kill-after=30s 2400s "$python" -m bench.kimi_overhead_probe \
  --case-set fine10_optimized --repeats 12 --profile-rounds 4 --model-dir "$model" --prefix "$prefix1m" \
  --output measure-1m.jsonl > measure-1m.txt 2>&1
load load-after.txt
"$python" -m analysis.kimi_merge_probe measure-1m.jsonl --output summary-1m.json > summary-1m.txt 2>&1 \
  || echo "summary failed" > summary-1m.failed
