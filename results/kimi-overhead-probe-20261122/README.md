# Fixed cost of CPU/GPU split decode at 512K

Written November 22, 2026, **before this probe has run on the GPU**. The first section uses archived evidence. The second section freezes how the probe will be read.

## What the archived evidence shows

The [fair-split run](../kimi-fair-split-512k-r2-20261121/result/measure.jsonl) measured Kimi Linear 48B with 16 decode steps, seven MLA layers per step and six CPU threads. Its fixed-share times follow `972.5 ms + 11,892 ms x share`. The 25% and 50% points predict the 12.5% point within 0.23%, so all three paths are CPU-limited.

| Part of the 8.68 ms fixed cost per MLA layer | ms | Evidence |
|---|---:|---|
| Non-MLA model work | 5.03 | Intercept of the older GPU-only length sweep |
| Query transfer and partial merge | 0.52 | November 4 stage spans at 128K with four threads |
| **Not yet explained** | **3.13** | Remainder |

Two explanations fit the 3.2 to 3.5 ms per layer by which the current GPU-only path beats the November 18 path:

- **Hidden host work.** The current path queues transfers asynchronously, so the host can prepare the next layers while the GPU finishes MLA. A CPU-limited split waits for the CPU first, which exposes that host work. November 4 traces show the GPU busy for about 1.5 ms between MLA layers. That leaves about 3.5 ms of the 5.03 ms as possible host-only work.
- **Copy and compute overlap.** The double-buffered path may simply shorten the GPU transfer and compute time, with the 3.13 ms coming from another source such as CPU team startup or memory contention.

CPU thread wake-ups are unlikely to be the main fixed cost. The 25% path made about 137 voluntary context switches per CPU tile, yet halving the tile size doubled the switches and still reduced time by 3.7%. These traces predate the current runtime and used a profiler, so they narrow the search without settling it.

## Probe

[run-course.sh](run-course.sh) reuses the fair-split prefix with SHA-256 `337617b5c185e9de8ac993c840a6cfc9a512d9d62fb7618695921ac5f7ebb785`. It runs one warm-up, six randomized timed rounds and two separately instrumented rounds of each path in [`bench/kimi_overhead_probe.py`](../../bench/kimi_overhead_probe.py):

- GPU-only, the control.
- GPU-only with a forced synchronization after each MLA layer. The added time measures host work the asynchronous path was hiding.
- Fixed CPU shares of 1/128, 1/64, 1/32, 1/16, 3/32, 1/8 and 1/4, which cover the GPU-limited side of the balance point.
- Two-ended scheduling with 1,024- and 2,048-token CPU tiles.

## Frozen reading

`python -m analysis.kimi_overhead_probe measure.jsonl --output summary.json` reports these quantities:

1. `hidden_host_work_ms_per_layer`. At 2 ms or more, hidden host work is a main cause, and the scheduler should stop the CPU early enough for the host to prepare the next layers while the GPU finishes.
2. `fixed_penalty_ms_per_layer`, the fitted cost as the CPU share approaches zero. At or below 1 ms, a balanced split can beat GPU-only at 512K. Above 1 ms, the stage timelines decide what to remove next.
3. The measured two-ended change against GPU-only, using the gates in the [two-ended protocol](../kimi-two-ended-512k-20261122/PROTOCOL.md).

Report every path, including slower ones.

## Result

The probe ran on November 22 (job `0c44579a`, exit 0, 56 CUDA tests passed, [raw record](result/measure.jsonl)). GPU-only took a median of 1,797 ms.

| Frozen quantity | Measured | Reading |
|---|---:|---|
| Hidden host work | 0.19 ms per layer | Below 2 ms, so not the main cause |
| Fixed penalty | 0.71 ms per layer | At or below 1 ms, so a balanced split can beat GPU-only |
| Fitted balance share | 9.34% | Best fitted time 1,774 ms (-1.27%) |

| Path | Median paired change | Faster rounds | Gate |
|---|---:|---:|---|
| Two-ended, 2,048-token CPU tile | +0.04% | 3 of 6 | Tie |
| Two-ended, 1,024-token CPU tile | +0.72% | 1 of 6 | Tie |
| Fixed 3/32 share | -1.37% | 5 of 6 | Unclassified |

The 95% bootstrap interval of the fixed penalty is 0.55 to 0.98 ms per layer. Stage timelines attribute 0.29 ms to moving and merging the CPU partial, about 0.19 ms to lost asynchronous overlap (interval -0.02 to 0.39), 0.04 ms to the query transfer, and leave 0.19 ms unlocated. These parts are estimates that assume no overlap between them.

Split paths differ from GPU-only logits by 1.6% to 1.9% in relative L2, with top-1 agreement on all 16 steps. This has not been shown to be rounding alone.
