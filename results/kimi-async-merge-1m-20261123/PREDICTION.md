# Predictions for the 1M asynchronous-merge run

Written November 23, 2026, **before job `f602e80b` started**. Its last recorded queue status was `QUEUED` at 06:10:21Z, and no result files had been fetched. This note adds predictions only. The gates and the primary path stay as frozen in the [README](README.md).

## Model

Each of the 112 MLA layers is modeled as:

- GPU time proportional to the tokens the GPU handles.
- CPU time of 1.26 ms start-up plus tokens / 4.63 tokens per us.
- A fixed split cost per layer, calibrated so the model reproduces the measured 512K result of -0.26%.

The start-up time is a fit to CPU partition times in the [overhead probe](../kimi-overhead-probe-20261122/README.md). The CPU rate comes from the 512K two-ended asynchronous path. The GPU's share of 512K decode time is not known exactly, so the range uses 60.7%, 62.0% and 69.3%. The central calibrated split cost is 0.77 ms per layer.

## Predictions for `two-ended-c2048-async`

| Quantity | Low | Central | High |
|---|---:|---:|---:|
| Median reduction against GPU-only | 3.3% | 3.5% | 4.5% |
| CPU token share | 7.8% | 8.0% | 9.0% |
| GPU-only time, 1M / 512K | 1.61 | 1.62 | 1.69 |

The time ratio crosses two runs, so machine drift can move it. The older GPU-only path had a ratio of 1.74.

The gate also requires every one of the 12 rounds to be faster. At 512K this path won 8 of 12 rounds, so a median near 3.5% can still fail the Faster gate.

## What each improvement would be worth at 1M

These are model scenarios and have not been measured.

| Scenario | Predicted reduction, central (range) |
|---|---:|
| Current path, six threads | 3.5% (3.3 to 4.5) |
| Merge cost lowered by 0.2 ms per layer | 4.2% (4.0 to 5.1) |
| Split cost halved | 4.8% (4.6 to 5.9) |
| Split cost removed | 6.1% (5.9 to 7.3) |
| 12 threads running 1.7x faster than six | 7.1% (6.9 to 8.8) |
| 12 threads at 1.7x and split cost halved | 8.5% (8.2 to 10.2) |

## Thread-scaling caveat

The 1.7x speedup is an assumption. In [archived 1M serial runs](../kimi-config-sweep-20261118/run/paths.csv) on the older CPU kernel, an all-CPU decode took 35,287 ms with six threads, 50,461 ms with eight and 55,232 ms with twelve, so more threads were slower. The CPU has two L3 cache domains across 12 cores. One untested explanation is that threads beyond six cross between those domains. Testing this needs a thread-pinning run on the current kernel.

## What would refute the model

- A median reduction below 2% or above 6% at 1M.
- A CPU share outside 6.5% to 10%.

## Outcome

Added after job `f602e80b` finished. The predictions above are unchanged.

| Quantity | Predicted central (range) | Measured |
|---|---:|---:|
| Median reduction against GPU-only | 3.5% (3.3 to 4.5) | 3.52% |
| CPU token share | 8.0% (7.8 to 9.0) | 8.2% |
| GPU-only time, 1M / 512K | 1.62 (1.61 to 1.69) | 1.607 |

Neither refutation condition was met. The time ratio crosses two runs and sits at the low end of its range. The improvement scenarios in this note remain unmeasured.
