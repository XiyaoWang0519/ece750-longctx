# Fine10 GPU-only baseline below six host CPUs

Written November 23, 2026, **before this run has started**.

In the [host-core baseline](../kimi-host-baseline-20261123/README.md), fine10 GPU-only was fastest at six host CPUs, the smallest size tested, and 15% to 33% slower at 12 and 24. Its best host size may be below six. If so, the fine10 comparisons in that run used a slow baseline.

## Cases

One warm-up, 12 randomized timed rounds and two instrumented rounds at 512K and 1M.

| Path | Host CPUs | GPU tiles |
|---|---|---|
| `gpu-only` control | 6 | 32,768 |
| Fine10 GPU-only | 1, 2, 3, 4, 6 | 32,768 and 16,384 |
| `fine10-native-t4k-c1024` | 6, plus a team on CPUs 6-11 | 4,096 |
| `fine10-native-paced-t16k-c1024` | 6, plus a team on CPUs 6-11 | 16,384 |

## Reading

1. The fastest median among the ten fine10 GPU-only cases is the fine10 baseline.
2. `versus_fastest_gpu` compares each fine10 split with it, using the project gates over 12 paired rounds.
3. If a host below six CPUs is faster, its comparison replaces the fine10 comparison from the host-core baseline.

The prefixes are reused, so this run is not held out.

## Result

Course-queue task `c3b72eff` exited 0, its 55 fetched files passed their checksums, and 80 CUDA tests passed.

| Path | 512K | 1M |
|---|---:|---:|
| `gpu-only`, 6 host CPUs | 1,935.9 ms | 3,050.3 ms |
| Fine10 GPU, 32K tile, host 1 / 2 / 3 / 4 / 6 | 1,837.6 / 2,062.7 / 2,095.2 / 1,799.0 / 1,807.0 | **2,086.0** / 2,181.9 / 2,187.1 / 2,307.8 / 2,395.9 |
| Fine10 GPU, 16K tile, host 1 / 2 / 3 / 4 / 6 | 2,128.5 / 2,121.4 / 2,124.0 / **1,763.1** / 1,907.8 | 2,099.7 / 2,173.0 / 2,205.2 / 2,188.1 / 2,372.1 |
| Fine10 two-ended split | 1,662.9 ms | 2,086.3 ms |
| Fine10 paced split | 1,681.9 ms | 2,026.5 ms |

Against the fastest fine10 GPU-only case in this job:

| Split | 512K | 1M |
|---|---|---|
| Two-ended | -3.70%, 8/12, Unclassified | +1.29%, 5/12, Slower |
| Paced | -4.44%, 10/12, Unclassified | -1.45%, 6/12, Unclassified |

**Reading.** In this job, the split did not clearly beat the best fine10 GPU-only case at 1M. This job's fine10 timing was also about 20% faster than the jobs before and after it, for identical selected tokens, transfer bytes and logits. The cause was not identified, so its one-host figure should not be used as a stable baseline. The [final same-job matrix](../kimi-final-matrix-20261123/README.md) placed every candidate in the same rounds and supersedes this ranking.
