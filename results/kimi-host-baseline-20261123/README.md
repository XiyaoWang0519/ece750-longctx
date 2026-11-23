# Fair host-core baseline for GPU-only decode

Written November 23, 2026, **before this run has started**.

Every GPU-only baseline in the [two-ended phase](../../docs/kimi-two-ended-cpu-gpu-20261123.md) and the [fine10 split run](../kimi-retrieval-split-20261123/README.md) ran its host threads on six CPUs. The CPU/GPU split used those six plus a six-core attention team. A GPU-only path has no CPU team, so it could give the host all of the machine. The placement run showed that the host matters: GPU-only became about 15% slower on two CPUs. The October fine10 run used 12 PyTorch threads.

**This run tests whether the reported speedups survive a GPU-only baseline that may use every core.**

## Cases

One warm-up, 12 randomized timed rounds and two instrumented rounds at 512K and 1M.

| Path | Host CPUs | GPU tiles |
|---|---|---|
| Full-history GPU-only | 6, 12, 24 | 32,768 and 16,384 |
| Fine10 GPU-only | 6, 12, 24 | 32,768 and 16,384 |
| `native-full-c2048` | 6, plus a team on CPUs 6-11 | 32,768 |
| `fine10-native-t4k-c1024` | 6, plus a team on CPUs 6-11 | 4,096 |
| `fine10-native-paced-t16k-c1024` | 6, plus a team on CPUs 6-11 | 16,384 |

Host sizes of 12 and 24 use physical cores 0 to 11 and then their SMT siblings.

## Reading

1. **Baseline.** At each length, the fastest median among the six full-history GPU-only cases is the full-history baseline. The fastest among the six fine10 GPU-only cases is the fine10 baseline.
2. **Headline.** `versus_fastest_gpu` compares each split with both baselines using the project gates over 12 paired rounds. **These figures replace the earlier headline if a wider host is faster.**
3. Every case is reported, including any result that weakens the earlier conclusion.

The prefixes are reused, so this run is not held out.

## Result

Job `e3fdeb35` exited 0. All 55 fetched files passed SHA-256 verification, and 80 tests passed on CUDA. Each case ran 12 paired rounds.

**A wider host made GPU-only slightly faster, so the headline gains shrank. All split paths still won 12 of 12 rounds against the fastest full-history GPU-only path.**

| Path | 512K | vs fastest GPU-only | 1M | vs fastest GPU-only |
|---|---:|---:|---:|---:|
| Fastest GPU-only | 1,929.5 ms | | 3,158.6 ms | |
| Fastest fine10 GPU-only | 1,830.1 ms | -5.78%, 11/12, Unclassified | 2,874.7 ms | -8.93%, 12/12, Faster |
| **Full-history split** | **1,850.9 ms** | **-4.89%, 12/12, Faster** | **2,793.4 ms** | **-11.83%, 12/12, Faster** |
| Fine10 two-ended split | 1,747.6 ms | -11.16%, 12/12, Faster | 2,493.3 ms | -20.92%, 12/12, Faster |
| **Fine10 paced split** | **1,705.7 ms** | **-12.56%, 12/12, Faster** | **2,434.5 ms** | **-23.35%, 12/12, Faster** |

The fastest GPU-only path used a 16K GPU tile, with 12 host CPUs at 512K and 24 at 1M. The fastest fine10 GPU-only path used a 16K tile and six host CPUs at both lengths.

**Every GPU-only case, median ms.**

| Path | Tile | 6 CPUs, 512K | 12 | 24 | 6 CPUs, 1M | 12 | 24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full history | 32K | 1,983.4 | 1,984.1 | 1,964.2 | 3,208.9 | 3,196.0 | 3,167.0 |
| Full history | 16K | 1,984.6 | 1,929.5 | 1,930.2 | 3,206.4 | 3,198.8 | 3,158.6 |
| Fine10 | 32K | 1,840.9 | 2,276.1 | 2,448.0 | 2,948.2 | 3,816.3 | 4,279.8 |
| Fine10 | 16K | 1,830.1 | 2,310.3 | 2,475.0 | 2,874.7 | 3,750.8 | 4,278.4 |

**Other paired comparisons.**

| Comparison | 512K | 1M |
|---|---:|---:|
| Full-history split vs fine10 GPU-only | +1.18%, 4/12, Slower | -2.47%, 9/12, Unclassified |
| Fine10 paced split vs fine10 GPU-only | -6.37%, 12/12, Faster | -15.38%, 12/12, Faster |
| Fine10 two-ended split vs fine10 GPU-only | -6.96%, 9/12, Unclassified | -14.53%, 12/12, Faster |
| Fine10 paced split vs full-history split | -8.28%, 12/12, Faster | -12.80%, 12/12, Faster |

**Logits, relative L2 from the six-CPU, 32K-tile GPU-only path.**

| Path | 512K | Top-1 | 1M | Top-1 |
|---|---:|---:|---:|---:|
| Full-history GPU-only, 16K tile | 1.64% | 16/16 | 1.68% | 16/16 |
| Full-history split | 1.94% | 16/16 | 1.95% | 16/16 |
| Fine10 GPU-only, 16K tile | 4.44% | 15/16 | 7.91% | 16/16 |
| Fine10 two-ended split | 4.36% | 15/16 | 8.00% | 16/16 |
| Fine10 paced split | 4.24% | 16/16 | 7.73% | 16/16 |

## Reading

- **The earlier headline is replaced.** The exact split's gain is 4.89% at 512K and 11.83% at 1M, against 7.00% and 12.71% with a six-CPU baseline.
- **Host threads do not change GPU-only logits.** The 32K-tile GPU-only paths were bit-equal at 6, 12 and 24 host CPUs.
- **Fine10 slowed sharply with more host threads.** It took 15% to 33% longer than the control at 12 and 24 CPUs. This run did not find the cause and did not test fewer than six CPUs, so the fine10 baseline may not be at its fastest.
- **The exact split and fine10 alone are close.** The comparison is mixed at 512K and 1M, and the previous job's 512K ordering was reversed, so neither is a clear winner.
- **The combination is fastest.** Choosing the paced variant from two can flatter it slightly. The two-ended variant gives the more cautious -11.16% and -20.92%.
