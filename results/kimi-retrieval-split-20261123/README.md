# CPU/GPU split on the fine10 retrieved set

Written November 23, 2026, **before this run has started**.

The [two-ended phase](../../docs/kimi-two-ended-cpu-gpu-20261123.md) measured the CPU/GPU split on the full history. The project proposal's design splits attention over the **retrieved** part of the history. This run measures that combination.

## Cases

All cases decode the same 16 teacher-forced steps at 512K and 1M, with one warm-up, 12 randomized timed rounds and two instrumented rounds.

| Case | History | Attention | GPU tile | CPU claim |
|---|---|---|---:|---:|
| `gpu-only` | full | GPU | 32,768 | |
| `gpu-only-tile16k` | full | GPU | 16,384 | |
| `native-full-c2048` | full | two-ended split | 32,768 | 2,048 |
| `fine10-gpu` | fine10 | GPU | 32,768 | |
| `fine10-gpu-tile16k` | fine10 | GPU | 16,384 | |
| `fine10-gpu-tile4k` | fine10 | GPU | 4,096 | |
| `fine10-native-t4k-c1024` | fine10 | two-ended split | 4,096 | 1,024 |
| `fine10-native-paced-t16k-c1024` | fine10 | paced two-ended split | 16,384 | 1,024 |

Split cases use the native kernel with six threads, 64-token chunks and the asynchronous merge. Fine10 keeps about 10% of history blocks. A 32K GPU tile would be a large part of that set, so the split cases use smaller GPU tiles.

## Reading

1. **Goal.** Compare each fine10 split with the fastest fine10 GPU tile, using the project gates over 12 paired rounds.
2. **Retrieval against full history.** Report time, KV bytes moved to the GPU and logit distance from `gpu-only`.
3. **Split numerics.** Report each fine10 split's logit distance from `fine10-gpu`, next to the distance between the fine10 GPU tiles.

The prefixes are reused, so this run is not held out. It measures timing and logit agreement and does not evaluate answer quality.

## Pre-run prediction

**The split is expected to tie or lose on fine10.** Retrieval has already removed most of the work the CPU would take. Assuming attention time scales with the number of tokens, the measured rates give:

| Quantity, ms per MLA layer | 512K | 1M |
|---|---:|---:|
| GPU attention on 10% of history | 1.14 | 2.20 |
| CPU time for the same tokens | 4.68 | 9.06 |
| Ideal balanced partition | 0.92 | 1.77 |
| Saving from balance | 0.22 | 0.43 |
| Measured fixed split cost | 0.71 | 0.71 |
| **Expected net change** | **+0.49** | **+0.28** |

Over 112 layer decodes, that is about 55 ms slower at 512K and 31 ms slower at 1M. The fixed cost was measured on the full history with the PyTorch kernel, and retrieved blocks are fragmented, so the actual cost can differ. A faster split would refute this prediction.

## Result

Job `ed1deb89` exited 0. All 55 fetched files passed SHA-256 verification, and 80 tests passed on CUDA. Each case ran 12 paired rounds.

**The prediction was wrong. The split was faster on fine10 at both lengths.**

| Case | 512K | Logit distance | Top-1 | 1M | Logit distance | Top-1 |
|---|---:|---:|---:|---:|---:|---:|
| `gpu-only` | 1,959.5 ms | | 16/16 | 3,192.1 ms | | 16/16 |
| `gpu-only-tile16k` | 1,939.2 ms | 1.64% | 16/16 | 3,198.4 ms | 1.68% | 16/16 |
| `native-full-c2048` | 1,823.6 ms | 1.90% | 16/16 | 2,790.3 ms | 1.73% | 16/16 |
| `fine10-gpu` | 1,872.6 ms | 4.30% | 15/16 | 2,915.1 ms | 7.93% | 16/16 |
| `fine10-gpu-tile16k` | 1,925.5 ms | 4.44% | 15/16 | 2,858.2 ms | 7.91% | 16/16 |
| `fine10-gpu-tile4k` | 1,999.5 ms | 4.36% | 16/16 | 3,180.1 ms | 8.09% | 16/16 |
| `fine10-native-t4k-c1024` | 1,744.5 ms | 4.37% | 15/16 | 2,565.9 ms | 8.10% | 16/16 |
| `fine10-native-paced-t16k-c1024` | 1,697.1 ms | 4.41% | 16/16 | 2,499.0 ms | 7.91% | 16/16 |

Logit distance is relative L2 from `gpu-only`.

**Each fine10 split against the fastest fine10 GPU tile** (32K at 512K, 16K at 1M).

| Split | 512K | 1M |
|---|---:|---:|
| Two-ended, 4K GPU tile | -6.79%, 11/12, Unclassified | -13.82%, 12/12, Faster |
| Paced, 16K GPU tile | -9.46%, 11/12, Unclassified | -13.49%, 12/12, Faster |

## Reading

- **The prediction's assumption failed.** It assumed fine10 cuts GPU attention to about 10% of the full-history time. At 1M the GPU-only MLA span fell only from about 22.0 ms to 18.5 ms, so the split still had time to save. This run did not separate selection from gathering.
- **The CPU took a large share.** The median CPU share of the selected tokens was 37% to 55%, and each split moved about half the selected KV to the GPU.
- **The split adds little numerical difference.** Against `fine10-gpu`, the two splits differ by 1.27% and 1.40% at 512K and 2.78% and 2.11% at 1M. The GPU tile controls differ by 1.35% and 1.41%, and by 2.16% and 2.48%.
- **These baselines used six host CPUs.** The [host-core baseline run](../kimi-host-baseline-20261123/README.md) checks whether a wider GPU-only host changes these results.
