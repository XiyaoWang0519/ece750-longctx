# Where fine10 GPU-only time goes

Written November 24, 2026, **before this run has started**.

In the [final matrix](../kimi-final-matrix-20261123/README.md), fine10 with the paced split gained more than fine10 and the split gained separately. The split also gained more on fine10 (-8.31% and -16.51%) than on the full history (-4.33% and -11.46%), although fine10 keeps about 10% of the tokens. The [fine10 split run](../kimi-retrieval-split-20261123/README.md) found that the GPU-only MLA span fell only from about 22.0 ms to 18.5 ms at 1M, and did not separate selection from gathering.

Reading the code gives a candidate cause. The full-history GPU path copies each tile to the GPU directly from the pinned KV store. The fine10 GPU-only path first copies every selected block into one staging buffer on a single host thread, then transfers that buffer. The split path never does this one-shot copy: its GPU side packs selected runs one tile at a time, and its CPU side reads the store in place.

**If the staging copy is most of fine10's GPU-only time, the split's gain over fine10 comes partly from a slow baseline, not from sharing attention with the CPU.** This run measures that.

## Changes

- **Stage timing.** Profile rounds record `select_score`, `select_d2h`, `gather` and `attention` for the fine10 GPU-only path, and `attention` for the full-history GPU-only path. Timed rounds carry no instrumentation.
- **Synchronized stages.** GPU work is queued, so a host span can charge one stage for another stage's GPU time. Of four profile rounds, two leave the queue alone and two synchronize the GPU before and after each serial stage. The synchronized spans are each stage's own cost.
- **A streamed GPU-only control.** `fine10-runs-gpu` selects the same blocks and runs all attention on the GPU, but packs and transfers the selected runs one tile at a time, as the split's GPU side does. It uses the split code path with a CPU share of zero.

## Cases

One warm-up, 12 randomized timed rounds and four profile rounds at 512K and 1M.

| Path | Host CPUs | GPU tiles | Cases |
|---|---|---|---:|
| Full-history GPU-only | 6, 24 | 32K, plus 16K at 24 | 3 |
| Full-history split | 6, plus a team on CPUs 6-11 | 32K | 1 |
| Fine10 GPU-only, staged gather | 4, 6 | 32K and 16K at 4, 16K at 6 | 3 |
| Fine10 GPU-only, streamed runs | 4, 6 | 32K and 16K at 4, 16K at 6 | 3 |
| Fine10 paced split | 4, 6, plus the team | 16K | 2 |

## Reading

1. **Stages.** Report the median synchronized span of each stage per MLA layer for fine10 GPU-only, next to the full-history `attention` span.
2. **Streamed against staged.** Compare each `fine10-runs-gpu` case with the staged case at the same tile and host size, using the project gates over 12 paired rounds.
3. **Split against the faster GPU-only fine10.** Compare the fastest paced split with the fastest GPU-only fine10 of either kind. This is the split's gain over a GPU-only path that does not pay for the one-shot copy.

The prefixes are reused, so this run is not held out. Fine10 timing has moved by about 20% between jobs, so only same-job comparisons count.

## Pre-run prediction

At 1M, fine10 selects about 105,000 tokens per layer, or about 121 MB of BF16 KV.

| Quantity at 1M, ms per MLA layer | Predicted |
|---|---:|
| `select_score` | 1 |
| `select_d2h` | under 0.5 |
| `gather` | 8 to 12 |
| `attention`, including transfer | 3 |

- **`gather` is the largest stage**, above half of the synchronized MLA time at both lengths.
- **Streaming does not remove the copy.** `fine10-runs-gpu` still copies the same bytes on the host, one tile at a time, overlapped with GPU work. It is predicted to be 0% to 5% faster than the staged path, without passing the Faster gate.
- **The split keeps most of its gain.** Against the faster GPU-only fine10, the paced split is predicted to stay Faster at 1M, by 12% or more.

A `gather` span below a third of the MLA time, or a streamed path more than 10% faster than the staged path, would refute this.

## Result

Course-queue task `b82e21e2-c91d-4226-b33f-bcbfb237f4a7` exited 0. All 82 tests passed on CUDA. All 12 cases completed 12 timed rounds and four profile rounds at both lengths, and both summaries were reproduced from the raw logs.

### Stages

Median synchronized span per MLA layer, four host CPUs.

| Stage | 512K | 1M |
|---|---:|---:|
| Full-history GPU-only `attention`, including transfer | 11.04 ms | 21.64 ms |
| Fine10 `select_score` | 0.43 ms | 0.95 ms |
| Fine10 `select_d2h` | 0.02 ms | 0.03 ms |
| Fine10 `gather` | 4.41 ms | 9.16 ms |
| Fine10 `attention`, including transfer | 1.35 ms | 2.48 ms |
| **Fine10 total** | **6.21 ms** | **12.62 ms** |

**The staging copy is 71% to 73% of fine10's GPU-only MLA time.** Attention on the selected tokens, with its transfer, costs 11% to 12% of the full-history span, as the token count predicts. Selection is under 1 ms.

### Timed rounds

| Case | 512K | 1M |
|---|---:|---:|
| Fastest full-history GPU-only | 1,732.2 ms | 2,908.8 ms |
| Full-history split, 6 host | 1,556.6 ms | 2,499.0 ms |
| Fastest fine10 GPU-only, staged gather | 1,220.9 ms | 1,955.8 ms |
| Fastest fine10 GPU-only, streamed runs | 1,152.1 ms | 1,823.8 ms |
| Fastest fine10 paced split | 1,101.1 ms | 1,687.3 ms |

| Comparison | 512K | 1M |
|---|---|---|
| Streamed vs staged, 32K tile, 4 host | -5.64%, 12/12, Faster | -6.53%, 12/12, Faster |
| Streamed vs staged, 16K tile, 4 host | -3.91%, 12/12, Faster | -6.75%, 12/12, Faster |
| Streamed vs staged, 16K tile, 6 host | -3.72%, 12/12, Faster | -6.77%, 12/12, Faster |
| Paced split vs fastest staged fine10 | -9.79%, 12/12, Faster | -13.72%, 12/12, Faster |
| Paced split vs fastest streamed fine10 | -4.53%, 12/12, Faster | -7.47%, 12/12, Faster |
| Full-history split vs fastest full GPU-only | -10.12%, 12/12, Faster | -14.09%, 12/12, Faster |

Streamed and staged paths at the same tile produced the same logit distance from GPU-only, so the control changes timing and not the selected set.

## Reading

- **The prediction about `gather` held.** It is the largest stage at both lengths.
- **The prediction about streaming was wrong at 1M.** The streamed path was 6.5% to 6.8% faster and passed the Faster gate. It was predicted to gain 0% to 5% without passing.
- **The prediction about the split was wrong.** Against the faster GPU-only fine10, the paced split gained 7.47% at 1M, not 12% or more. About half of the split's gain over the staged path came from avoiding the one-shot copy.
- **The split still adds speed on fine10.** It won every round against both GPU-only paths. The CPU took 27% of the selected tokens at 512K and 33% to 35% at 1M.
- **Fine10 was much faster in this job than in the final matrix.** The same staged case (`fine10-gpu-tile16k-h4`) took 1,955.8 ms at 1M here and 2,833.1 ms there, while full-history GPU-only moved from 3,155.6 ms to 2,908.8 ms. The server's load average was 0.00 when this job was submitted, and the final matrix ran while another user's CPU job was visible. The staging copy is a single host thread's work, so host contention is a candidate cause. This run did not test that.
- **In this job the two gains are less than additive.** At 1M, fine10 saved 953 ms, the exact split saved 410 ms, and the combination saved 1,222 ms. The more-than-additive result in the final matrix depended on that job's slow fine10 baseline.
