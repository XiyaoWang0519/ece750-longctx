# Two fine10 optimizations: batched CPU claims and a native copy team

Written November 24, 2026, **before this run has started**.

The [stage runs](../kimi-fine10-stages-20261124/README.md) and the [idle-server matrix](../kimi-final-matrix-r2-20261124/README.md) showed two losses on the fine10 paths.

1. **The CPU team is mostly idle on fine10.** On the full history at 1M, the CPU side computed about 12,000 tokens per ms (19.1% of 1,048,544 tokens in 16.7 ms). On fine10 it computed about 4,600 (33.3% of 104,937 tokens in 7.7 ms). Retrieval cuts the history into runs of 128 tokens. The CPU side called the kernel once per run, and the kernel splits each call into 64-token chunks, so at most two of six threads worked on a short run.
2. **Packing selected runs for the GPU is a single-thread copy.** It is 71% to 73% of fine10's GPU-only MLA time, and most of the GPU side's time in the fine10 split.

## Changes

- **Batched CPU claims (`batch_spans`).** The CPU side passes every run of one claim to the kernel in one call (`kimi_update_spans`). Chunks still never cross a run, so the fold sees the same chunks in the same order. A C test and a unit test found the result bit-identical to one call per run, on one and on several threads.
- **Native copy team (`copy_threads`).** Selected runs are packed by a second native thread team (`kimi_gather`) on the host CPUs, for the staged gather, the streamed GPU-only path and the split's GPU side. The copied bytes are identical.

Both are opt-in. With neither set, every path runs as before.

## Cases

One warm-up, 12 randomized timed rounds and four profile rounds at 512K and 1M. Every fine10 case uses a 16K GPU tile. A copy team of `n` threads always runs with `n` host CPUs.

| Path | Variants |
|---|---|
| Full-history GPU-only, and full-history split | 6 host CPUs, as controls |
| Fine10 GPU-only, staged gather | 1 and 4 host CPUs unchanged. Copy teams of 2, 4 and 6 |
| Fine10 GPU-only, streamed runs | 4 host CPUs: unchanged, and with a copy team of 4 |
| Fine10 paced split | 1 and 4 host CPUs unchanged. Batched claims at 1 and 4. Copy team of 4 alone. Both at 2, 4 and 6. Both with a 2,048-token CPU claim at 4 |

## Reading

Each optimization is compared with the same path, tile and host size without it, using the project gates over 12 paired rounds.

1. **Copy team.** Staged fine10 with a copy team of 4 against staged fine10 on 4 host CPUs. Report the synchronized `gather` span.
2. **Batched claims.** The paced split with batched claims against the paced split, at 1 and at 4 host CPUs. Report the CPU's share and its tokens per ms.
3. **Both.** The fastest optimized split against the fastest optimized GPU-only fine10, and each against full-history GPU-only.

The prefixes are reused, so this run is not held out. Another group's GPU job was running when this job was queued, so the load records in `load-*.txt` decide whether the server was idle during the run.

## Pre-run prediction

At 1M:

| Quantity | Now | Predicted |
|---|---:|---:|
| Staged `gather` span per layer, copy team of 4 | 9.2 ms | 2.5 to 4 ms |
| Staged fine10 GPU-only, total | 1,940 to 1,960 ms on 4 host CPUs | 1,250 to 1,450 ms |
| CPU tokens per ms in the paced split, batched claims | about 4,600 | 8,000 to 12,000 |
| Paced split with both, total | 1,583 ms at best | 1,000 to 1,200 ms |
| Paced split with both against the fastest optimized GPU-only fine10 | | 8% to 16% faster, 12 of 12 |

- **Batched claims alone pass the Faster gate** against the unchanged paced split at 4 host CPUs.
- **The copy team helps GPU-only fine10 more than it helps the split**, because the split's CPU side already skips the copy.

A staged `gather` above 6 ms with four copy threads, or batched claims that do not raise the CPU's tokens per ms by half, would refute the diagnosis.

## Result

Job `dc2a7a6e` waited about 8.5 hours in the queue, started at 05:04 UTC on November 25 and exited 0 at 05:26. All 86 tests passed on CUDA, the source and both prefixes passed their checks, and both summaries reproduce byte for byte with `python3 -m analysis.kimi_merge_probe`. At all three load records, the only processes shown are system services at 0.0% CPU; the load average was 1.02 before the run. `gpu.txt` shows no other GPU process at the start. The copy in this directory was verified against `result.sha256` (`fetch-verify.txt`).

**Each optimization against the same path without it**, 12 paired rounds.

| Change | Path | 512K | 1M |
|---|---|---|---|
| Copy team of 4 | staged fine10 GPU-only, 4 host CPUs | -14.45%, 12/12, Faster | -17.84%, 12/12, Faster |
| Copy team of 4 | streamed fine10 GPU-only, 4 host CPUs | -11.66%, 12/12, Faster | -21.23%, 12/12, Faster |
| Batched claims | paced split, 1 host CPU | -6.97%, 12/12, Faster | -13.57%, 12/12, Faster |
| Batched claims | paced split, 4 host CPUs | -6.37%, 12/12, Faster | -14.46%, 12/12, Faster |
| Copy team of 4 | paced split, 4 host CPUs | -10.37%, 12/12, Faster | -17.75%, 12/12, Faster |
| Both | paced split, 4 host CPUs | -14.62%, 12/12, Faster | -22.99%, 12/12, Faster |

**Fastest paths**, median of 12 rounds.

| Path | 512K | vs full-history GPU-only | 1M | vs full-history GPU-only |
|---|---:|---:|---:|---:|
| Full-history GPU-only | 1,729.0 ms | | 2,911.3 ms | |
| Full-history split, 6 host CPUs | 1,551.4 ms | -10.30%, 12/12 | 2,495.7 ms | -14.27%, 12/12 |
| Fine10 GPU-only, unchanged, best host size (1 CPU, staged) | 1,151.4 ms | | 1,797.1 ms | |
| Fine10 GPU-only with a copy team (streamed runs, 4 threads) | 1,027.0 ms | -40.56%, 12/12 | 1,436.6 ms | -50.65%, 12/12 |
| Fine10 paced split with both changes (4 host CPUs, 2,048-token CPU claims) | 935.6 ms | -45.91%, 12/12 | 1,279.0 ms | -56.07%, 12/12 |

**The fastest split against the fastest GPU-only fine10**: -9.05%, 12/12, Faster at 512K, and -11.01%, 11/12, Unclassified at 1M. Against the fastest staged GPU-only fine10 with a copy team it is -10.00% (12/12) and -20.37% (12/12).

Synchronized stage profile, ms per MLA layer at 1M:

| Case | `gather` or GPU partition | Attention | CPU partition | MLA |
|---|---:|---:|---:|---:|
| Staged fine10, 1 host CPU | 7.97 | 2.44 | | 11.68 |
| Staged fine10, 4 host CPUs | 9.19 | 2.49 | | 12.97 |
| Staged fine10, copy team of 4 | 5.77 | 2.63 | | 9.73 |
| Streamed fine10, copy team of 4 | 6.13 | | | 7.88 |
| Paced split, both changes, 2,048-token claims | 4.46 | | 4.24 | 6.59 |
| Full-history GPU-only | | 21.64 | | 21.86 |

Median CPU rate in the paced split, tokens per ms of CPU partition, with the CPU's median share of the selected history:

| Case | 512K | 1M |
|---|---:|---:|
| 1 host CPU, unchanged | 3,679 (23.5%) | 4,435 (30.4%) |
| 1 host CPU, batched claims | 7,407 (37.4%) | 8,584 (44.3%) |
| 4 host CPUs, unchanged | 3,924 (27.4%) | 4,576 (33.6%) |
| 4 host CPUs, batched claims | 7,383 (37.4%) | 8,680 (46.4%) |
| Full-history split, same team | 11,534 (18.8%) | 12,166 (19.3%) |

The copy team changes no bits: every fine10 GPU-only case is bit-equal to the unchanged staged path, with 16 of 16 top-1 matches. The split cases differ from it by 1.24% to 1.76% relative L2 at 512K and 1.97% to 2.87% at 1M, with 15 or 16 of 16 top-1 matches.

## Reading

Against the pre-run prediction at 1M:

| Quantity | Predicted | Measured |
|---|---:|---:|
| Staged `gather` span, copy team of 4 | 2.5 to 4 ms | 5.77 ms, missed |
| Staged fine10 GPU-only, copy team of 4 | 1,250 to 1,450 ms | 1,607.0 ms, missed. The streamed path with a copy team took 1,436.6 ms |
| CPU tokens per ms, batched claims | 8,000 to 12,000 | 8,680, hit |
| Paced split with both | 1,000 to 1,200 ms | 1,279.0 ms, missed |
| Against the fastest optimized GPU-only fine10 | 8% to 16% faster, 12 of 12 | 11.01% faster, 11 of 12 |

- **Both changes work on `nebula20`.** Every pairing is Faster. Batched claims nearly doubled the CPU's rate at both lengths and both host sizes, so the diagnosis that one kernel call per run starved the team holds.
- **The split still helps fine10 after the copy is fixed.** The gain over the fastest optimized GPU-only fine10 is 9.05% at 512K in every round and 11.01% at 1M in 11 of 12 rounds. The size falls inside the predicted 8% to 16%. The 1M result misses the Faster gate by one round. In that round, round 11, the split took 1,473.7 ms, against 1,273.2 to 1,290.7 ms in the others, while the GPU-only path took 1,435.5 ms. One of its 16 steps took 268.0 ms, against 79 to 85 ms for the rest. It had 30 involuntary context switches, against 17 to 36 in the other rounds, and the other 17 cases in round 11 were within 0.7% of their own medians. The other 11 rounds were 10.16% to 11.41% faster. The stall's cause was not identified.
- **This reverses the rented machine's result.** [Run 18](../kimi-fine10-optimized-runpod-20261124/README.md) found the optimized split 4.40% and 4.62% slower. Its CPU team ran at 2,238 tokens per ms in the fastest split at 1M, against 8,908 here, and took 17.6% of the history instead of 37.1%. Its full-history split also gained only -4.51% at 1M, against -14.27% here. The split's value depends on how fast the CPU team is; the copy team does not remove it on this server.
- **The copy is still the largest fine10 GPU-only stage.** Four copy threads cut the staged `gather` from 9.19 to 5.77 ms per layer, not to the predicted 2.5 to 4 ms. The diagnosis is not refuted, since the refutation line was 6 ms.
- **The copy team helps GPU-only fine10 about as much as it helps the split.** At 512K it helped staged GPU-only more (-14.45% against -10.37%), and at 1M about the same (-17.84% against -17.75%).
- **The full-history controls repeat.** Full-history GPU-only at 1M took 2,911.3 ms, against 2,910.0 ms in job `82f62bc9`, and the full-history split gained 14.27% against 14.00%.
