# Two-ended CPU/GPU decode for Kimi Linear

> **Label: IN REPORT.** Main-line document for the final report. Cite numbers from here, checked against the [evidence map](evidence-map.md). See the [documentation map](../README.md) for labels.

Record of the experiment phase from November 22 to 25, 2026. All measurements ran on the course server `nebula20` through the `gpu-submit` queue, except run 18, which ran on a rented machine with the same GPU while the queue was full.

## Summary

**On an idle server, in one job that timed every candidate in the same shuffled rounds, exact CPU/GPU split decode was 10.33% faster than the fastest GPU-only path at 512K and 14.00% faster at 1M. Fine10 retrieval alone was 32.67% and 38.71% faster. Fine10 with the paced split was 38.07% and 45.64% faster, with a larger logit difference.**

| Method | 512K | Change | 1M | Change | Logit distance, 512K / 1M |
|---|---:|---:|---:|---:|---:|
| Fastest GPU-only | 1,737.1 ms | | 2,910.0 ms | | 1.64% / 0% |
| Fine10 retrieval alone | 1,169.5 ms | -32.67%, 12/12 | 1,783.7 ms | -38.71%, 12/12 | 4.44% / 7.91% |
| **CPU/GPU split, full history** | **1,559.8 ms** | **-10.33%, 12/12** | **2,503.6 ms** | **-14.00%, 12/12** | **1.73% / 1.92%** |
| Fine10 + two-ended split | 1,136.3 ms | -34.63%, 12/12 | 1,649.9 ms | -43.31%, 12/12 | 4.28% / 8.01% |
| **Fine10 + paced split** | **1,075.4 ms** | **-38.07%, 12/12** | **1,582.6 ms** | **-45.64%, 12/12** | **4.28% / 8.19%** |

Times are the median total of 16 decode steps (112 MLA layer decodes), from the [final matrix repeated on an idle server, job `82f62bc9`](../../results/kimi-final-matrix-r2-20261124/README.md). Each row is the fastest case in its family. The fastest GPU-only path used six host CPUs, with a 16K GPU tile at 512K and a 32K tile at 1M. Logit distance is relative L2 from the 32K-tile GPU-only path. Under the project gates, every change above is Faster.

The result offers two operating points:

- **Exact.** Full history with the split uses no retrieval approximation, and gains 10.33% at 512K and 14.00% at 1M.
- **Fastest.** Fine10 with the split gains 38.07% and 45.64%, but its logits move two to five times as far from GPU-only. Most of that gain is retrieval. Over fine10 alone, the paced split adds 7.98% at 512K (12 of 12 rounds) and 11.29% at 1M (11 of 12, Unclassified). With the two optimizations of section 15, the addition is 9.05% and 11.01% over the optimized fine10 GPU-only path on `nebula20`.

**The two gains are less than additive.** At 1M, fine10 saved 1,126 ms, the exact split saved 406 ms, and the combination saved 1,328 ms.

**These figures replace the November 23 headline.** The [first final matrix](../../results/kimi-final-matrix-20261123/README.md) reported 4.33% and 11.46% for the exact split, 5.77% and 10.37% for fine10 alone, and 13.63% and 23.08% for the combination. It ran while another user's CPU job was visible on the server. Its fine10 GPU-only paths on four and six host CPUs were preempted 921 to 9,390 times per trajectory, against 23 to 75 in the repeat. The same fine10 work, with the same selected tokens and logit hash, took 2,833.1 ms at 1M there and 1,942.4 ms in the repeat.

**Fine10 is sensitive to host contention because most of its GPU-only time is a host copy.** A stage profile found that 71% to 73% of fine10's GPU-only MLA time copies the selected blocks into a staging buffer on one host thread. Attention on the selected tokens, with its transfer, costs 11% to 12% of the full-history time. See sections [13](#13-where-fine10-gpu-only-time-goes) and [14](#14-final-matrix-on-an-idle-server).

**With a parallel copy and batched CPU claims, the split still helps fine10 on `nebula20`.** Two engineering changes followed the stage profile: a native thread team for the staging copy, and one kernel call per CPU claim instead of one per selected run. On `nebula20` both passed the Faster gate in every pairing. With both, the fastest fine10 split took 935.6 ms at 512K and 1,279.0 ms at 1M, 45.91% and 56.07% faster than full-history GPU-only, and 9.05% (12/12) and 11.01% (11/12) faster than the fastest fine10 GPU-only path with the copy team. On a rented machine with the same GPU and a CPU team at a quarter to two fifths of `nebula20`'s rate, the same split was 4.40% and 4.62% slower than fine10 GPU-only. The split's gain on fine10 depends on the CPU team's speed. See [section 15](#15-parallel-copy-and-batched-cpu-claims).

Three changes produced the split result:

1. **Two-ended claiming.** The CPU claims history from the front and the GPU claims from the back until they meet. No CPU share is configured, so the balance point is found at run time in every layer.
2. **An asynchronous merge.** The CPU partial reaches the GPU through a non-blocking copy, so the host does not wait for queued GPU work.
3. **A native CPU kernel.** A C and AVX-512 kernel runs the CPU side 2.85 times as fast as PyTorch at six threads in the same run. The CPU's share of the history rose from about 8% to about 19%.

The best configuration of the server's 12 cores is **six cores for the CPU attention team and six for the host threads that drive the GPU**.

Open after this phase:

- **Numerical equivalence.** Full-history split logits differ from GPU-only by 1.6% to 2.0% in relative L2. Regrouping the same GPU-only sum moves them by 1.3% to 1.7%. The full-history paths chose the same top-1 token on 16 of 16 teacher-forced steps. No high-precision reference has been computed.
- **A held-out configuration.** The project owner waived the fresh-prefix rule for this phase, so the final configuration was chosen and reported on the same 512K and 1M prefixes.
- **Answer quality at long context.** All four paths answered 24 of 24 synthetic questions correctly at 128K, so that test found no loss and leaves them unranked. 512K and 1M are untested. See [section 12](#12-answer-quality-at-128k).
  - *Update, November 24, 2026:* 512K and 1M have since been tested in jobs `ed2b47e5` and `7cb908b3`. No faster path answered fewer of 24 questions than GPU-only at either length, and the exact split matched GPU-only on every question. See the [quality status page](quality-status.md).
- **The proposal's sparsity question.** The proposal asked whether a hybrid model is more or less sensitive to KV sparsification than a standard-attention model. That comparison was not run and remains future work.

## Question

Kimi Linear 48B runs seven MLA layers per decode step. Each one attends over the full history. With the compressed KV stored on the CPU, the GPU path must move that history over PCIe before it can compute. The CPU can compute on the same history in place.

The goal is the balance point where

`CPU compute time = KV transfer time + GPU compute time`.

For one layer, with CPU share `s`:

`T(s) = A + max(Bg(1 - s), Bc * s)`

`A` is the fixed cost of a layer, `Bg` is the GPU path's time for the whole history, including transfer, and `Bc` is the CPU's time for the whole history. The ideal share is `Bg / (Bg + Bc)`, and the ideal partition time is `Bg * Bc / (Bg + Bc)`. Guessing `s` in advance is fragile because `Bg` and `Bc` change with context length, thread count and machine state.

## Method

### Scheduling

| Schedule | Behavior |
|---|---|
| `fixed` | The CPU takes a configured share of the history. |
| `two_ended` | The CPU claims 2,048-token tiles from the front and the GPU claims tiles from the back until they meet. |
| `two_ended_paced` | Same claims, but each GPU claim is sized from the rates measured in the current layer so both sides are predicted to finish together. |

Both sides compute attention in FP32 over BF16 history. Their partial results are merged with an LSE merge, and the result is rounded back to BF16.

### Asynchronous merge

A blocking `.to(device)` of the CPU partial makes the host wait for all queued GPU work. With `split_async_merge`, the partial moves through reusable pinned buffers with a non-blocking copy, and the merge is queued behind running GPU work.

### Native CPU kernel

[`kvoffload/kimi_cpu_kernel.c`](../../kvoffload/kimi_cpu_kernel.c) changes the unit of parallel work:

- Each thread claims a small chunk of history and computes it from start to finish. The PyTorch path runs about a dozen separate parallel operations per CPU tile.
- BF16 values are widened to FP32 sixteen at a time.
- Scores and numerators use a 12-by-2-vector register-blocked kernel with fused multiply-add.
- Chunk results fold in chunk order, in parallel across columns, so **the output does not depend on the thread count or claim timing**.
- The claim counter and barrier sit on separate cache lines from the read-only job description.

[`kvoffload/kimi_native.py`](../../kvoffload/kimi_native.py) builds the kernel for the running machine and calls it through `ctypes`. An explicitly requested native kernel never falls back to PyTorch, so a failed build cannot silently change what an experiment measures.

## Setup

| Item | Value |
|---|---|
| Model | `moonshotai/Kimi-Linear-48B-A3B-Instruct`, revision `e1df551a447157d4658b573f9a695d57658590e9`, BF16, batch 1 |
| MLA shape | 32 heads, latent rank 512, shared rank 64 |
| CPU | AMD Threadripper PRO 9945WX, 12 cores, 24 threads, two L3 domains, AVX-512 with BF16 |
| GPU | NVIDIA RTX PRO 6000, 96 GB, driver 595.45.04 |
| Software | PyTorch 2.14.0 (CUDA 13.2), GCC 13.3 |
| 512K prefix | SHA-256 `337617b5c185e9de8ac993c840a6cfc9a512d9d62fb7618695921ac5f7ebb785` |
| 1M prefix | 1,048,544 tokens, SHA-256 `e984b6b7abd0ae341dd3b7cf962378d48a056f80c33f7fa777828706f44cdafe` |
| Decode | 16 teacher-forced steps, 7 MLA layers per step |
| CPU claim | 2,048 tokens |

Each path ran one warm-up, then randomized timed rounds, then instrumented rounds that do not enter any timing comparison. The overhead probe used 6 timed rounds. All later runs used 12.

### Project gates

A candidate is compared with its control round by round.

| Gate | Condition |
|---|---|
| Faster | Faster in every round, with a median reduction above 3% |
| Small gain | Faster in every round, with a median reduction of 3% or less |
| Tie | Median change within ±1%, without being faster in every round |
| Slower | Median change above +1% |
| Unclassified | Anything else |

## Runs

| # | Run | Job | Question | Outcome |
|---:|---|---|---|---|
| 1 | [Overhead probe](../../results/kimi-overhead-probe-20261122/README.md) | `0c44579a` | What is the fixed cost of splitting? | 0.71 ms per layer. Two-ended tied GPU-only at 512K. |
| 2 | [Async merge, 512K](../../results/kimi-async-merge-20261123/README.md) | `763ae041` | Does a non-blocking merge remove that cost? | Bit-identical and slightly faster than blocking, still a tie. |
| 3 | [Async merge, 1M](../../results/kimi-async-merge-1m-20261123/README.md) | `f602e80b` | Does the CPU's saving grow with context? | -3.52%, 12/12, Faster. Matched the written prediction. |
| 4 | [Native kernel, first package](../../results/kimi-native-cpu-20261123/README.md) | `a3f7afab` | | Cancelled in the queue. No measurements. |
| 5 | [Native kernel r2](../../results/kimi-native-cpu-r2-20261123/README.md) | `e9539010` | Is a coarse-grained kernel faster? | Not yet: 7.6% slower than PyTorch at six threads. |
| 6 | [Native kernel r3](../../results/kimi-native-cpu-r3-20261123/README.md) | `064068c6` | Does rewriting the hot paths help? | 2.85x on the CPU. -5.75% at 512K, -10.18% at 1M. |
| 7 | [Thread teams](../../results/kimi-native-teams-20261123/README.md) | `02c59489` | Do more threads or smaller chunks help? | Six threads and chunk 64 are best. More threads hurt. |
| 8 | [Host and team placement](../../results/kimi-native-hosts-20261123/README.md) | `de45a166` | Was the slowdown core contention? | Yes for the partition time. Six and six is the best split. |
| 9 | [Rounding control](../../results/kimi-rounding-control-20261123/README.md) | `56ee7390` | Which GPU tile is fastest, and how large is rounding drift? | -7.00% and -12.71% against the fastest six-CPU GPU tile. |
| 10 | [Fine10 split](../../results/kimi-retrieval-split-20261123/README.md) | `ed1deb89` | Does the split help on the retrieved set? | Yes. The written prediction of a tie or loss was wrong. |
| 11 | [Host-core baseline](../../results/kimi-host-baseline-20261123/README.md) | `e3fdeb35` | Do the gains survive a GPU-only baseline with every core? | Yes, smaller. Superseded by run 14. |
| 12 | [Fine10 host sizes](../../results/kimi-fine10-hosts-20261123/README.md) | `c3b72eff` | Is fine10 faster on fewer host CPUs? | In this job, yes, and the split no longer clearly beat it at 1M. Did not repeat. |
| 13 | [Answer quality](../../results/kimi-split-quality-20261123/README.md) | `3f0ee291` | Do the paths change answers? | All four paths 24/24 at 128K. |
| 14 | [Final same-job matrix](../../results/kimi-final-matrix-20261123/README.md) | `a71d3a4a` | Which path wins when all run in the same rounds? | Superseded by run 17. It ran while another user's CPU job was visible. |
| 15 | [Fine10 stages](../../results/kimi-fine10-stages-20261124/README.md) | `b82e21e2` | Where does fine10 GPU-only time go? | 71% to 73% is a one-thread host copy. Fine10 was about 30% faster than in run 14. |
| 16 | [Fine10 stages, repeat](../../results/kimi-fine10-stages-r2-20261124/README.md) | `81ff0768` | Was run 15's fine10 timing a one-off? | No. Every case repeated within 1%. |
| 17 | [Final matrix on an idle server](../../results/kimi-final-matrix-r2-20261124/README.md) | `82f62bc9` | What does the full matrix measure without host contention? | **These are the headline figures.** |
| 18 | [Parallel copy and batched claims, rented machine](../../results/kimi-fine10-optimized-runpod-20261124/README.md) | RunPod pod `8cgdgfouxtst55` | Does the split still help fine10 once the copy is fixed? | Both changes are Faster. The optimized split is 4.4% to 4.6% slower than optimized fine10 GPU-only. |
| 19 | [Same cases on `nebula20`](../../results/kimi-fine10-optimized-20261124/README.md) | `dc2a7a6e` | Does run 18 hold on the course server? | No. Both changes are Faster, and the optimized split is 9.05% (12/12) and 11.01% (11/12) faster than optimized fine10 GPU-only. |

## Results

### 1. The fixed cost of splitting

The [overhead probe](../../results/kimi-overhead-probe-20261122/README.md#result) measured a fixed penalty of **0.71 ms per MLA layer** (95% bootstrap interval 0.55 to 0.98). Moving and merging the CPU partial accounts for 0.29 ms, lost asynchronous overlap for about 0.19 ms and the query transfer for 0.04 ms. About 0.19 ms is unlocated. These parts assume no overlap between them.

This corrected an earlier written expectation that two-ended decode would be 17% to 22% slower at 512K. That estimate applied the intercept of the CPU-limited branch to the GPU-limited side. The measured two-ended change was +0.04%.

### 2. Asynchronous merge at 512K

| Path | Blocking vs GPU-only | Async vs GPU-only | Async gate |
|---|---:|---:|---|
| Fixed 1/128 | +6.08% | +1.80% | Slower |
| Fixed 3/32 | +3.57% | +4.99% | Slower |
| Two-ended | +0.39% | -0.26% | Tie |
| Paced two-ended | +0.73% | +0.01% | Tie |

Both asynchronous fixed-share paths were bit-identical to their blocking versions. No path beat GPU-only at 512K with the PyTorch CPU kernel.

### 3. Longer context at 1M

The CPU's saving grows with context length while the fixed cost does not. Before the run we predicted a 3.5% reduction (range 3.3% to 4.5%) and an 8.0% CPU share.

| Quantity | Predicted | Measured |
|---|---:|---:|
| Median reduction | 3.5% | 3.52% |
| CPU token share | 8.0% | 8.2% |

Two-ended decode with the async merge took 3,084 ms against 3,183 ms for GPU-only, **-3.52%** (95% interval -3.98% to -3.05%), faster in all 12 rounds. At this point the CPU was the limiting resource.

### 4. Native CPU kernel

The first working version (r2) was **not** faster. At its default 256-token chunk it took 28.98 ms against 26.94 ms for six-thread PyTorch, and one thread took 110 ms against 88 ms. r3 rewrote the hot paths.

**CPU only, 131,072 tokens, median of 15 rounds (r3).**

| Threads | PyTorch | Native, chunk 128 | Speedup |
|---:|---:|---:|---:|
| 1 | 94.96 ms | 45.69 ms | 2.08x |
| 2 | 61.66 ms | 24.28 ms | 2.54x |
| 4 | 42.38 ms | 14.60 ms | 2.90x |
| 6 | 33.20 ms | 11.65 ms | 2.85x |
| 8 | not run | 10.57 ms | |
| 11 | not run | 8.97 ms | |

At six threads, chunks of 32, 64, 256 and 512 tokens took 12.21, **11.13**, 13.32 and 15.18 ms. Native output was identical across thread counts and within 7.1e-7 relative L2 of PyTorch at chunk 128.

**The 2.85x figure is a within-run ratio.** Six-thread PyTorch took 26.94 ms in r2 and 33.20 ms in r3. Against the faster r2 value, r3's 11.65 ms is 2.31 times as fast.

**End to end (r3), 12 paired rounds.**

| Context | GPU-only | PyTorch two-ended | Native two-ended | Native vs GPU-only |
|---|---:|---:|---:|---:|
| 512K | 1,954.5 ms | 1,933.4 ms | 1,843.1 ms | -5.75%, 12/12, Faster |
| 1M | 3,205.9 ms | 3,094.7 ms | 2,884.7 ms | -10.18%, 12/12, Faster |

The CPU's median token share rose from about 8% to 16.4%.

### 5. Thread count and chunk size

| Case | 512K | vs GPU-only | 1M | vs GPU-only |
|---|---:|---:|---:|---:|
| GPU-only | 1,976.4 ms | | 3,199.2 ms | |
| 6 threads, chunk 128 | 1,852.2 ms | -6.22%, 12/12 | 2,860.9 ms | -10.65%, 12/12 |
| **6 threads, chunk 64** | **1,824.5 ms** | **-8.08%, 12/12** | **2,783.6 ms** | **-13.05%, 12/12** |
| 8 threads, chunk 64 | 1,940.5 ms | -1.90%, 10/12 | 2,968.2 ms | -7.09%, 12/12 |
| 11 threads, chunk 64 | 2,437.7 ms | +22.81%, 0/12 | 3,798.6 ms | +17.95%, 2/12 |
| 11 threads, chunk 128 | 2,482.9 ms | +25.69%, 0/12 | 3,946.8 ms | +22.63%, 0/12 |

More threads were faster on the CPU alone and slower in the full decode.

### 6. Host and team placement

Teams above six threads shared CPUs 1 to 5 with the host threads that drive the GPU. This run placed each side on its own cores.

| Case | Team CPUs | Host CPUs | 512K | vs GPU-only | 1M | vs GPU-only |
|---|---|---|---:|---:|---:|---:|
| GPU-only | none | 0-5 | 1,966.9 ms | | 3,211.4 ms | |
| GPU-only | none | 0-1 | 2,303.8 ms | +15.79%, 5/12 | 3,714.6 ms | +15.28%, 2/12 |
| **6 threads** | **6-11** | **0-5** | **1,828.0 ms** | **-8.07%, 11/12** | **2,778.3 ms** | **-13.33%, 12/12** |
| 6 threads | 6-11 | 0-1 | 2,058.7 ms | +4.13%, 5/12 | 3,374.5 ms | +4.94%, 2/12 |
| 8 threads | 6-11, 4-5 | 0-3 | 1,891.2 ms | -4.69%, 8/12 | 3,061.9 ms | -5.15%, 10/12 |
| 10 threads | 6-11, 2-5 | 0-1 | 2,197.8 ms | +11.41%, 2/12 | 3,319.4 ms | +2.61%, 4/12 |
| 11 threads | 6-11, 1-5 | 0 | 2,195.7 ms | +10.90%, 3/12 | 3,332.9 ms | +3.56%, 3/12 |

- **Contention explained the slow partitions.** With separate cores, the 11-thread 1M CPU partition fell from 27.5 ms to 16.9 ms.
- **The host needs its cores.** GPU-only became about 15% slower on two host CPUs, so larger CPU teams lose more outside attention than they gain inside it.
- **Six and six repeated across runs.** It measured -8.08% then -8.07% at 512K, and -13.05% then -13.33% at 1M. The 512K result in this run is Unclassified under the gates because 1 of 12 rounds was slower.

### 7. Fair baseline and rounding control

The earlier control used a 32K GPU tile. This run tested whether another tile is faster, and how far logits move when only the grouping of the same sum changes.

| Baseline | 512K baseline | Split change | 1M baseline | Split change |
|---|---:|---:|---:|---:|
| **GPU tile 16,384 (fastest)** | **1,941.1 ms** | **-7.00%, 12/12, Faster** | **3,190.6 ms** | **-12.71%, 12/12, Faster** |
| GPU tile 32,768 | 1,967.0 ms | -7.69%, 12/12, Faster | 3,208.9 ms | -13.10%, 12/12, Faster |
| GPU tile 65,536 | 2,002.9 ms | -9.53%, 12/12, Faster | 3,216.9 ms | -13.44%, 12/12, Faster |

Both this job and the placement job ran the CPU team on CPUs 6 to 11 and the host on CPUs 0 to 5. The placement job measured the same configuration at 1,828.0 ms and 2,778.3 ms, against 1,810.2 ms and 2,791.0 ms here. Every GPU-only baseline up to this point used six host CPUs, so these figures are **superseded** by section 9.

### 8. Split on the fine10 retrieved set

The proposal's design splits attention over the retrieved part of the history, so [job `ed1deb89`](../../results/kimi-retrieval-split-20261123/README.md) measured that combination with the same selected tokens on each path.

| Path | 512K | 1M | Logit distance from GPU-only |
|---|---:|---:|---:|
| Fine10 GPU, 32K tile | 1,872.6 ms | 2,915.1 ms | 4.30% / 7.93% |
| Fine10 GPU, 16K tile | 1,925.5 ms | 2,858.2 ms | 4.44% / 7.91% |
| Fine10 GPU, 4K tile | 1,999.5 ms | 3,180.1 ms | 4.36% / 8.09% |
| Fine10 two-ended split, 4K tile | 1,744.5 ms | 2,565.9 ms | 4.37% / 8.10% |
| Fine10 paced split, 16K tile | 1,697.1 ms | 2,499.0 ms | 4.41% / 7.91% |

**The pre-run prediction was wrong.** We expected a tie or loss, because we assumed fine10 reduces GPU attention time to about 10% of full history. At 1M, the GPU-only MLA span fell only from about 22.0 ms to 18.5 ms. Much of fine10's time is therefore outside the attention sum on the selected tokens. This run did not separate selection from gathering. The split still had time to save, and the CPU took 37% to 55% of the selected tokens.

### 9. Fair host-core baseline

The figures in this section are superseded by [section 11](#11-final-same-job-matrix). They are kept because they show why the host size matters.

A GPU-only path has no CPU team, so it could use cores that the split path gives to that team. [Job `e3fdeb35`](../../results/kimi-host-baseline-20261123/README.md) gave each GPU-only path 6, 12 and 24 host CPUs at two GPU tiles.

| Path, 16K GPU tile | 6 host CPUs | 12 | 24 |
|---|---:|---:|---:|
| Full history GPU-only, 512K | 1,984.6 ms | **1,929.5 ms** | 1,930.2 ms |
| Full history GPU-only, 1M | 3,206.4 ms | 3,198.8 ms | **3,158.6 ms** |
| Fine10 GPU-only, 512K | **1,830.1 ms** | 2,310.3 ms | 2,475.0 ms |
| Fine10 GPU-only, 1M | **2,874.7 ms** | 3,750.8 ms | 4,278.4 ms |

- **More host cores helped GPU-only by 1% to 3%.** That reduced the split's gain from 7.00% to 4.89% at 512K and from 12.71% to 11.83% at 1M. The paired wins stayed at 12 of 12.
- **Fine10 got much slower with more host threads.** This run did not find the cause, and it did not test fewer than six. Sections 10 and 11 test smaller hosts.
- **Exact split and fine10 alone are close.** Against fine10 GPU-only, the full-history split was +1.18% at 512K (faster in 4 of 12 rounds) and -2.47% at 1M (9 of 12). Neither result is a clear win, and the previous job's ordering at 512K was reversed.
- **The combination is fastest.** Fine10 with the paced split beat fine10 alone by 6.37% at 512K and 15.38% at 1M, and beat the exact split by 8.28% and 12.80%, each in 12 of 12 rounds.

Choosing the paced split from two split variants on these prefixes can flatter it slightly. The two-ended variant gives the more cautious combined figures: -11.16% and -20.92%.

### 10. Fine10 on fewer host CPUs

[Job `c3b72eff`](../../results/kimi-fine10-hosts-20261123/README.md) tested fine10 GPU-only on 1, 2, 3, 4 and 6 host CPUs at two GPU tiles.

| | 512K | 1M |
|---|---:|---:|
| Full-history GPU-only, 6 host CPUs | 1,935.9 ms | 3,050.3 ms |
| Fastest fine10 GPU-only | 1,763.1 ms (16K tile, 4 host) | 2,086.0 ms (32K tile, 1 host) |
| Fine10 two-ended split | 1,662.9 ms | 2,086.3 ms |
| Fine10 paced split | 1,681.9 ms | 2,026.5 ms |

Against the fastest fine10 GPU-only case, neither split clearly won at 1M: two-ended was +1.29% (5/12, Slower) and paced was -1.45% (6/12, Unclassified). At 512K they were -3.70% (8/12) and -4.44% (10/12), both Unclassified.

This job's fine10 timing was about 20% faster than the jobs on either side of it, which is why the next run put every candidate in one job.

### 11. Final same-job matrix

The figures in this section are superseded by [section 14](#14-final-matrix-on-an-idle-server). They were measured while another user's CPU job was visible on the server.

[Job `a71d3a4a`](../../results/kimi-final-matrix-20261123/README.md) timed 24 cases in the same 12 shuffled rounds at each length. The reading was written before the run.

| Comparison, fastest case in each family | 512K | 1M |
|---|---|---|
| Exact split vs full-history GPU-only | -4.33%, 11/12, Unclassified | **-11.46%, 12/12, Faster** |
| Fine10 GPU-only vs full-history GPU-only | -5.77%, 9/12, Unclassified | **-10.37%, 12/12, Faster** |
| Fine10 paced split vs fine10 GPU-only | -8.31%, 11/12, Unclassified | **-16.51%, 12/12, Faster** |
| Fine10 paced split vs full-history GPU-only | **-13.63%, 12/12, Faster** | **-23.08%, 12/12, Faster** |
| Fine10 GPU-only vs exact split | -1.38%, 7/12, Unclassified | +0.78%, 5/12, Tie |

- **The exact split and fine10 alone are about equally fast.** The exact split reaches that speed without a retrieval approximation.
- **Retrieval and the split stack in this job.** The combination is the fastest path at both lengths.
- **The two-ended variant is close.** It gives the more cautious combined figures of -12.42% and -22.07%, in 12 of 12 rounds.

**Stability across jobs.** Three jobs ran fine10 GPU-only with a 16K tile on six host CPUs. At 1M they selected the same 11,752,888 tokens, transferred the same bytes and produced the same logit hash, so the work was identical. Their times differ:

| Job | Full GPU-only, 6 host | Fine10 GPU-only, 16K, 6 host | Fine10 paced split, 6 host | Split vs fine10, same host |
|---|---:|---:|---:|---:|
| `e3fdeb35` | 3,208.9 ms | 2,874.7 ms | 2,434.5 ms | -15.38%, 12/12 |
| `c3b72eff` | 3,050.3 ms | 2,372.1 ms | 2,026.5 ms | -14.12%, 12/12 |
| `a71d3a4a` | 3,174.3 ms | 2,960.4 ms | 2,451.8 ms | -17.78%, 12/12 |

At 512K, the same comparison was -6.37%, -12.59% and -9.05%, also 12 of 12 each. So at equal host size, the split's gain over fine10 repeated in all three jobs. The fastest host size for fine10 did not: one host CPU took 2,086.0 ms in `c3b72eff` and 3,169.8 ms in `a71d3a4a`. The cause of the job-to-job movement was not identified. A read-only check during these runs showed another user's CPU job using about 3.3 cores, but no run isolated it as the cause.

### 12. Answer quality at 128K

[Job `3f0ee291`](../../results/kimi-split-quality-20261123/README.md) ran 24 synthetic questions (12 needle, 12 two-hop) with one shared prefill per question, then free-running greedy decode of up to 512 tokens on each path.

| Path | Correct | Same tokens as full-history GPU-only |
|---|---:|---:|
| Full-history GPU-only | 24/24 | reference |
| Full-history split | 24/24 | 17 |
| Fine10 GPU-only | 24/24 | 13 |
| Fine10 split | 24/24 | 12 |

- **No path lost an answer**, and every path stopped normally on every question.
- **Wording changed on two-hop questions.** All paths matched the reference on the 12 needle questions. On the 12 two-hop questions, the matches were 5, 1 and 0 for full-history split, fine10 GPU-only and fine10 split.
- **The test reached its ceiling.** With 24 of 24 correct, the one-sided 95% lower bound on accuracy is 88.3%, so a loss below about 12 points would not show. These are synthetic questions at 128K. Quality at 512K and 1M is untested.

### 13. Where fine10 GPU-only time goes

The split gained more on fine10 than on the full history in section 11, although fine10 keeps about 10% of the tokens. [Job `b82e21e2`](../../results/kimi-fine10-stages-20261124/README.md) added stage timing to the fine10 GPU-only path, and [job `81ff0768`](../../results/kimi-fine10-stages-r2-20261124/README.md) repeated it. Both ran on an idle server.

The full-history GPU path copies each tile to the GPU directly from the pinned KV store. The fine10 GPU-only path first copies every selected block into one staging buffer on a single host thread.

| Stage, median per MLA layer | 512K | 1M |
|---|---:|---:|
| Full-history GPU-only attention, including transfer | 11.04 ms | 21.64 ms |
| Fine10 block scoring | 0.43 ms | 0.95 ms |
| Fine10 reading the block IDs back | 0.02 ms | 0.03 ms |
| Fine10 staging copy | 4.41 ms | 9.16 ms |
| Fine10 attention, including transfer | 1.35 ms | 2.48 ms |

- **The staging copy is 71% to 73% of fine10's GPU-only MLA time.** Attention with its transfer falls to 11% to 12% of the full-history time, as the token count predicts.
- **A streamed GPU-only control is faster.** It packs and transfers the selected runs one tile at a time, as the split's GPU side does. It beat the staged path by 3.72% to 6.77%, in 12 of 12 rounds in every pairing.
- **About half of the split's gain over staged fine10 comes from avoiding the one-shot copy.** In the first job the paced split beat the fastest staged fine10 by 9.79% and 13.72%, and the fastest streamed fine10 by 4.53% and 7.47%, all in 12 of 12 rounds.
- **The run repeated.** Every case in the second job was within 1% of its median in the first.

### 14. Final matrix on an idle server

[Job `82f62bc9`](../../results/kimi-final-matrix-r2-20261124/README.md) repeated all 24 cases of section 11 while no other user's process used more than 1.1% of a CPU. The reading and a prediction were written before the run.

| Comparison, fastest case in each family | 512K | 1M |
|---|---|---|
| Exact split vs full-history GPU-only | **-10.33%, 12/12, Faster** | **-14.00%, 12/12, Faster** |
| Fine10 GPU-only vs full-history GPU-only | **-32.67%, 12/12, Faster** | **-38.71%, 12/12, Faster** |
| Fine10 paced split vs fine10 GPU-only | **-7.98%, 12/12, Faster** | -11.29%, 11/12, Unclassified |
| Fine10 paced split vs full-history GPU-only | **-38.07%, 12/12, Faster** | **-45.64%, 12/12, Faster** |
| Fine10 GPU-only vs exact split | **-24.98%, 12/12, Faster** | **-28.74%, 12/12, Faster** |

- **Every path was faster than in section 11.** Full-history GPU-only was 8% to 12% faster, and the fine10 paths were 30% to 46% faster.
- **Fine10 alone is well ahead of the exact split.** In section 11 the two were about equal.
- **The gains are less than additive.** At 512K fine10 saved 568 ms, the exact split 177 ms and the combination 662 ms. At 1M the figures are 1,126, 406 and 1,328 ms.
- **The two-ended variant is close.** It gained 34.63% and 43.31% over full-history GPU-only, in 12 of 12 rounds.
- **Fine10 was fastest on one host CPU.** In section 11 the fastest host size was four.
- **Three idle-server jobs agree.** Full-history GPU-only at 1M measured 2,908.8, 2,908.6 and 2,910.0 ms. Fine10 GPU-only on four host CPUs with a 16K tile measured 1,955.8, 1,937.0 and 1,942.4 ms.
- **512K was noisier in this job.** Most 512K cases ranged over 80 to 170 ms between rounds, which the two stage jobs did not show. The cause was not identified.

### 15. Parallel copy and batched CPU claims

Sections 13 and 14 pointed to two losses on the fine10 paths:

1. **The staging copy runs on one host thread.** It is most of fine10's GPU-only time, and the split's CPU side helps partly by taking work away from it.
2. **The CPU team is mostly idle on fine10.** Selected history comes in runs of 128 tokens. The CPU side called the kernel once per run, and the kernel cuts each call into 64-token chunks, so at most two of six threads worked at a time.

Two opt-in changes address them. Neither changes the algorithm.

- **Copy team (`copy_threads`).** A second native thread team packs the selected runs, for the staged gather, the streamed GPU-only path and the split's GPU side. The copied bytes are identical.
- **Batched claims (`batch_spans`).** The CPU side passes all runs of one claim to the kernel in one call. Chunks still never cross a run, so the result is bit-identical to one call per run.

[Run 19](../../results/kimi-fine10-optimized-20261124/README.md), job `dc2a7a6e`, measured the case set on an idle `nebula20`. Its full-history controls repeat job `82f62bc9`: GPU-only at 1M took 2,911.3 ms against 2,910.0 ms, and the full-history split gained 14.27% against 14.00%.

| Change, against the same path without it | 512K | 1M |
|---|---|---|
| Copy team of 4, staged fine10 GPU-only | **-14.45%, 12/12, Faster** | **-17.84%, 12/12, Faster** |
| Copy team of 4, streamed fine10 GPU-only | **-11.66%, 12/12, Faster** | **-21.23%, 12/12, Faster** |
| Batched claims, paced split on 4 host CPUs | **-6.37%, 12/12, Faster** | **-14.46%, 12/12, Faster** |
| Both, paced split on 4 host CPUs | **-14.62%, 12/12, Faster** | **-22.99%, 12/12, Faster** |
| **Fastest optimized split vs fastest optimized fine10 GPU-only** | **-9.05%, 12/12, Faster** | **-11.01%, 11/12, Unclassified** |

| Fastest path in each family | 512K | vs full-history GPU-only | 1M | vs full-history GPU-only |
|---|---:|---:|---:|---:|
| Full-history GPU-only | 1,729.0 ms | | 2,911.3 ms | |
| Full-history split | 1,551.4 ms | -10.30%, 12/12 | 2,495.7 ms | -14.27%, 12/12 |
| Fine10 GPU-only with a copy team | 1,027.0 ms | -40.56%, 12/12 | 1,436.6 ms | -50.65%, 12/12 |
| **Fine10 paced split with both changes** | **935.6 ms** | **-45.91%, 12/12** | **1,279.0 ms** | **-56.07%, 12/12** |

The fastest fine10 GPU-only path streams runs with four copy threads. The fastest split uses four host CPUs, four copy threads and 2,048-token CPU claims.

- **The copy fell by more than a third.** At 1M the staging copy took 5.77 ms per layer with four copy threads, against 9.19 ms on four host CPUs. The prediction was 2.5 to 4 ms, and above 6 ms would have refuted the diagnosis.
- **Batched claims nearly doubled the CPU's rate.** At 1M the CPU side processed 8,680 tokens per ms on four host CPUs, against 4,576 without batching, inside the predicted 8,000 to 12,000. Its share of the selected history rose from 33.6% to 46.4%.
- **The split still helps fine10.** The predicted gain over optimized fine10 GPU-only was 8% to 16% in 12 of 12 rounds. The measured gain is 9.05% in 12 of 12 at 512K and 11.01% in 11 of 12 at 1M.
- **The one lost round at 1M was a single stalled step.** In the other 11 rounds the split was 10.2% to 11.4% faster. In round 11 it took 1,473.7 ms against 1,273 to 1,291 ms in the rest. Of its 16 steps, step 6 took 268.0 ms and the others 79 to 85 ms. The round shows no preemption: 30 involuntary context switches, against 17 to 36 in the other rounds. The other 17 cases in that round, including those just before and after it, were within 0.7% of their own medians. The cause was not identified, and the gate label stays Unclassified.
- **The copy team changes no bits.** Every fine10 GPU-only case is bit-equal to the unchanged staged path. The split cases differ from it by 1.24% to 2.87% relative L2, with 15 or 16 of 16 top-1 matches, as in earlier runs.

**On a rented machine the split lost.** While the course queue was full, [run 18](../../results/kimi-fine10-optimized-runpod-20261124/README.md) measured the same cases on a RunPod container: the same RTX PRO 6000 GPU, software, model revision and prefixes, and a 2-socket EPYC 9554 shared with other tenants. Both changes were Faster there too, but the fastest split was 4.40% (0/12) and 4.62% (0/12) slower than the fastest fine10 GPU-only path. Its CPU team was much slower:

| At 1M | `nebula20` | Rented machine |
|---|---:|---:|
| CPU tokens per ms, fastest split | 8,908 | 2,238 |
| CPU share of selected history, fastest split | 37.1% | 17.6% |
| Full-history split vs full-history GPU-only | -14.27% | -4.51% |

So the split's gain on fine10 depends on how fast the CPU team is. Absolute times from run 18 are not comparable with `nebula20`.

## Balance point

The scheduler reached close to the ideal split at 1M. In the [placement run](../../results/kimi-native-hosts-20261123/README.md):

| Quantity | Value |
|---|---:|
| GPU-only MLA time per layer, `Bg` | 22.0 ms |
| CPU time for the whole history, `Bc`, from 16.99 ms at an 18.75% share | 90.6 ms |
| Ideal balanced partition, `Bg * Bc / (Bg + Bc)` | 17.7 ms |
| Measured GPU partition | 18.0 ms |
| Measured CPU partition | 17.0 ms |
| Ideal CPU share, `Bg / (Bg + Bc)` | 19.6% |
| Measured median CPU share | 18.75% |

The remaining gap inside attention is small. Further gains need a faster CPU or GPU path, or less time outside attention.

## Numerical behavior

Relative L2 distance of logits from the 32K-tile GPU-only path:

| Case | 512K | 1M | Top-1 agreement |
|---|---:|---:|---:|
| GPU tile 16,384 | 1.64% | 1.68% | 16 of 16 |
| GPU tile 65,536 | 1.34% | 1.65% | 16 of 16 |
| Native split | 1.95% | 2.02% | 16 of 16 |

The likely mechanism is BF16 rounding, and this has not been proven. Both paths compute in FP32 and then store a BF16 result. BF16 values near 1 are spaced 1/128 apart, so FP32 values of 1.003905 and 1.003907 round to 1.0000 and 1.0078. A 0.0002% difference becomes 0.78%, and it then passes through later layers and steps.

The evidence supports this reading in two ways. Changing only the GPU tile size, with no CPU involved, produces most of the same distance. And the CPU kernel on its own agrees with PyTorch's CPU path to about 1e-6.

The split distance is still 1.2 to 1.5 times the two tiling controls, and two controls are too few to tell whether that excess is noise. An FP64 reference would settle it. We chose not to run one for this phase because the top-1 results and the size of the drift do not affect the speed conclusion.

Two limits apply to the top-1 result. Steps are teacher-forced, so a different token cannot change later inputs. And 16 steps on one prefix per length is a small sample.

**Safe wording for the exact split:** "Logit differences are the same order as the rounding drift from regrouping the GPU-only sum, with top-1 agreement on all 16 steps." Do not say the outputs are identical.

**Retrieval is a different kind of difference.** Fine10 discards about 90% of history blocks. Across the runs, its logits are 4.2% to 4.4% from GPU-only at 512K and 7.7% to 8.3% at 1M. At 512K, some fine10 paths agreed on the top-1 token in 15 of 16 steps. The split adds little beyond that: split and GPU-only fine10 paths differ by 0.9% to 3.0%, similar to the 1.4% to 2.5% between fine10 GPU tiles.

## Limits

- **Same prefixes for selection and reporting.** Each length used one prefix, and the owner waived the held-out requirement.
- **The 1M prefix repeats text.** The corpus has 786,425 tokens, so the last quarter of the 1M context repeats its start. That is acceptable for full-history timing and says nothing about retrieval quality.
- **Decode only.** Prefill, index upload and reset are not included.
- **Compare within a run.** GPU-only at 1M measured between 3,040.7 ms and 3,216.9 ms across jobs. Six-thread PyTorch on the CPU alone measured 26.94 ms and 33.20 ms. The paired changes are valid within each job.
- **One machine.** Results apply to this CPU, GPU and software stack. Run 18 used a different CPU and is compared only within its own job, and there the fine10 split lost to fine10 GPU-only.
- **The split uses more of the machine.** It keeps six more CPU cores busy than GPU-only. Power and energy were not measured.
- **Defaults are unchanged.** The new paths are opt-in. The default schedule is `fixed` and the default CPU kernel is `torch`.
- **Thread scaling is below linear.** The cause (clock speed, memory or cache) was not measured.
- **Fine10 timing depends on host contention.** Identical fine10 work took 2,372 to 2,960 ms at 1M across three November 23 jobs and 1,993 to 2,007 ms across three idle-server jobs on November 24. The preemption counts and the stage profile point to contention on the host copy, but no run injected a controlled load to prove it. Use the same-job comparisons.
- **The CPU was not isolated.** In the two November 24 jobs that recorded it, no other user's process used more than 1.2% of a CPU, but the server is shared and nothing reserved its cores.
- **The headline fine10 baseline is not tuned.** In the headline job its staging copy ran on one host thread. Run 19 parallelized it on `nebula20`, and the split still added 9.05% and 11.01% over fine10 GPU-only. On the rented machine of run 18, with a slower CPU team, it did not.
- **The optimized paths were chosen and reported on the same rounds.** Run 19's fastest split and fastest GPU-only fine10 are each the best of several configurations in that job, and the run is not held out.
- **Picking the fastest case favors each family.** Each headline row is the fastest of up to eight configurations, chosen on the same rounds it is reported on.
- **The hybrid-versus-standard sparsity comparison was not run.** It is future work.

## Mistakes and corrections

| What happened | Effect | Resolution |
|---|---|---|
| The first native package disabled fused multiply-add, because GCC's `-std=c11` turns contraction off. | The package was not representative. | Cancelled in the queue. r2 builds with `-ffp-contract=fast`. |
| A worker's first PyTorch use adopted the latest process-wide thread count. | The first CPU probe would have compared against single-threaded PyTorch. | Fixed before r2. The probe now fails on a wrong count. |
| `gpu-submit --help` was run to read the help text. The tool queued `--help` as a command (`5feecbfd`). | One unintended queue entry. It never started. | Cancelled immediately. `gpu-submit` has no help flag, so do not pass exploratory arguments to it. |
| An earlier note expected two-ended decode to be 17% to 22% slower at 512K. | The expectation was wrong. | Corrected in the [two-ended protocol](../../results/kimi-two-ended-512k-20261122/PROTOCOL.md). |
| Early progress reports quoted -8.07% and -13.33%. | These used the 32K-tile control, which is not the fastest GPU-only baseline. | Replaced first by -7.00% and -12.71%, then by the host-core baseline below. |
| Every GPU-only baseline used six host CPUs while the split used twelve cores. | The -7.00% and -12.71% figures overstated the gain. | Job `e3fdeb35` gave GPU-only up to 24 host CPUs. The headline is now -4.89% and -11.83%. |
| We predicted the split would tie or lose on fine10. | The prediction was wrong. It assumed fine10 cuts attention time to about 10%. | The prediction and its failure are kept in the [run README](../../results/kimi-retrieval-split-20261123/README.md). |
| After job `c3b72eff`, a progress report said the split added no clear gain on top of fine10 at 1M. | That reading compared the split with a one-host fine10 time that did not repeat. | The [final matrix](../../results/kimi-final-matrix-20261123/README.md) measured -16.51%, 12/12. The earlier job's result is kept and listed as a limit. |
| Figures of -4.33%, -11.46%, -13.63% and -23.08% were the headline after job `a71d3a4a`. | That job ran while another user's CPU job was visible, and its fine10 paths were preempted thousands of times per trajectory. It understated fine10 and made the two gains look more than additive. | Replaced by the idle-server figures of -10.33%, -14.00%, -38.07% and -45.64% from job `82f62bc9`. |
| We predicted that with both optimizations the fine10 split would beat optimized fine10 GPU-only by 8% to 16%. | Wrong on the rented machine, where it was 4.4% to 4.6% slower in every round. Right in size on `nebula20`: 9.05% (12/12) and 11.01% (11/12). | Both are kept in the [run 19 README](../../results/kimi-fine10-optimized-20261124/README.md) and the [run 18 README](../../results/kimi-fine10-optimized-runpod-20261124/README.md). |
| From run 18 alone, the record and a progress report said the split no longer helps fine10 once the copy is parallel, because its gain had come from the single-thread copy. | That generalized from a machine whose CPU team was a quarter to two fifths as fast. `nebula20` reversed it. | Corrected after job `dc2a7a6e`. The record now says the gain depends on the CPU team's speed. |
| Figures of -4.89%, -11.83%, -12.56% and -23.35% were the headline after job `e3fdeb35`. | They came from a job that did not include fine10's smaller host sizes. | Replaced by the same-job figures of -4.33%, -11.46%, -13.63% and -23.08%. |

## Using the new paths

```python
adapter.decode_backend = "split"
adapter.split_schedule = "two_ended"
adapter.split_execution = "concurrent"
adapter.split_async_merge = True
adapter.split_cpu_kernel = "native"
adapter.split_native_cpus = (6, 7, 8, 9, 10, 11)
adapter.split_native_chunk = 64
adapter.split_cpu_key_tile = 2048
```

Run the host threads on CPUs 0 to 5, and keep other work off CPUs 6 to 11. The probe's exact setup is in [`bench/kimi_overhead_probe.py`](../../bench/kimi_overhead_probe.py), under the `rounding` and `native_hosts` case sets.

The two section 15 changes are also opt-in:

```python
from kvoffload.kimi_latent import set_copier
from kvoffload.kimi_native import NativeCpuKernel

set_copier(NativeCpuKernel(4))        # copy team for packing selected runs
adapter.split_batch_spans = True      # one kernel call per CPU claim
```

On another machine, `KIMI_CPU_MAP` maps the probe's CPU numbers 0 to 11 to that machine's CPUs. Unset, nothing changes.

| File | Role |
|---|---|
| `kvoffload/kimi_two_ended.py` | Two-ended and paced claim logic |
| `kvoffload/kimi_split.py` | Split decode, async merge and CPU worker |
| `kvoffload/kimi_cpu_kernel.c` | Native CPU kernel |
| `kvoffload/kimi_native.py` | Kernel build and Python binding |
| `kvoffload/kimi_latent.py` | Packing of selected runs, with the optional copy team |
| `bench/kimi_overhead_probe.py` | End-to-end paired probe and all case sets |
| `bench/kimi_cpu_kernel_probe.py` | CPU-only kernel comparison |
| `analysis/kimi_merge_probe.py` | Paired gates and run summaries |

## Evidence and verification

Each run directory holds its README, job script, submission receipt, source hashes, frozen `benchmark-source.tgz` and a `result/` folder with raw `measure*.jsonl`, summaries, hardware records and CUDA test output.

Per-job source copies, compiled kernels and duplicate console logs inside `result/` stay local and are ignored by Git, following the [archive rules](../4-archive/repository-archive.md). The frozen source for every job is in its `benchmark-source.tgz`.

Before this record was written:

- All 446 per-job source copies matched their job's `benchmark-source.tgz`.
- All 20 stored summaries from the 11 merge-probe jobs were recomputed from the raw logs and matched. For the two asynchronous-merge jobs, the percentages agree to about 1e-14, because those summaries predate the exact-fraction arithmetic.
- The answer-quality counts were recomputed from `quality.jsonl` and matched the stored summary.

To recompute a summary from the raw log, run this from the repository root:

```bash
python -m analysis.kimi_merge_probe results/kimi-rounding-control-20261123/result/measure-1m.jsonl --output /tmp/summary-1m.json
```

Model weights, prefix tensors and logits are not in the repository.
