# Results-to-evidence map

> **Label: IN REPORT.** Main-line document for the final report. Cite numbers from here, checked against the [evidence map](evidence-map.md). See the [documentation map](../README.md) for labels.

Use this page when writing a number into the final report. Each row gives the number, the file it comes from and the wording it supports.

**Three rules:**

1. **Copy numbers exactly.** Percentages are medians of per-round changes. Do not recompute them from two median times, because the result will differ slightly.
2. **Compare within one job.** Timing moved between jobs, especially for fine10.
3. **Check the [superseded list](#superseded-numbers-do-not-cite)** before reusing a figure from an older note.

## Headline speed

Source: [final matrix repeated on an idle server, job `82f62bc9`](../../results/kimi-final-matrix-r2-20261124/README.md). Raw data: [`measure-512k.jsonl`](../../results/kimi-final-matrix-r2-20261124/result/measure-512k.jsonl), [`measure-1m.jsonl`](../../results/kimi-final-matrix-r2-20261124/result/measure-1m.jsonl). Median times are in `cases.<name>.median_ms` of [`summary-512k.json`](../../results/kimi-final-matrix-r2-20261124/result/summary-512k.json) and [`summary-1m.json`](../../results/kimi-final-matrix-r2-20261124/result/summary-1m.json).

| Claim | Case name | 512K | 1M |
|---|---|---:|---:|
| Fastest GPU-only (control) | 512K `gpu-only-tile16k-h6`, 1M `gpu-only` | 1,737.1 ms | 2,910.0 ms |
| Full-history split | `native-full-h4` | 1,559.8 ms | 2,503.6 ms |
| Fine10 GPU-only | `fine10-gpu-tile16k-h1` | 1,169.5 ms | 1,783.7 ms |
| Fine10 two-ended split | `fine10-native-t4k-c1024-h1` | 1,136.3 ms | 1,649.9 ms |
| Fine10 paced split | `fine10-native-paced-t16k-c1024-h1` | 1,075.4 ms | 1,582.6 ms |

| Comparison | 512K | 1M | Supported wording |
|---|---|---|---|
| Full-history split vs fastest GPU-only | **-10.33%, 12/12, Faster** | **-14.00%, 12/12, Faster** | "The exact CPU/GPU split was 10.33% faster at 512K and 14.00% faster at 1M, in 12 of 12 rounds." |
| Fine10 alone vs fastest GPU-only | **-32.67%, 12/12, Faster** | **-38.71%, 12/12, Faster** | "Fine10 retrieval alone was 32.67% and 38.71% faster." |
| Fine10 paced split vs fine10 alone | **-7.98%, 12/12, Faster** | -11.29%, 11/12, Unclassified | "With fine10's single-thread staging copy, the split adds 8% to 11% on top of retrieval." With the copy team, the figure is 9% to 11%; see [parallel copy](#parallel-copy-and-batched-claims). |
| Fine10 paced split vs fastest GPU-only | **-38.07%, 12/12, Faster** | **-45.64%, 12/12, Faster** | "Fine10 with the paced split was 38.07% and 45.64% faster, in 12 of 12 rounds." |
| Fine10 two-ended split vs fastest GPU-only | **-34.63%, 12/12, Faster** | **-43.31%, 12/12, Faster** | Use as the more cautious combined figure. |
| Fine10 alone vs full-history split | **-24.98%, 12/12, Faster** | **-28.74%, 12/12, Faster** | "Fine10 alone is faster than the exact split. The exact split's value is that it uses no approximation." |

| Time saved against fastest GPU-only | 512K | 1M |
|---|---:|---:|
| Fine10 alone | 568 ms | 1,126 ms |
| Full-history split | 177 ms | 406 ms |
| Fine10 paced split | 662 ms | 1,328 ms |

**Do not say** that the split and fine10 gains add up, or that the combination gains more than the two parts. That appeared only in the November 23 matrix.

**Do not say** that the paced split beats fine10 alone under the project gate at 1M. It lost one of 12 rounds.

**Do not say** that host contention was proven to cause the November 23 timing. The evidence is the preemption counts and the stage profile, and no run injected a controlled load.

**Do not say** that the split speeds up fine10 on any machine. On `nebula20` it did, with and without the copy team. On the rented machine, with a slower CPU team, it was slower than fine10 GPU-only once the copy was parallel.

## Fine10 stage profile

Source: [stage run, job `b82e21e2`](../../results/kimi-fine10-stages-20261124/README.md), repeated by [job `81ff0768`](../../results/kimi-fine10-stages-r2-20261124/README.md). Stage medians are in `synced_profiles.<case>.stages_ms` of each `summary-*.json`.

| Number | Meaning | Supported wording |
|---|---|---|
| 11.04 / 21.64 ms | Full-history GPU-only attention with transfer, per MLA layer, 512K / 1M | Control for the rows below. |
| 4.41 / 9.16 ms | Fine10 staging copy per layer | "Most of fine10's GPU-only time is a single-thread host copy of the selected blocks." |
| 1.35 / 2.48 ms | Fine10 attention with transfer per layer | "Attention on the selected tokens costs 11% to 12% of the full-history time." |
| 0.43 / 0.95 ms | Fine10 block scoring per layer | "Selection costs under 1 ms per layer." |
| 71% to 73% | Staging copy as a share of fine10's four stages | Use as written. |
| -3.72% to -6.77%, 12/12 | Streamed GPU-only fine10 against the staged path, six pairings | "A GPU-only path that avoids the one-shot copy is 4% to 7% faster." |
| -4.53% / -7.47%, 12/12 | Paced split against the fastest streamed fine10 | "About half of the split's gain over staged fine10 comes from avoiding the copy." |
| within 1% | Every case in the repeat against the first stage run | "The stage run repeated." |
| 921 to 9,390 against 23 to 75 | Involuntary context switches per trajectory, fine10 GPU-only on four and six host CPUs, November 23 matrix against the idle-server repeat | "The November 23 fine10 paths were heavily preempted." |

## Parallel copy and batched claims

Source: [run 19, job `dc2a7a6e`](../../results/kimi-fine10-optimized-20261124/README.md), on an idle `nebula20`. Its full-history controls repeat the headline job within 0.1%. The run reuses the headline prefixes and is not held out.

| Number | Meaning | Supported wording |
|---|---|---|
| -14.45% / -17.84%, 12/12, Faster | Copy team of 4 against the unchanged staged fine10 GPU-only path, 4 host CPUs, 512K / 1M | "Packing the selected blocks with four threads made fine10 GPU-only 14% to 18% faster." |
| -6.37% / -14.46%, 12/12, Faster | Batched CPU claims against the unchanged paced split, 4 host CPUs | "Passing each CPU claim to the kernel in one call made the fine10 split 6% to 14% faster." |
| -14.62% / -22.99%, 12/12, Faster | Both changes against the unchanged paced split, 4 host CPUs | "Together they made the fine10 split 15% to 23% faster." |
| 9.19 → 5.77 ms | Staging copy per layer at 1M, 4 host CPUs, without and with the copy team | "The copy fell by more than a third." |
| 4,576 → 8,680 tokens/ms | CPU-side rate in the paced split at 1M, without and with batched claims | "Batching nearly doubled the CPU's rate on fine10." |
| **-9.05%, 12/12, Faster / -11.01%, 11/12, Unclassified** | Fastest optimized fine10 split against fastest optimized fine10 GPU-only | "With both optimizations, the split still added 9% at 512K and 11% at 1M over fine10 GPU-only." At 1M it lost one round, so do not call it Faster. For the lost round: "In the other 11 rounds the split was 10.2% to 11.4% faster. The lost round had one decode step stalled for about 190 ms, with no sign of preemption, while the other 17 cases in that round were within 0.7% of their medians." Do not say the server was busy; that was not shown. |
| **935.6 / 1,279.0 ms, -45.91% / -56.07%, 12/12** | Fastest optimized fine10 split, and its change against full-history GPU-only in the same job | "With both optimizations, fine10 with the split was 46% faster than full-history GPU-only at 512K and 56% faster at 1M." |
| 1,027.0 / 1,436.6 ms, -40.56% / -50.65%, 12/12 | Fastest optimized fine10 GPU-only, streamed runs with 4 copy threads | Use as the optimized fine10 baseline. |

The headline table above uses the unchanged paths from job `82f62bc9`. When citing the optimized figures, name them as optimized and cite run 19.

**On the rented machine** ([run 18](../../results/kimi-fine10-optimized-runpod-20261124/README.md), same GPU and software, a 2-socket EPYC 9554 shared with other tenants), both changes were also Faster, but the fastest split was **+4.40% / +4.62%, 0/12, Slower** than the fastest fine10 GPU-only path. Its CPU team ran at 2,238 tokens per ms in that split at 1M, against 8,908 on `nebula20`. Supported wording: "On a machine with a slower CPU team, the split did not help optimized fine10." Do not compare its absolute times with `nebula20`.

## Numerical behavior

Source: [final record, numerical section](kimi-two-ended-cpu-gpu-20261123.md#numerical-behavior) and [final matrix on an idle server](../../results/kimi-final-matrix-r2-20261124/README.md).

| Number | Meaning | Supported wording |
|---|---|---|
| 1.73% / 1.92% | Full-history split logit distance at 512K / 1M, final job | "Logit differences are the same order as the rounding drift from regrouping the GPU-only sum, with top-1 agreement on all 16 steps." |
| 1.6% to 2.0% | Full-history split logit distance across runs | Same wording. |
| 1.3% to 1.7% | Drift from regrouping the same GPU-only sum | Control for the row above. |
| 16 of 16 | Full-history top-1 agreement on teacher-forced steps | Say "teacher-forced" and "one prefix per length". |
| 4.2% to 4.4% / 7.7% to 8.3% | Fine10 logit distance at 512K / 1M across runs | "Fine10 is an approximation, and its logits move further from GPU-only." |
| 4.2% to 8.3% | Fine10 range across both lengths | Same wording. |

**Do not say** the split outputs are identical or numerically equivalent. No FP64 reference was computed.

## Mechanism

| Number | Meaning | Source | Supported wording |
|---|---|---|---|
| 2.85x | Native vs PyTorch CPU kernel, six threads, within one run | [Native r3](../../results/kimi-native-cpu-r3-20261123/README.md) | "2.85 times as fast as PyTorch in the same run." |
| 2.31 | The same kernel against the faster PyTorch time from r2 | [Final record, section 4](kimi-two-ended-cpu-gpu-20261123.md#4-native-cpu-kernel) | Cite if comparing across runs. |
| about 8% to about 19% | CPU's share of history before and after the native kernel | [Final record summary](kimi-two-ended-cpu-gpu-20261123.md#summary) | Use as written. |
| 0.71 ms per layer | Fixed penalty of splitting (interval 0.55 to 0.98) | [Overhead probe](../../results/kimi-overhead-probe-20261122/README.md#result) | "The fixed cost of splitting is small." |
| 19.6% / 18.75% | Ideal and measured CPU share at 1M | [Balance point](kimi-two-ended-cpu-gpu-20261123.md#balance-point) | "The scheduler reached close to the ideal split." |
| 17.7 / 18.0 / 17.0 ms | Ideal partition, measured GPU, measured CPU | [Balance point](kimi-two-ended-cpu-gpu-20261123.md#balance-point) | Same. |
| Six and six | Best division of the 12 cores | [Host placement](../../results/kimi-native-hosts-20261123/README.md) | Cite the configuration. Its percentages use an older control. |

## Answer quality

Full tables for 512K and 1M are on the [quality status page](quality-status.md).

<!-- QUALITY-512K-1M-EVIDENCE:START -->
| Number | Meaning | Source | Supported wording |
|---|---|---|---|
| 23/24 on all four paths | 512K answer quality, job `ed2b47e5` | [Run README](../../results/kimi-quality-512k-1m-20261123/README.md), Result section | No faster path lost a question at 512K. |
| 15/24 (`full-gpu`, `full-split`), 16/24 (`fine10-gpu`, `fine10-paced`) | 1M answer quality, job `7cb908b3` | [Run README](../../results/kimi-quality-512k-1m-20261123/README.md), Result section | No faster path answered fewer questions than `full-gpu` at 1M. |
| 0 / 0 at both lengths | `full-split` lost / gained against `full-gpu` | [Run README](../../results/kimi-quality-512k-1m-20261123/README.md), Result section | The exact split matched GPU-only on every question. |
| 1 / 2 and 0 / 1 | 1M lost / gained for `fine10-gpu` and `fine10-paced` | [Run README](../../results/kimi-quality-512k-1m-20261123/README.md), Result section | Too few disagreements to call fine10 better. |
| 3/12 | 1M two-hop for `full-gpu` | [Run README](../../results/kimi-quality-512k-1m-20261123/README.md), Result section | The low 1M two-hop score comes from the model or the shared inference path at that length, not from the faster paths. Do not say "the model" alone; see the [two-hop diagnosis](#1m-two-hop-diagnosis). |

Limits to quote with these numbers: one passage per length, the 1M passage repeats part of the corpus, and 24 questions cannot rule out a small loss.
<!-- QUALITY-512K-1M-EVIDENCE:END -->

| Number | Meaning | Source | Supported wording |
|---|---|---|---|
| 24/24 | Each of four paths at 128K | [Quality run `3f0ee291`](../../results/kimi-split-quality-20261123/README.md) | "All four paths answered 24 of 24 synthetic questions correctly at 128K." |
| 17, 13, 12 | Questions with tokens identical to `full-gpu` for `full-split`, `fine10-gpu`, `fine10-split` | Same | "Wording changed on some two-hop questions." |
| 88.3% | One-sided 95% lower bound on accuracy | Same | "This test cannot rank the paths or detect a loss below about 12 points." |

## Earlier milestones

| Number | Meaning | Source | Status |
|---|---|---|---|
| 1,048,576 tokens, 92.50 GiB | Kimi capacity check and peak allocation | [Capacity summary](../../results/kimi-capacity-preparation-20261019/decode-tps/summary.json) | Current |
| 16.95, 6.90, 2.00, 1.03 tokens/s | Exact reference at 32K, 128K, 512K, 1M | Same | Current as the pre-optimization reference |
| 44.9% / 36.6% / 17.3% | 1M decode GPU activity: attention and casts, MLA expansion, KV transfer | [Bottleneck state](../../results/kimi-bottleneck-20261020/state.json) | Current, for the original reference path |
| 4.32 → 7.89 tokens/s, about 1.83× | Full vs fine10 at 1M, greedy decode, October 23 | [1M summary](../../results/kimi-microbound-1m-20261023/summary.json) | Current for that run. Not the final headline |
| 3/4 | Both paths on four 1M questions | Same | **Failed gate** |

## 1M two-hop diagnosis

Use these in the answer-quality limits. They support "the faster paths do not cause the 1M two-hop misses", not a single cause. See the [diagnosis folder](1m-quality-diagnosis/README.md).

| Number | Meaning | Source | Supported wording |
|---|---|---|---|
| 3/4 | Both exact full-history and fine10 decode on four 1M questions, October 23. Both missed the same two-hop question | [1M summary](../../results/kimi-microbound-1m-20261023/summary.json) | "Exact and retrieval decode failed the same 1M two-hop question in the same way." |
| Audit passed | Scoring, the output length limit and the generated facts were correct. The model gave the right person, then stopped before the access code | [Offline audit](1m-quality-diagnosis/kimi-1m-two-hop-audit-20261102.md) | "The miss was not a scoring error. The model stopped after the first hop." |
| 4/4 | The exactly rebuilt question, asked with a short context, on both attention backends | [Short-context control](1m-quality-diagnosis/kimi-twohop-diagnostic-20261103.md) | "The same question is answered correctly with a short context." |
| 0 results | Single-hop control at 1M, cancelled at 307,200 prefill tokens | [Single-hop record](1m-quality-diagnosis/kimi-singlehop-1m-20261103.md) | "The cause, model or shared inference path, was not identified." |

## Simulator methodology

The simulator is reported as methodology: what it found and how it shaped the method. **Never quote its speed predictions as results.** See the [simulator folder](simulator/README.md).

| Number | Meaning | Source | Supported wording |
|---|---|---|---|
| 72/72 | v3 held-out whole-model paths passed, 4K to 128K | [Concurrency record](simulator/kimi-concurrent-20261104.md) | "The simulator predicted 72 of 72 held-out paths within its error limits." |
| 784 of 792 | v5 decode configurations passed. The eight failures made the evaluation fail overall | [v5 report](../../results/kimi-expanded-20261104/final-independent-v5-20261117/REPORT.md) | "The expanded version passed 784 of 792 configurations and failed overall." |
| 8 of 8 | v5 failures that passed after the whole-step repair, on a fresh prompt | [Repair report](../../results/kimi-step-repair-v2/REPORT.md) | "A whole-step model fixed all eight failures." |
| 579.2 vs 520.2 ms | Repaired step-30 prediction vs measurement | [Repair result](../../results/kimi-step-repair-v2/result/REPORT.md) | Detail for the repair. |
| 730.8 of 733.9 ms (99.6%) | Extra step time from generating, deduplicating and sorting token positions | [Slow-step diagnosis](simulator/kimi-simulator-experiment-20261117.md) | "The slowdown came from CPU bookkeeping, not attention." |
| 84 of 84 cells, 1.12× to 8.15× | Plain GPU backends beat `split` in every primary cell of the offline sweep | [Config sweep](../../results/kimi-config-sweep-20261118/README.md) | "An offline sweep, with no new GPU jobs, showed the split path itself was too slow." |
| 10.03 s → 3.23 s | 16 decode steps at 512K after the range-based repair (4,096-token blocks, 0% CPU) | [Range repair](../../results/kimi-full-history-range-20261118/README.md) | "Repairing the split path cut 512K decode time by about 3×." |
| 17% to 20% | Later timings slowed by a prior profiler run in the same process | [Concurrency record](simulator/kimi-concurrent-20261104.md#profiler-interference-with-subsequent-timing-runs) | "Profiling was separated from timing." |
| 2% to 3% | Gains the relative predictor could not reliably resolve | [Delta record](simulator/kimi-delta-simulator.md) | "Small gains need same-job measurement, not prediction." |

## Limits to state in the report

All from the [final record's limits section](kimi-two-ended-cpu-gpu-20261123.md#limits).

- **Decode only.** Prefill, index upload and reset are not included.
- **One machine.** Results apply to this CPU, GPU and software stack.
- **Not held out.** The configuration was chosen and reported on the same 512K and 1M prefixes, under the owner's waiver.
- **Fastest-case selection.** Each headline row is the fastest of up to eight configurations, chosen on the same rounds it is reported on.
- **The 1M prefix repeats text.** The corpus has 786,425 tokens, so the last quarter of the 1M context repeats its start.
- **The 1M two-hop cause is unknown.** The model's long-context weakness and the inference path that every decode path shares were not separated.
- **Fine10 timing depends on host contention.** Identical work took 2,372 to 2,960 ms at 1M across three November 23 jobs and 1,993 to 2,007 ms across three idle-server jobs. No run injected a controlled load to prove the cause.
- **The headline fine10 baseline is not tuned.** Its staging copy ran on one host thread. With a parallel copy on `nebula20`, the split still added 9% and 11%. On the rented machine, with a slower CPU team, it did not help.
- **The CPU was not isolated.** The headline job ran while no other user's process used more than 1.1% of a CPU at the recorded times, but the server is shared.
- **The split uses more of the machine.** It keeps six more CPU cores busy than GPU-only. Power and energy were not measured.
- **Defaults are unchanged.** The new paths are opt-in.
- **The sparsity comparison was not run.** It is a scope change and future work.

## Superseded numbers: do not cite

| Old figure | Why it was replaced | Use instead |
|---|---|---|
| -8.07% / -13.33% | Used the 32K-tile control, which is not the fastest GPU-only baseline | -10.33% / -14.00% |
| -7.00% / -12.71% | Every GPU-only baseline used six host CPUs | -10.33% / -14.00% |
| -4.89% / -11.83% | Headline after job `e3fdeb35`, replaced by the same-job matrix | -10.33% / -14.00% |
| -12.56% / -23.35% | Same job, without fine10's smaller host sizes | -38.07% / -45.64% |
| -4.33% / -11.46% | Full-history split in the November 23 matrix, measured while another user's CPU job was visible | -10.33% / -14.00% |
| -5.77% / -10.37% | Fine10 alone in the same matrix. Its paths were heavily preempted | -32.67% / -38.71% |
| -13.63% / -23.08% | Fine10 with the paced split in the same matrix | -38.07% / -45.64% |
| -8.31% / -16.51% | Paced split over fine10 alone in the same matrix | -7.98% / -11.29% |
| "The exact split and fine10 alone are about equally fast" | True only in the November 23 matrix | Fine10 alone is 24.98% and 28.74% faster |
| 17% to 22% slower at 512K | A written expectation that applied the wrong intercept | Measured +0.04% in the overhead probe |
| Simulator's -6.5% at 512K and -9.6% at 1M | Predictions, made before the runtime existed | Measured results above |
