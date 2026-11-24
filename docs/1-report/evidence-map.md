# Results-to-evidence map

> **Label: IN REPORT.** Main-line document for the final report. Cite numbers from here, checked against the [evidence map](evidence-map.md). See the [documentation map](../README.md) for labels.

Use this page when writing a number into the final report. Each row gives the number, the file it comes from and the wording it supports.

**Three rules:**

1. **Copy numbers exactly.** Percentages are medians of per-round changes. Do not recompute them from two median times, because the result will differ slightly.
2. **Compare within one job.** Timing moved between jobs, especially for fine10.
3. **Check the [superseded list](#superseded-numbers-do-not-cite)** before reusing a figure from an older note.

## Headline speed

Source: [final same-job matrix, job `a71d3a4a`](../../results/kimi-final-matrix-20261123/README.md). Raw data: [`measure-512k.jsonl`](../../results/kimi-final-matrix-20261123/result/measure-512k.jsonl), [`measure-1m.jsonl`](../../results/kimi-final-matrix-20261123/result/measure-1m.jsonl). Median times are in `cases.<name>.median_ms` of [`summary-512k.json`](../../results/kimi-final-matrix-20261123/result/summary-512k.json) and [`summary-1m.json`](../../results/kimi-final-matrix-20261123/result/summary-1m.json).

| Claim | Case name | 512K | 1M |
|---|---|---:|---:|
| Fastest GPU-only (control) | 512K `gpu-only-tile16k-h24`, 1M `gpu-only-h24` | 1,927.7 ms | 3,155.6 ms |
| Full-history split | `native-full-h6` | 1,847.1 ms | 2,795.4 ms |
| Fine10 GPU-only | 512K `fine10-gpu-tile16k-h4`, 1M `fine10-gpu-h4` | 1,825.6 ms | 2,816.9 ms |
| Fine10 two-ended split | 512K `fine10-native-t4k-c1024-h6`, 1M `fine10-native-t4k-c1024-h4` | 1,671.3 ms | 2,472.1 ms |
| Fine10 paced split | `fine10-native-paced-t16k-c1024-h4` | 1,666.0 ms | 2,419.2 ms |

| Comparison | 512K | 1M | Supported wording |
|---|---|---|---|
| Full-history split vs fastest GPU-only | -4.33%, 11/12, Unclassified | **-11.46%, 12/12, Faster** | "The exact CPU/GPU split was 4.33% faster at 512K (11 of 12 rounds) and 11.46% faster at 1M (12 of 12)." |
| Fine10 alone vs fastest GPU-only | -5.77%, 9/12, Unclassified | **-10.37%, 12/12, Faster** | "Fine10 retrieval alone was 5.77% and 10.37% faster." |
| Fine10 paced split vs fine10 alone | -8.31%, 11/12, Unclassified | **-16.51%, 12/12, Faster** | "The split adds speed on top of retrieval." |
| Fine10 paced split vs fastest GPU-only | **-13.63%, 12/12, Faster** | **-23.08%, 12/12, Faster** | "Fine10 with the paced split was 13.63% and 23.08% faster, in 12 of 12 rounds." |
| Fine10 two-ended split vs fastest GPU-only | -12.42%, 12/12 | -22.07%, 12/12 | Use as the more cautious combined figure. |
| Fine10 alone vs full-history split | -1.38%, 7/12, Unclassified | +0.78%, 5/12, Tie | "The exact split and fine10 alone are about equally fast." |

**Do not say** that the split wins at 512K under the project gate. The 512K full-history result is Unclassified because one round was slower.

## Numerical behavior

Source: [final record, numerical section](kimi-two-ended-cpu-gpu-20261123.md#numerical-behavior) and [final matrix](../../results/kimi-final-matrix-20261123/README.md).

| Number | Meaning | Supported wording |
|---|---|---|
| 2.00% / 1.56% | Full-history split logit distance at 512K / 1M, final job | "Logit differences are the same order as the rounding drift from regrouping the GPU-only sum, with top-1 agreement on all 16 steps." |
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
- **Fine10 timing is unstable.** Identical work took 2,372 to 2,960 ms at 1M across three jobs, and the cause was not identified.
- **The CPU was not isolated.** Another user's CPU job used about 3.3 cores on the same server.
- **The split uses more of the machine.** It keeps six more CPU cores busy than GPU-only. Power and energy were not measured.
- **Defaults are unchanged.** The new paths are opt-in.
- **The sparsity comparison was not run.** It is a scope change and future work.

## Superseded numbers: do not cite

| Old figure | Why it was replaced | Use instead |
|---|---|---|
| -8.07% / -13.33% | Used the 32K-tile control, which is not the fastest GPU-only baseline | -4.33% / -11.46% |
| -7.00% / -12.71% | Every GPU-only baseline used six host CPUs | -4.33% / -11.46% |
| -4.89% / -11.83% | Headline after job `e3fdeb35`, replaced by the same-job matrix | -4.33% / -11.46% |
| -12.56% / -23.35% | Same job, without fine10's smaller host sizes | -13.63% / -23.08% |
| 17% to 22% slower at 512K | A written expectation that applied the wrong intercept | Measured +0.04% in the overhead probe |
| Simulator's -6.5% at 512K and -9.6% at 1M | Predictions, made before the runtime existed | Measured results above |
