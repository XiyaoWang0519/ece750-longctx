# Project timeline

> **Label: CONTEXT.** Navigation page for the whole project history. The **Report use** column says which phases belong in the final report. See the [documentation map](../README.md) for labels.

How the project moved from the submitted proposal to the final result. Each phase says what we tried, what happened and why the direction changed. Run-level detail is in the [experiment index](experiments.md).

| Phase | Dates (2026) | Focus | Outcome | Report use |
|---|---|---|---|---|
| [1](#phase-1-proposal-and-qwen-baselines-october-9-to-15) | Oct 9 to 15 | Proposal and Qwen baselines | Only full-attention KV grows, and 9B needed offloaded prefill on 11 GB | Context |
| [2](#phase-2-qwen-clustered-retrieval-october-18) | Oct 18 | Qwen clustered retrieval | Accepted, but GPU-resident decode stayed faster | Context |
| [3](#phase-3-moving-from-qwen-to-kimi-october-19-to-20) | Oct 19 to 20 | Model selection | **Moved to Kimi Linear on a 96 GB GPU** | Context |
| [4](#phase-4-kimi-capacity-and-bottlenecks-october-19-to-20) | Oct 19 to 20 | Capacity and profiling | 1M runs, and MLA dominates decode | Context |
| [5](#phase-5-absorbed-baseline-and-fine10-october-21-to-23) | Oct 21 to 23 | Exact baseline and retrieval | Fine10 is about 1.83× at 1M, and the **quality gate failed** | **In report** (GPU-only control, fine10) |
| [6](#phase-6-diagnosing-the-1m-failure-november-2-to-3) | Nov 2 to 3 | 1M failure diagnosis | Cause left open, control **cancelled** | **In report** (limitations) |
| [7](#phase-7-flash-prefill-november-3) | Nov 3 | Flash prefill | Promising, later **out of scope** | Out of scope |
| [8](#phase-8-first-cpu-attention-and-split-november-3) | Nov 3 | CPU attention | Correct, but the **cost model failed** its gate | Context |
| [9](#phase-9-profiling-and-the-simulator-november-3-to-18) | Nov 3 to 18 | Profiling and simulator | v5 **failed** on 8 of 792, then repaired | **In report** (methodology) |
| [10](#phase-10-repairing-split-decode-november-18-to-22) | Nov 18 to 22 | Split path repair | Fixed shares were still slower than GPU-only | **In report** (methodology) |
| [11](#phase-11-two-ended-cpugpu-decode-november-22-to-23) | Nov 22 to 23 | Two-ended split | **Final result** | **In report** |
| [12](#phase-12-scope-decisions-and-remaining-work) | Nov 23 onward | Scope, 512K/1M quality and report | No faster path answered fewer questions; report and December 1 presentation | **In report** |

## Phase 1: Proposal and Qwen baselines (October 9 to 15)

**Plan.** The submitted proposal (a PDF kept outside this repository) targeted Qwen3.5, with 9B at 256K on a single 11 GB GPU and 4B as the fallback. It had two aims: a CPU/GPU attention split over retrieved KV clusters, and a test of whether sparsifying a hybrid model costs more accuracy than sparsifying a standard one.

**What we did.** Built baselines B1, B2 and B3, the RULER accuracy subset and k-means coverage analysis, on an RTX 2080 Ti.

**What happened.** Measurements confirmed that only the full-attention layers' KV grows. Dense Qwen3.5-9B in 4-bit (B1) ran at 8K but hit out-of-memory at 32K and 64K. With offloaded, blockwise prefill, 9B B2 and B3 reached 128K on October 15, at 675.92 and 403.97 ms/token. [Early results](../../results/summary-1013.md) · [Round 5 log](../../results/round5.out)

## Phase 2: Qwen clustered retrieval (October 18)

**What we did.** Implemented k-means retrieval with centroid compensation, packed CPU storage and a GPU cluster cache on Qwen3.5-2B at 32K.

**What happened.** The stage passed acceptance with 27 performance runs, 18 accuracy results and 450 predictions. Retrieval at 1% with compensation took 70.03 ms/token, faster than B2 (94.09) and B3 (87.13). **Fully GPU-resident decode (B1) was still faster at 39.99 ms/token.** [Acceptance report](../../results/stage2-20261018-0950Z/acceptance-report.txt)

## Phase 3: Moving from Qwen to Kimi (October 19 to 20)

**Why the direction changed.** The course's RTX PRO 6000 96 GB became the target GPU, and that changed the problem:

- **Qwen no longer created memory pressure.** One 256K request on Qwen 27B BF16 needs about 66.24 GiB, which would likely fit on the 96 GB card. Offloading KV would not be necessary.
- **We needed a model that met three criteria:** DeltaNet-style linear layers, global attention with no native sparsity, and real KV capacity pressure on one 96 GB card within the official context window.
- **Kimi Linear 48B-A3B met them.** It has 20 KDA layers, 7 global MLA layers and official support for 1,048,576 tokens. Its BF16 weights take about 91.50 GiB, and compressed KV at 1M adds 7.875 GiB, for about 99.41 GiB before workspace.
- **Alternatives fell out.** GLM-5.3-Flash uses native sparse attention. DeepSeek-R1-Distill-Llama-70B lacks DeltaNet.

**Decision.** Kimi Linear became the main model on October 20. Qwen remains a historical baseline. [Selection record](../../results/main-model-selection-20261020.json) · [Screening data](../../results/deltanet-model-screen-20261019/screen.json)

## Phase 4: Kimi capacity and bottlenecks (October 19 to 20)

**Capacity.** The real checkpoint completed 1,048,576 total tokens with peak PyTorch allocation of 92.50 GiB. The exact full-history reference ran at 16.95 tokens/s at 32K, 6.90 at 128K, 2.00 at 512K and 1.03 at 1M. [Summary](../../results/kimi-capacity-preparation-20261019/decode-tps/summary.json)

**Bottleneck.** Profiling at 1M attributed decode GPU activity to attention and casts (44.9%), MLA expansion (36.6%) and KV transfer (17.3%). **This pointed us to MLA latent-space computation first, then retrieval.** [State record](../../results/kimi-bottleneck-20261020/state.json)

## Phase 5: Absorbed baseline and fine10 (October 21 to 23)

**Absorbed baseline.** Computing attention on the compressed history raised exact 1M decode from 1.03 to 4.296 tokens/s. This is the fast GPU-only control. [Summary](../../results/kimi-latent-baseline-20261021/experiment-summary.json)

**Failed first retrieval attempt.** The coarse block policies failed their 128K speed and quality gate. A [diagnostic](../../results/kimi-selective-diagnostic-20261022/summary.json) found target blocks missing before the output diverged, and a [rescue run](../../results/kimi-selective-rescue-20261022/summary.json) restored both failed answers by adding the missing blocks.

**Fine10.** A finer ranking fixed both development failures and got 48/48 held-out context cases correct at 32K and 128K. [Summary](../../results/kimi-microbound-20261022/summary.json)

**First real 1M comparison (October 23).** Full history ran at 4.32 tokens/s and fine10 at 7.89, about 1.83× as fast, with about 90% less application-layer KV payload. **Both answered only 3 of 4 questions, so the predefined quality gate failed.** [Summary](../../results/kimi-microbound-1m-20261023/summary.json)

## Phase 6: Diagnosing the 1M failure (November 2 to 3)

**The failure.** On one two-hop question, both paths gave the right person, then stopped before giving the access code.

- The [offline audit](../1-report/1m-quality-diagnosis/kimi-1m-two-hop-audit-20261102.md) ruled out scoring and output-length errors.
- The [short-context test](../1-report/1m-quality-diagnosis/kimi-twohop-diagnostic-20261103.md) reconstructed the inputs exactly, and the model answered 4/4 short versions correctly.
- The [single-hop control](../1-report/1m-quality-diagnosis/kimi-singlehop-1m-20261103.md) was **cancelled** at 307,200 prefill tokens with 0 quality results, because 1M prefill takes about 110 minutes and work moved to speeding it up.

**Outcome.** The cause of the original failure was not identified.

## Phase 7: Flash prefill (November 3)

**Why.** The 1M prefill cost made long experiments expensive.

| Step | Result |
|---|---|
| [Component probe](../3-out-of-scope/flash-prefill/kimi-prefill-flash-20261103.md) | 1.30× at 8K and 2.74× at 32K |
| [First whole-model run](../3-out-of-scope/flash-prefill/kimi-prefill-model-20261103.md) | **STOPPED_GATE.** Logit difference of 5.612% exceeded the 5% limit |
| [Drift study](../3-out-of-scope/flash-prefill/kimi-prefill-drift-20261103.md) | Drift appears even without Flash |
| [Boundary and merge study](../3-out-of-scope/flash-prefill/kimi-prefill-factorial-20261103.md) | Operation order changes BF16 rounding |
| [32K/128K quality](../3-out-of-scope/flash-prefill/kimi-prefill-quality-20261103.md) | 12/12 at each length, with **STOPPED_GATE** at 128K from a 256-token cap |
| [512-token recheck](../3-out-of-scope/flash-prefill/kimi-prefill-stop512-20261103.md) | Both backends correct and stopped normally |
| [128K combination](../3-out-of-scope/flash-prefill/kimi-prefill-fine10-combo-20261103.md) | 12/12 each, median total-time speedup 2.260× |

**Outcome.** Reference prefill stayed the default. Prefill is now outside the report's scope, because the report covers context that accumulates incrementally.

## Phase 8: First CPU attention and split (November 3)

**What we did.** Implemented CPU attention on compressed history, partial-result merging and an explicit split interface. [Record](cpu-split-first-attempt/kimi-cpu-split-20261103.md)

**What happened.** All 86 server tests and 12 FP64 oracle checks passed. Of 48 adapter configurations, CPU share 0 was fastest in 38 and share 1 in 10, and no mixed share won. **Instability in packed concurrency made the cost model fail its gate**, so no automatic split was enabled.

## Phase 9: Profiling and the simulator (November 3 to 18)

**Why.** We needed to predict which CPU/GPU split would help before spending scarce GPU time.

- **Profiling.** Collected [61,950 timings](../1-report/simulator/kimi-simulator-profile-20261103.md) and found concurrent paths unstable across processes.
- **First validation.** The [joint model](../1-report/simulator/kimi-simulator-proof-20261103.md) passed a blind 64K test with maximum errors of 5.51% (p50) and 4.87% (p95).
- **Whole-model concurrency.** Frozen predictor v3 [passed 72/72 held-out paths](../1-report/simulator/kimi-concurrent-20261104.md). This work also found that running the profiler left later timings 17% to 20% slower, so clean timing was separated from profiling.
- **Expanded evaluation.** Frozen v5 [passed 784 of 792 decode configurations](../1-report/simulator/kimi-simulator-experiment-20261117.md). **The eight failures made the overall evaluation fail.**
- **Small effects.** The [relative predictor](../1-report/simulator/kimi-delta-simulator.md) could not reliably resolve 2% to 3% gains.
- **Diagnosis and repair.** The slow steps came from CPU position generation, deduplication and sorting. The [repaired whole-step model](../../results/kimi-step-repair-v2/REPORT.md) passed all eight on a fresh prompt.

## Phase 10: Repairing split decode (November 18 to 22)

**Why.** An [offline sweep](../../results/kimi-config-sweep-20261118/README.md) showed the reference backends beating `split` in all 84 primary cells. The split path itself was too slow.

**Repair.** [Full-history decode now uses ranges](../../results/kimi-full-history-range-20261118/README.md). At 512K with 4,096-token blocks and 0% CPU, 16 steps fell from 10.03 s to 3.23 s.

**Lost and delayed runs.**

- A planned [simulator recalibration](../../results/kimi-repaired-simulator-20261119/README.md) (`e14ac7d6`) was cancelled in the queue and recorded no trajectories.
- The first [fair-split job](../../results/kimi-fair-split-512k-20261119/submission.txt) (`31151bd8`) lost its results when its `/dev/shm` directory disappeared.
- The rerun (`3dfd5679`) waited more than six hours in a congested queue. [Incident record](../3-out-of-scope/operations/nebula20-gpu-queue-incident-20261122.en.md)

**What the rerun showed.** At 512K, GPU-only took 1,769 ms. Fixed CPU shares of 12.5%, 25% and 50% took 2,465, 3,946 and 6,919 ms. **A fixed split was slower, and the simulator's central prediction was not supported.** [Simulator README](../../results/kimi-two-ended-sim-20261122/README.md#update-from-the-measured-fixed-share-run)

## Phase 11: Two-ended CPU/GPU decode (November 22 to 23)

Nineteen measured runs, recorded in full in the [final record](../1-report/kimi-two-ended-cpu-gpu-20261123.md#runs).

1. **Fixed cost.** The penalty of splitting was only 0.71 ms per layer, which corrected a written expectation of a 17% to 22% slowdown at 512K.
2. **Asynchronous merge.** It removed host waiting. Two-ended decode tied GPU-only at 512K and won by 3.52% at 1M.
3. **Native CPU kernel.** The first working version was slower than PyTorch. The rewrite ran 2.85 times as fast.
4. **Core placement.** Six CPU-team cores and six host cores was the best division.
5. **Fairer baselines.** Giving GPU-only its fastest tile and up to 24 host CPUs cut the claimed gains. Early figures of 7.00% and 12.71% were replaced.
6. **Retrieval plus split.** We predicted a tie or loss on fine10. **The prediction was wrong**, and the combination was fastest.
7. **Unstable fine10 timing.** Identical fine10 work took 2,372 to 2,960 ms at 1M across jobs, and the cause was not identified. This is why the last run timed every path in one job.
8. **Final matrix (`a71d3a4a`).** It reported 4.33% and 11.46% for the full-history split, and 13.63% and 23.08% for fine10 plus the paced split. Superseded by step 10.
9. **Fine10 stage profile (`b82e21e2`, `81ff0768`).** Asked why the combination gained more than its two parts. 71% to 73% of fine10's GPU-only time is a single-thread host copy, and on an idle server fine10 was about 30% faster than in step 8.
10. **Final matrix on an idle server (`82f62bc9`).** The [headline result](../1-report/evidence-map.md#headline-speed): 10.33% and 14.00% for the full-history split, 32.67% and 38.71% for fine10 alone, and 38.07% and 45.64% for fine10 plus the paced split. The gains are less than additive.
11. **Parallel copy and batched CPU claims (November 24 to 25).** The fine10 copy was moved to a native thread team, and the split's CPU side began passing each claim to the kernel in one call. While the course queue was full, the cases first ran on a rented machine with the same GPU, where both changes were Faster but the split became 4.4% to 4.6% slower than fine10 alone. **On `nebula20` (`dc2a7a6e`) the split stayed ahead: 9.05% and 11.01% faster than optimized fine10 GPU-only, and 45.91% and 56.07% faster than full-history GPU-only.** The rented machine's CPU team was a quarter to two fifths as fast. [Section 15](../1-report/kimi-two-ended-cpu-gpu-20261123.md#15-parallel-copy-and-batched-cpu-claims)

## Phase 12: Scope decisions and remaining work

**Agreed scope.**

- The report covers **decode acceleration for context that accumulates incrementally**. Prefill is out of scope.
- The proposal's hybrid-versus-standard sparsity comparison is **deliberately not run**. The report describes it as a scope change and future work.
- The final configuration was chosen and reported on the same 512K and 1M prefixes. The project owner waived the fresh-prefix rule for this phase.

**Answer quality at 512K and 1M (November 23 to 24).** Jobs `ed2b47e5` and `7cb908b3` asked 24 synthetic questions per length on all four paths. Every path scored 23/24 at 512K. At 1M, `full-gpu` and `full-split` scored 15/24 and the two fine10 paths 16/24. No faster path answered fewer questions than GPU-only, and the exact split matched GPU-only on every question. Each length used one passage, so a small loss cannot be ruled out. [Quality status](../1-report/quality-status.md)

**Remaining.** The team writes the final report and presents on December 1, 2026.
