# Experiment index

> **Label: CONTEXT.** Navigation page listing every experiment. Each section heading carries its report label: **In report**, **Context** or **Out of scope**. See the [documentation map](../README.md) for labels.

One row per experiment, oldest first within each phase. Every entry under `results/` appears here. Run folders are frozen, so do not rename or edit them.

## Status labels

| Status | Meaning |
|---|---|
| **current** | The result stands and can be cited within its stated scope. |
| **superseded** | A later run or decision replaced it. Keep it for history. |
| **failed** | A predefined gate failed, or the run lost its results. |
| **cancelled** | Stopped before producing the intended result. |
| **reference** | Ran off the course server. Kept for reference, not cited in the report. |

## Qwen baselines and retrieval (phases 1 and 2)

**Report use: Context.**

| Date | Experiment | Question | Outcome | Status |
|---|---|---|---|---|
| Oct 13 | [round1.out](../../results/round1.out), [round1-1013-fla.out](../../results/round1-1013-fla.out), [round1-refgdn.out](../../results/round1-refgdn.out) | Do the environment, PCIe, GDN kernels and B1/B2/B3 work? | Baselines measured on the 2080 Ti. | superseded |
| Oct 13 to 15 | [round2.out](../../results/round2.out), [round3.out](../../results/round3.out), [round4.out](../../results/round4.out), [round5.out](../../results/round5.out) | Do 9B, RULER and k-means coverage work? | Dense 9B hit out-of-memory at 32K and 64K. With offloaded prefill, B2 and B3 reached 128K. | superseded |
| Oct 13 | [summary-1013.md](../../results/summary-1013.md) | What did the first rounds measure? | Table of early runs, including failures. | superseded |
| Oct 18 | [stage2-20261018-0950Z](../../results/stage2-20261018-0950Z/acceptance-report.txt), [source manifest](../../results/stage2-source-manifest.json) | Does clustered retrieval help Qwen 2B at 32K? | Accepted. B1 at 39.99 ms/token stayed faster than the best retrieval at 70.03. | superseded |

## Model selection (phase 3)

**Report use: Context.**

| Date | Experiment | Question | Outcome | Status |
|---|---|---|---|---|
| Oct 19 | [open-model-screen-20261019](../../results/open-model-screen-20261019/screen.json) | Which open models could fit the study? | Metadata screen of candidates. | superseded |
| Oct 19 | [model-selection-27b-20261019.json](../../results/model-selection-27b-20261019.json), [sources](../../results/model-selection-27b-sources-20261019/) | Is Qwen 27B a good integration candidate? | Candidate at that stage, later replaced by Kimi. | superseded |
| Oct 19 | [larger-hybrid-capacity-20261019.json](../../results/larger-hybrid-capacity-20261019.json) | Do larger hybrid models fit? | Capacity estimates only. | superseded |
| Oct 19 | [deltanet-model-screen-20261019](../../results/deltanet-model-screen-20261019/screen.json) | Which DeltaNet-family model creates KV pressure on 96 GB? | Kimi Linear is the candidate. | current |
| Oct 20 | [main-model-selection-20261020.json](../../results/main-model-selection-20261020.json) | Which model is the main experiment? | Kimi Linear 48B-A3B, BF16, batch 1. | current |

## Kimi capacity, retrieval and 1M (phases 4 and 5)

**Report use: In report for the absorbed GPU-only control and fine10, Context otherwise.**

| Date | Experiment | Question | Outcome | Status |
|---|---|---|---|---|
| Oct 19 to 20 | [kimi-capacity-preparation-20261019](../../results/kimi-capacity-preparation-20261019/decode-tps/summary.json) | Can the real model reach 1M? | Yes. 1.03 tokens/s at 1M, 92.50 GiB peak. | current |
| Oct 20 | [kimi-bottleneck-20261020](../../results/kimi-bottleneck-20261020/state.json) | Where does 1M time go? | Attention and casts 44.9%, MLA expansion 36.6%, KV transfer 17.3% of GPU activity. | current |
| Oct 21 | [kimi-latent-baseline-20261021](../../results/kimi-latent-baseline-20261021/experiment-summary.json) | Does absorbed MLA speed up exact decode? | Yes. 1.03 to 4.296 tokens/s at 1M. | current |
| Oct 22 | [kimi-selective-pilot-20261022](../../results/kimi-selective-pilot-20261022/pilot-summary.json) | Do coarse block policies pass? | No policy passed the speed and quality gate. | failed |
| Oct 22 | [kimi-selective-diagnostic-20261022](../../results/kimi-selective-diagnostic-20261022/summary.json) | Why did answers fail? | Target blocks were omitted before output diverged. | current |
| Oct 22 | [kimi-selective-rescue-20261022](../../results/kimi-selective-rescue-20261022/summary.json) | Does adding missing blocks restore answers? | Yes, on both failed examples. | current |
| Oct 22 | [kimi-microbound-20261022](../../results/kimi-microbound-20261022/summary.json) | Does fine10 fix retrieval at 32K and 128K? | 48/48 held-out cases. About 25.5% to 25.8% faster at 128K. | current |
| Oct 23 | [kimi-microbound-1m-20261023](../../results/kimi-microbound-1m-20261023/summary.json) | Does fine10 hold at real 1M? | About 1.83× faster, but 3/4 answers, so the quality gate failed. | failed |

## 1M failure diagnosis (phase 6)

**Report use: In report (limitations).**

| Date | Experiment | Question | Outcome | Status |
|---|---|---|---|---|
| Nov 2 | [Offline audit](../1-report/1m-quality-diagnosis/kimi-1m-two-hop-audit-20261102.md) | Was the failed question scored correctly? | Scoring and limits were correct. Model stopped after the first hop. | current |
| Nov 3 | [kimi-twohop-diagnostic-20261103](../1-report/1m-quality-diagnosis/kimi-twohop-diagnostic-20261103.md) ([data](../../results/kimi-twohop-diagnostic-20261103/summary.json)) | Does the question work in a short context? | 4/4 on both backends. | current |
| Nov 3 | [kimi-singlehop-1m-20261103](../1-report/1m-quality-diagnosis/kimi-singlehop-1m-20261103.md) ([data](../../results/kimi-singlehop-1m-20261103/state.json)) | Is it retrieval or composition? | Stopped at 307,200 prefill tokens with 0 quality results. | cancelled |

## Flash prefill (phase 7, outside the report's scope)

**Report use: Out of scope.**

| Date | Experiment | Question | Outcome | Status |
|---|---|---|---|---|
| Nov 3 | [kimi-prefill-flash-20261103](../3-out-of-scope/flash-prefill/kimi-prefill-flash-20261103.md) ([data](../../results/kimi-prefill-flash-20261103/summary.json)) | Is Flash faster on the MLA component? | 1.30× at 8K, 2.74× at 32K. | current |
| Nov 3 | [kimi-prefill-model-20261103](../3-out-of-scope/flash-prefill/kimi-prefill-model-20261103.md) ([data](../../results/kimi-prefill-model-20261103/summary.json)) | Does it pass on the whole model? | STOPPED_GATE at 5.612% logit difference. | failed |
| Nov 3 | [kimi-prefill-drift-20261103](../3-out-of-scope/flash-prefill/kimi-prefill-drift-20261103.md) ([data](../../results/kimi-prefill-drift-20261103/summary.json)) | What causes the drift? | Appears without Flash. All six answers agreed. | current |
| Nov 3 | [kimi-prefill-factorial-20261103](../3-out-of-scope/flash-prefill/kimi-prefill-factorial-20261103.md) ([data](../../results/kimi-prefill-factorial-20261103/summary.json)) | Do boundary and merge order matter? | Both change BF16 rounding and final logits. | current |
| Nov 3 | [kimi-prefill-quality-20261103](../3-out-of-scope/flash-prefill/kimi-prefill-quality-20261103.md) ([data](../../results/kimi-prefill-quality-20261103/summary.json)) | Does Flash keep answers at 32K and 128K? | 12/12 each, but STOPPED_GATE at 128K from a 256-token cap. | failed |
| Nov 3 | [kimi-prefill-stop512-20261103](../3-out-of-scope/flash-prefill/kimi-prefill-stop512-20261103.md) ([data](../../results/kimi-prefill-stop512-20261103/summary.json)) | Was the 128K stop only the cap? | Yes. Both correct with a 512-token cap. | current |
| Nov 3 | [kimi-prefill-fine10-combo-20261103](../3-out-of-scope/flash-prefill/kimi-prefill-fine10-combo-20261103.md) ([data](../../results/kimi-prefill-fine10-combo-20261103/combo-summary.json)) | Does Flash plus fine10 work at 128K? | 12/12 each, 2.260× median total-time speedup. | current |

## CPU split and simulator (phases 8 and 9)

**Report use: Context for the first CPU split, In report (methodology) for the simulator.**

| Date | Experiment | Question | Outcome | Status |
|---|---|---|---|---|
| Nov 3 | [kimi-cpu-split-20261103](cpu-split-first-attempt/kimi-cpu-split-20261103.md) ([data](../../results/kimi-cpu-split-20261103/summary.json), [plan](cpu-split-first-attempt/kimi-cpu-split-plan-20261103.md)) | Is the split correct, and can a cost model choose it? | Correct. The cost model failed its gate. | failed |
| Nov 3 | [kimi-simulator-profile-20261103](../1-report/simulator/kimi-simulator-profile-20261103.md) ([protocol](../1-report/simulator/kimi-simulator-profile-protocol-20261103.md), [data format](../1-report/simulator/kimi-simulator-profile-data-20261103.md), [folder](../../results/kimi-simulator-profile-20261103/)) | What should a simulator measure? | 61,950 timings. Concurrent paths were unstable. | current |
| Nov 3 to 4 | [kimi-simulator-proof-20261103](../1-report/simulator/kimi-simulator-proof-20261103.md) ([protocol](../1-report/simulator/kimi-simulator-proof-protocol-20261103.md), [inputs](../../results/kimi-simulator-proof-20261103/simulator-inputs.json)) | Can profiling predict a held-out length? | Passed at 64K. Two single-layer variants failed. | current |
| Nov 4 | [kimi-concurrent-20261104](../1-report/simulator/kimi-concurrent-20261104.md) ([protocol](../1-report/simulator/kimi-concurrent-protocol-20261104.md), [inputs](../../results/kimi-concurrent-20261104/simulator-inputs.json)) | Does whole-model concurrency validate? | 72/72 paths and 12/12 decision groups. | current |
| Nov 4 to 17 | [kimi-expanded-20261104](../../results/kimi-expanded-20261104/final-independent-v5-20261117/REPORT.md) ([protocol](../1-report/simulator/kimi-expanded-profile-20261104.md), [diagnosis](../1-report/simulator/kimi-simulator-experiment-20261117.md)) | Does v5 cover 1M, threads and prefill? | 784 of 792 decode configurations passed, so the overall test failed. | failed |
| Nov 15 | [kimi-workload-dev-20261115](../../results/kimi-workload-dev-20261115/partial-independent-v1/report.md) | Can a workload simulator replay requests? | Working simulator, with training-trace comparison. | current |
| Nov 15 | [kimi-delta-dev-20261115](../../results/kimi-delta-dev-20261115/REPORT.md) ([record](../1-report/simulator/kimi-delta-simulator.md)) | Can predictions resolve 2% to 3% gains? | No. Neither candidate was reliable. | failed |
| Nov 17 to 18 | [kimi-position-correction-v1](../../results/kimi-position-correction-v1/REPORT.md) | Can CPU position costs explain slow steps? | Recovered direction and part of the size. Replaced by v2. | superseded |
| Nov 18 | [kimi-step-repair-v2](../../results/kimi-step-repair-v2/REPORT.md) ([result](../../results/kimi-step-repair-v2/result/REPORT.md)) | Does a whole-step model fix all eight failures? | All eight passed on a fresh prompt. | current |

## Split repair (phase 10)

**Report use: In report (methodology) for the config sweep, range repair and two-ended simulator. Context for the cancelled and lost runs.**

| Date | Experiment | Question | Outcome | Status |
|---|---|---|---|---|
| Nov 18 | [kimi-config-sweep-20261118](../../results/kimi-config-sweep-20261118/README.md) | Which split configurations win on archived traces? | Reference backends were faster in all 84 primary cells. | current |
| Nov 18 | [kimi-full-history-range-20261118](../../results/kimi-full-history-range-20261118/README.md) | Does range-based preparation fix full-history split? | 10.03 s to 3.23 s at 4,096-token blocks and 0% CPU. | current |
| Nov 19 | [kimi-repaired-simulator-20261119](../../results/kimi-repaired-simulator-20261119/README.md) | Can the repaired path be recalibrated? | Task `e14ac7d6` was cancelled in the queue with 0 recorded trajectories. | cancelled |
| Nov 19 | [kimi-fair-split-512k-20261119](../../results/kimi-fair-split-512k-20261119/submission.txt) | Are fixed shares faster at 512K? | Job `31151bd8` lost its results with its `/dev/shm` directory. | failed |
| Nov 21 to 22 | [kimi-fair-split-512k-r2-20261121](../../results/kimi-fair-split-512k-r2-20261121/result/measure.jsonl) | Same question, rerun as `3dfd5679` | Every fixed share was slower than GPU-only. | current |
| Nov 22 | [kimi-two-ended-sim-20261122](../../results/kimi-two-ended-sim-20261122/README.md) | What should two-ended decode gain? | Predictions, not supported by the measured fixed-share run. | superseded |
| Nov 22 | [kimi-two-ended-512k-20261122](../../results/kimi-two-ended-512k-20261122/PROTOCOL.md) | Protocol and gates for two-ended decode | Holds no measurements. The overhead probe ran the first two-ended cases. | superseded |

## Two-ended decode (phase 11)

**Report use: In report.**

Run numbers match the [final record](../1-report/kimi-two-ended-cpu-gpu-20261123.md#runs).

| # | Date | Experiment | Job | Question | Outcome | Status |
|---:|---|---|---|---|---|---|
| 1 | Nov 22 | [kimi-overhead-probe-20261122](../../results/kimi-overhead-probe-20261122/README.md) | `0c44579a` | What is the fixed cost of splitting? | 0.71 ms per layer. Two-ended tied GPU-only at 512K. | current |
| 2 | Nov 23 | [kimi-async-merge-20261123](../../results/kimi-async-merge-20261123/README.md) | `763ae041` | Does a non-blocking merge remove that cost? | Bit-identical and slightly faster, still a tie. | current |
| 3 | Nov 23 | [kimi-async-merge-1m-20261123](../../results/kimi-async-merge-1m-20261123/README.md) | `f602e80b` | Does the CPU's saving grow with context? | -3.52%, 12/12, Faster. | current |
| 4 | Nov 23 | [kimi-native-cpu-20261123](../../results/kimi-native-cpu-20261123/README.md) | `a3f7afab` | First native kernel package | Cancelled in the queue. No measurements. | cancelled |
| 5 | Nov 23 | [kimi-native-cpu-r2-20261123](../../results/kimi-native-cpu-r2-20261123/README.md) | `e9539010` | Is a coarse-grained kernel faster? | Not yet: 7.6% slower than PyTorch at six threads. | superseded |
| 6 | Nov 23 | [kimi-native-cpu-r3-20261123](../../results/kimi-native-cpu-r3-20261123/README.md) | `064068c6` | Does rewriting the hot paths help? | 2.85x on the CPU. Its end-to-end gains were later replaced. | current |
| 7 | Nov 23 | [kimi-native-teams-20261123](../../results/kimi-native-teams-20261123/README.md) | `02c59489` | Do more threads or smaller chunks help? | Six threads and chunk 64 are best. | current |
| 8 | Nov 23 | [kimi-native-hosts-20261123](../../results/kimi-native-hosts-20261123/README.md) | `de45a166` | Was the slowdown core contention? | Yes. Six and six is the best split. | current |
| 9 | Nov 23 | [kimi-rounding-control-20261123](../../results/kimi-rounding-control-20261123/README.md) | `56ee7390` | Which GPU tile is fastest, and how large is rounding drift? | Drift control stands. Its -7.00% and -12.71% were replaced. | superseded |
| 10 | Nov 23 | [kimi-retrieval-split-20261123](../../results/kimi-retrieval-split-20261123/README.md) | `ed1deb89` | Does the split help on the retrieved set? | Yes. The written prediction of a tie or loss was wrong. | superseded |
| 11 | Nov 23 | [kimi-host-baseline-20261123](../../results/kimi-host-baseline-20261123/README.md) | `e3fdeb35` | Do gains survive a GPU-only baseline with every core? | Yes, smaller. Replaced by run 14. | superseded |
| 12 | Nov 23 | [kimi-fine10-hosts-20261123](../../results/kimi-fine10-hosts-20261123/README.md) | `c3b72eff` | Is fine10 faster on fewer host CPUs? | In this job, yes. The result did not repeat. | superseded |
| 13 | Nov 23 | [kimi-split-quality-20261123](../../results/kimi-split-quality-20261123/README.md) | `3f0ee291` | Do the paths change answers at 128K? | All four paths 24/24. | current |
| 14 | Nov 23 | [kimi-final-matrix-20261123](../../results/kimi-final-matrix-20261123/README.md) | `a71d3a4a` | Which path wins in the same rounds? | Ran while another user's CPU job was visible. Replaced by run 17. | superseded |
| 15 | Nov 24 | [kimi-fine10-stages-20261124](../../results/kimi-fine10-stages-20261124/README.md) | `b82e21e2` | Where does fine10 GPU-only time go? | 71% to 73% is a one-thread host copy. | current |
| 16 | Nov 24 | [kimi-fine10-stages-r2-20261124](../../results/kimi-fine10-stages-r2-20261124/README.md) | `81ff0768` | Was run 15's timing a one-off? | No. Every case within 1%. | current |
| 17 | Nov 24 | [kimi-final-matrix-r2-20261124](../../results/kimi-final-matrix-r2-20261124/README.md) | `82f62bc9` | What does the matrix measure on an idle server? | **Headline figures.** | current |
| 18 | Nov 25 | [kimi-fine10-optimized-runpod-20261124](../../results/kimi-fine10-optimized-runpod-20261124/README.md) | RunPod `8cgdgfouxtst55` | Does the split still help fine10 once the copy is fixed? | Rented machine, same GPU. Not comparable with `nebula20`; not used in the report. | reference |
| 19 | Nov 25 | [kimi-fine10-optimized-20261124](../../results/kimi-fine10-optimized-20261124/README.md) | `dc2a7a6e` | Does the split still help fine10 once the copy is fixed? | Yes. Both changes Faster, and the optimized split is 9.05% (12/12) and 11.01% (11/12) faster than optimized fine10 GPU-only. | current |

## Answer quality at 512K and 1M

**Report use: In report.**

<!-- QUALITY-512K-1M-INDEX:START -->
| Date | Experiment | Job | Question | Outcome | Status |
|---|---|---|---|---|---|
| Nov 23 | [kimi-quality-512k-1m-20261123](../../results/kimi-quality-512k-1m-20261123/README.md) | `ed2b47e5` (512K), `7cb908b3` (1M) | Do the paths keep answer quality at 512K and 1M? | 512K: all four paths 23/24. 1M: `full-gpu` and `full-split` 15/24, `fine10-gpu` and `fine10-paced` 16/24. No faster path lost a question at 512K; at 1M `fine10-gpu` lost 1 and gained 2. See [quality status](../1-report/quality-status.md). | current |
<!-- QUALITY-512K-1M-INDEX:END -->

## Support files

| File | Role |
|---|---|
| [FROZEN_SOURCES.json](../../results/FROZEN_SOURCES.json) | Maps archived source packages to the tracked frozen sources |
