# Independent evaluation of the simulator and its profiling inputs

> **Label: IN REPORT (methodology).** Simulator work (phase 9). Report what it found and how it shaped the method, not its speed predictions. Quote only the numbers listed in the [evidence map](../evidence-map.md#simulator-methodology). See the [documentation map](../../README.md) for labels.

The experiments ran on November 3–4, 2026 (Toronto time). The input manifest and protocol document the prespecified tests and subsequent addenda. [`simulator-inputs.json`](../../../results/kimi-simulator-proof-20261103/simulator-inputs.json) · [`protocol`](kimi-simulator-proof-protocol-20261103.md)

The evidence supports an initial decode performance simulator for the tested hardware and software paths. It covers fixed global CPU shares in the real model, block-selection traces from the GPU baseline, serial split execution, and component paths that passed independent thresholds. Whole-model concurrency had yet to be implemented at this checkpoint. Whole-model speedup and arbitrary concurrent pipelines need separate measurement.

The evaluation checked independent prediction error, numerical reproducibility and partition ranking, then investigated state drift, thread waiting, internal affinity and working-set nonlinearity. Across runs, 115,416 formal timings were collected. Acceptance depended on the validation criteria.

## Acceptance results

Each held-out path had to meet five criteria: p50 error ≤10%, empirical p95 error ≤20%, at least 90% of step medians within 15%, a selected partition within 5% of the fastest measured partition, and median total time over 16 forward steps within 10%. Each independent single-layer case also had to meet the 10% and 20% limits for p50 and p95.

| Evaluation | Max p50 error | Max p95 error | Partition selection | Outcome |
|---|---:|---:|---|---|
| Initial short-context model, 8K/12K blind test (12 paths) | 2.97% | 10.06% | Selected the fastest partition in all 4 groups | Passed |
| Joint model, 64K blind test (6 paths) | 5.51% | 4.87% | Selected the fastest partition in both groups | Passed |
| Joint model, 8K/12K regression check on previously observed data | 2.86% | 11.68% | Selected the fastest partition in all 4 groups | Passed regression check |
| Packed serial execution with an isolated thread pool, 48 held-out cases | 4.50% | 10.94% | Within 5% of the fastest choice for each measured layer state | Passed |
| Packed concurrent execution in the same environment, CPU share 0.25, 16 cases | 6.66% | 8.52% | Selection met the threshold when all candidates were available | Passed |

The 16-step forward test with 64K blind test has a maximum total time error of 5.04%; the first version of the short domain is 1.39%, and the short domain regression of the joint model is 2.92%. All 16 stepwise medians of the model paths that were retained are within the 15% threshold.

The joint predictor was fitted using 4K, 16K, 32K and 128K timings. The 64K measurements were collected after freezing. For each candidate CPU share, the predictor repartitioned the blocks selected by the GPU baseline at each layer. It required no block-selection or routing traces from a run of the candidate partition. The same check gave consistent results for the initial short-context model.

Main documents:

- [`model-predictor-joint-v2.json`](../../../results/kimi-simulator-proof-20261103/model-predictor-joint-v2.json): Non-negative geometric cost predictor for real models.
- [`model-long-validation-v2.json`](../../../results/kimi-simulator-proof-20261103/model-long-validation-v2.json): 64K evaluation on data held out of fitting.
- [`model-short-regression-v2.json`](../../../results/kimi-simulator-proof-20261103/model-short-regression-v2.json): Short-domain regression check of the joint model.
- [`replay-predictor-isolated-v4.json`](../../../results/kimi-simulator-proof-20261103/replay-predictor-isolated-v4.json): Controlled component cost model; packed is interpolated by a proportional allocation/retrieval ratio, adapter is regression by interval/tile/token scale.
- [`replay-validation-isolated-v4-audited.json`](../../../results/kimi-simulator-proof-20261103/replay-validation-isolated-v4-audited.json): Pass/reject marks per case and per path.
- [`validation-table.csv`](../../../results/kimi-simulator-proof-20261103/validation-table.csv): Prediction and real-test table.

The regression coefficients are empirical parameters. Neither those coefficients nor inclusive profiler durations measure GPU busy time directly.

## Capturing the actual model state

Captured and reloaded state included the complete MLA prefix on CPU, selector bounds, KDA recurrent and convolution caches, input IDs, and the actual layer queries, KV, selected positions, projection weights and reference outputs. The 63 frozen tensor files totaled approximately 6.01 GB. Raw logits, timings and diagnostics were stored separately.

Large tensors are not allowed to enter Git under the existing `*.pt` rules. They must be downloaded and verified before being released to the server RAM directory. During migration replication experiments, `artifacts/`, `artifacts-long/`, and `*-logits.pt` for each run must be copied together; only the source code should be copied, excluding these assets.

Independent process re-testing of the same variant is in progress: Q hash, block selection, MoE routing, and logits hash for 42 diagnostic trajectories are all consistent; logits of the complete training trajectories saved in 24 groups are consistent bit-by-bit across processes; and 396 repeated trajectories within the process are consistent bit-by-bit. All tensor contents hash, 11 source code snapshots, sample count, and original percentiles are audited.

This solves the validity of the "whether the starting state is the same" in this round of measurements. The 4.523% logits L2 drift from the previous round of additional control is still an unfully attributed historical anomaly, and it has not been rewritten in the old record with the new results.

The numerical order of calculation of **cross-division ratio** will change, and the subsequent Q, MoE routing and a small number of selected blocks may also change. Therefore, it is necessary to retain the true trajectory of each path at the same time, as well as the single-layer replay of the same true layer input. Inputting the same token does not necessarily mean that the internal workload is necessarily the same. This does not constitute an answer quality, EOS or lossless generation conclusion.

## Reproducing the variation in concurrent timing

An independent-process ABBA test examined the packed concurrent path with 128K history, fine10 selection and .25 CPU share. Each path contributed 200 formal samples. The second half reversed the order of interleaved and contiguous runs.

| OpenMP waiting strategy / Execution order | Two processes p50 (ms) | Two processes p95 (ms) |
|---|---|---|
| Default / Random crossover path | 5.969 / 5.799 | 9.789 / 10.927 |
| Default / Repeatedly repeat the same path | 2.123 / 2.081 | 5.221 / 2.127 |
| PASSIVE / Random interleaved paths | 2.357 / 2.289 | 2.556 / 2.577 |
| PASSIVE / Repeatedly follow the same path | 1.738 / 1.548 | 2.067 / 1.651 |

Only reducing the switch interval of Python from 5ms to 100µs does not reproduce the improvement of PASSIVE on large work sets. A single thread can reduce some short task overhead, but it makes the 128K full concurrent mixed paths slow down, and cannot be unified to replace multi-threaded.

Pre-execution, OpenMP waiting behavior, and thread pool state must be entered into a cost contract. Concurrent execution cannot be unconditionally classified as `max(CPU,GPU)`, nor can the average of a random matrix be used for any real program execution order. Diagnostic timelines and clean timing are separate; the former changes the execution state and cannot replace the latter.

Verification later: After the initial "entry binding verification", 3 internal threads still allowed the use of all logical CPUs from 0–23. The correction experiment restricted all startup threads before `torch.set_num_threads`, set their core groups before worker initialization, and verified all thread masks after each case's thermal peak. Final controlled environment: main thread/its calculation thread 0–3, CPU worker/its calculation thread 6–9; in real-world testing, 11 main side/driver threads and 4 worker side threads all matched the masks, with no SMT core mixing.

The size of the workload also has non-linearity. The same real training Q/KV prefix-derived inputs, packed sequential full-CPU attention in the 4097, 8192, and 12288 token range is around 1.21, 3.00, and 5.08ms. We also measured the intermediate length and the tile boundaries of 8192/8193 and 12288/12289. This supports workload-related cost modeling; without hardware counters, we cannot infer the specific L3 miss rate or DRAM saturation.

Server `perf_event_paranoid=4` rejected perf events including task-clock. Rejected record retention; `/proc` statistical analysis of thread-by-thread CPU execution/execution queue waiting, thread CPU clock, masking, and GPU remote monitoring; no change to system permissions. Software scheduling attribution is supported by controlled experiments, while hardware bandwidth causal attribution remains limited.

## Remaining failures

The first version component predictor that waits by default and randomly interleaves has not passed independent acceptance, and the original data is retained. Its packed features were mistakenly used for the original selection block interval number, and later corrected by continuous calculation intervals after gathering. The intermediate candidate is PASSIVE but not fixed internal threads, and the training residual is still too large, and it did not obtain a verification pass mark.

Out of the 144 points left in the final controlled component predictor, two points still did not meet the 10% p50 threshold:

| Path | Failure point | p50 error | Handle |
|---|---|---:|---|
| Single-layer adapter, CPU share=1 | hold8K/full/step0/layer26 | 10.32% | This variant refuses to automatically predict/decide |
| packed concurrent, CPU share=1 | hold12K/full/step15/layer3 | 12.39% | This variant refuses to automatically predict/decide |

The remaining 142 points meet the p50 threshold, and all 144 points meet the p95 threshold. There is no rounding 10.32% to pass, no loosening the threshold, deleting points, or repeatedly running until it passes by chance. The three packed serial work allocation ratios are all passed; the adapter and packed concurrent share0/.25 are passed respectively. The full CPU worker path is not equal to the inline serial full CPU path, and the cost cannot be exchanged.

The component report previously merged the full/fine10 and different layer samples into a single distribution, which incorrectly affected the aggregation judgment; it was subsequently separated by fraction, with each true layer status separately accepted and compared for division, and a new regression test was added. The original report was retained, and `*-audited.json` was the correct result; both case‑by‑case failures were retained before and after the correction.

The whole-model path with CPU share 1 passed its independent **total-time** threshold. The component errors can differ from the end-to-end error. The initial simulator can use the validated whole-call model. Reordering stages or varying shares by layer requires a separate composition test.

## Input requirements and reproduction

Real model range: same CPU/GPU and frozen software stack, Kimi BF16, batch1, 4 intra-op threads, 1 inter-op thread, disabled TF32; reference prefill, 20 FLA KDA +7 MLA, short convolution still PyTorch reference fallback. Training prefix4K/16K/32K/128K, 16 consecutive teacher-forced steps; each path 1 complete warm-up trajectory +6 official trajectories, only recover state between trajectories. Also retain a small amount of greedy execution control with 16 step limit.

The full model retains the allowed 0–23 logical CPU masks of the original process, and the startup record has been verified to be consistent. The isolation component uses two separate physical core groups of 4 cores each, with a concurrent computing core budget of 8, and cannot be mistaken for a total of only 4 cores. The costs of both environments are separately labeled.

CPU share is 0/.25/1, selector fraction is .1/1; the actual number of selected and the boundary are taken from the record, fine10 is not forced to be exactly 10%; CPU share only allocates attention calculation for MLA selected KV, and the weight/KDA is always on the GPU.

The official model time is the wall clock from forward to CUDA completion, including selector, current KV append and all layers; it does not include model loading, tokenization, prefix recovery, diagnostic hash andargmax. The total time of 16 steps is the sum of forward time, not the service request delay when including all application logic.

Components use real 4K/16K layer state calibration and 8K/12K independent state verification, with training prefix derived points. Packed does not include Q absorption/final value projection/selector; single-layer adapters include projection but do not include selector/current append. Components do not have complete model weights permanently resident and cannot directly replace resident model costs. Controlled core groups, waiting strategies, and execution order must match. Derived calibration covers parts with the same shape, and components leave out the test cases for new real tensors and independent processes.

```bash
python analysis/audit_kimi_sim_proof.py results/kimi-simulator-proof-20261103 --output /tmp/kimi-proof-audit.json
python analysis/kimi_sim_predict.py evaluate \
  --input results/kimi-simulator-proof-20261103/long-validation-r1/validate.jsonl \
  --predictor results/kimi-simulator-proof-20261103/model-predictor-joint-v2.json \
  --output /tmp/kimi-proof-model-validation.json
```

Requires torch/numpy. Output exclusive creation to avoid overwriting history. Source code and commands are frozen in 11 run directories; GPU runs in order of the course queue. 17 local protocol/predictor tests passed; 15 CPU/CUDA checks of capture task twice passed; all replay execution performs real CUDA value checks, and 58 training/validation case verification masks of isolated thread pools.

Not extrapolated to 1M, other hardware/model/precision, batching, short convolution after optimization, prefill pipeline, arbitrary interleaving concurrency or layer-by-layer online partitioning. Experience p95 is not a rare tail latency SLA. The complete simulation framework and automatic calibration during production loading have not yet been implemented, and the default kernel and configuration remain unchanged.

All 11 experiment snapshots are COMPLETE. Content audit details see [`audit.json`,](../../../results/kimi-simulator-proof-20261103/audit.json), and final resource release details see `resource-release.json`. No 1M runs, commits/pushes, or notifications to others were performed.
