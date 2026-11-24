# Whole-model concurrency and independent validation of CPU/GPU partitioning

> **Label: IN REPORT (methodology).** Simulator work (phase 9). Report what it found and how it shaped the method, not its speed predictions. Quote only the numbers listed in the [evidence map](../evidence-map.md#simulator-methodology). See the [documentation map](../../README.md) for labels.

All 72/72 paths and 12/12 partition-selection groups passed the frozen thresholds. This validates the measured whole-model serial and within-layer concurrent paths for 4K–128K contexts, full/fine10 selection and fixed global CPU shares. Hardware equivalence for the full 1M range and arbitrary new schedules remains untested.

Protocol: [kimi-concurrent-protocol-20261104.md](kimi-concurrent-protocol-20261104.md). Data root: `results/kimi-concurrent-20261104/`.

## Implementation and timing scope

`KimiCapacityOffload` adds an explicit `split_execution='concurrent'` mode. The seven MLA layers share a persistent CPU worker. After copying the absorbed query to the host, the worker and GPU compute their partitions concurrently. The main thread waits for the CPU result, merges per-head partial results using log-sum-exp (LSE), then runs the projection on the GPU. Both execution modes use identical partitions, tiles, precision and merge order. Even on error, the code joins the worker before restoring or releasing KV storage.

Weights and all 20 KDA layers and their state remain on the GPU. CPU share applies only to attention over selected MLA positions. Those positions are sorted by absolute index and split using a fixed global share. Serial execution is the default. This version has neither cross-layer prefetch nor online per-layer scheduling.

The diagram shows the dependencies within one MLA layer under a mixed partition. Adjacent layers still run in the original model order.

```mermaid
flowchart LR
    A[Append KV, select and partition blocks] --> B[Absorb Q on the GPU]
    B --> C[Copy Q to CPU and synchronize]
    C --> D[CPU worker reads KV and computes its partial result]
    C --> E[Transfer the GPU partition and compute its partial result]
    D --> F[Wait for the CPU result and copy it to the GPU]
    E --> F
    F --> G[Merge per-head results with LSE]
    G --> H[Project values and output on the GPU]
```

In the clean 48B calibration at 4K/16K/32K/128K, full logits matched bit for bit across 40 same-share serial/concurrent pairs. The targeted refinement passed another 20 same-share numerical comparisons. In a separate instrumented process, all 56 mixed MLA CPU-branch intervals in the original calibration overlapped actual CUDA kernel activity, compared with zero in the serial control. Each interval measures branch lifetime, which can include time when individual CPU cores are idle.

The formal timer measures synchronized wall time for a model forward pass, including block selection, current-token KV append and every layer. It excludes model loading, tokenization, prefix restoration, diagnostic hashing and argmax. State advances normally between steps and is restored only between trajectories. The sum of forward times covers only part of end-to-end request latency.

## Profiler interference with subsequent timing runs

The original calibration collected a CUDA trace after each workload, then timed the next workload in the same process. A targeted run omitted traces. The GPU0 baselines differed by about 15–16% at 16K/32K/128K on identical inputs, despite matching queries, selected blocks, MoE routes and logits hashes. Median GPU core and memory clocks also matched.

Two fresh processes ran the resident 16K model. Each recorded clean timings, ran an observer-only diagnostic, and timed the model again. One then ran the CPU+CUDA profiler while the other ran the same forward pass with observers only as a sham control. Each phase included a full warm-up and six repeats of a 16-step trajectory.

| Path | profiler p50 before | profiler exit, re-heat after p50 | Amplification | sham amplification |
|---|---:|---:|---:|---:|
| full / GPU0 / serial | 57.447 ms | 68.700 ms | 19.59% | -0.16% |
| full / CPU25% / concurrent | 60.207 ms | 70.709 ms | 17.44% | +0.13% |
| fine10 / CPU25% / concurrent | 59.600 ms | 70.834 ms | 18.85% | -0.35% |

95% interval of resampling based on the entire trajectory: the amplification of the three paths of the profiler is respectively about 19.42–19.80%, 17.16–17.72%, 18.30–19.50%; the sham interval is all within about ±1%. The hash of the same variant across phase/process logits is completely identical. [Original control summary](../../../results/kimi-concurrent-20261104/profiler-residue-summary.json)

This demonstrates that the profiler will leave reproducible additional overheads on the forward path of subsequent threads in the same process on the software stack; its internal mechanism remains unidentified. Moving diagnostics outside the time interval is insufficient to isolate this impact.

The corrected official calibration and verification process does not call the profiler from start to finish, and the diagnosis trace is only used as a separate concurrent evidence. The fitter explicitly rejects timing processes that contain the profiler. The initial `calibration-r1` timing and `predictor-v1/v2.json` retention are excluded from the final clean calibration, without overwriting the old data.

## Frozen predictor and independent validation

The current frozen version is `predictor-v3.json`, and the frozen record is `predictor-freeze-v3.json`. Only use:

- `calibration-clean-r1/calibrate_clean.jsonl`: 4K/16K/32K/128K, share0/.25/.5/.75/1, full/fine10, serial/concurrent.
- `refinement-r1/refine.jsonl`: full/concurrent share.1/.2/.3/.4 for the four preceding prefixes, as well as the full/share0/serial comparison for the new process.

The difference between the clean main calibration and independent supplementary test of GPU0 baseline is 0.40%, 0.53%, 0.19%, 0.89%. The CV retained within the training set according to the full length or full proportion: the maximum error of p50 is 6.39%, and the maximum error of p95 is 8.53%. This is the result of model selection within the training set and cannot replace independent acceptance.

Independent verification uses 24K structured records and 96K new text that were captured only in previous states and not measured decoding time; each path has 32 consecutive teacher-forced steps and six formal trajectories. Nine shares are 0/.125/.25/.375/.5/.625/.75/.875/1, of which four proportions did not participate in the fitting. Two inputs × two fractions × two execution modes × nine shares, totaling 72 paths. When the verification process starts, the predictor hash is frozen and recorded, and it is verified again at the end.

Each path had to meet four criteria: p50 error ≤10%, empirical p95 error ≤20%, at least 90% of step medians within 15%, and error in median full-trajectory forward time ≤10%. Configuration selection was evaluated separately among serial, concurrent and combined candidates. The chosen configuration's measured p50 could exceed the measured best by at most 5%. Each path was scored individually under the original thresholds.

**Independent verification passed, with verification data not used and the model re-fitted.** 432 trajectory segments, 13,824 official token timestamps, and 36 groups of shared sequences with complete logits in bit-by-bit consistency in both serial and concurrent modes. All 72 paths meet the threshold individually, with no deletion configuration or relaxed threshold.

| Acceptance items | Worst real-test results | Pre-launch threshold |
|---|---:|---:|
| Prediction error for each path p50 | 7.20% | ≤10% |
| Prediction error of p95 experience for each path | 6.54% | ≤20% |
| Median error in total time consumption for 32 steps forward | 6.93% | ≤10% |
| Step-by-step median error | Maximum 8.21%; 100% of steps passed for each path | At least 90% steps ≤15% |
| Real-test losses selected by the 12 groups of candidates | Maximum 1.54%; 10 groups are precisely selected and the fastest real test is achieved | ≤5% |

The 12 groups each contain two inputs, two serial, concurrent and joint candidate selection under fraction. Joint selection allows selection between two execution modes and all shares, and the worst loss of the four groups is only 0.0501%. The maximum deviation of 1.54% comes from 24K/fine10, which allows concurrent selection with CPU87.5%, and the actual best is CPU75%. The original threshold results can be seen in [validation-v3.json](../../../results/kimi-concurrent-20261104/validation-v3.json), all results are retained in the path and decision tables.

## Measured benefit of concurrent execution

The table reports p50 whole-forward latency in milliseconds on independent inputs. CPU and GPU shares apply only to MLA attention. All other model computation stays on the GPU. GPU0 uses the same split algorithm as the other entries.

| Input | GPU0 serial | CPU 100% serial | Best mixed concurrent | Mixed proportion |
|---|---:|---:|---:|---:|
| 24K / full | 66.916 | 103.843 | 68.450 | CPU12.5% |
| 24K / fine10 | 67.148 | 57.704 | 62.341 | CPU75% |
| 96K / full | 147.820 | 294.905 | 148.118 | CPU25% |
| 96K / fine10 | 166.899 | 113.768 | 126.151 | CPU87.5% |

In this batch, the best mixed concurrent does not exceed the best endpoint: full-biased GPU0, fine10 biased CPU100% serial. The difference between 96K/full is only about 0.20%, so it cannot be claimed that there is a stable advantage or disadvantage. The full candidate also includes CPU0's concurrent entry; this entry has no CPU branch, so the serial 24K record being about 0.38% faster says nothing about overlap.

The results are consistent with the dependencies of the current implementation: overlaps occur only in the partial stages of each of the seven MLA layers, while query D2H, join, partial H2D, merge, projection, and other model layers remain on the critical path. fine10 only processes a small number of selected KV, and CPU endpoints avoid GPU partition transfer and double branch merging; the hybrid approach may save some computation but increases fixed costs. Independent data confirmed the final selection, but did not precisely attribute the complete latency difference to each stage, and cannot express the correlation as a recognized hardware cost.

Six repeated paths with p50 values at the extreme low end were maximum 7.56%, and all repeated samples and tail samples were retained. The above experience p95 is not a rare tail delay or service SLA guarantee.[Comparison and repeated fluctuation details](../../../results/kimi-concurrent-20261104/summary.json)

## Simulator scope

This is an experience performance simulator built to implement the current real split: for each layer of selected block trajectories in the GPU baseline input, it repartition the candidates based on share, and uses the cost surface predicted by geometric features and the training data selected to predict the complete forward pass. It does not read the timing, block selection, or MoE routing of the candidate partitioning. The CV selection model is trained within the training process; the coefficients are fitted jointly, so they apply to the measured schedules and do not map to individual physical components.

The fixed platform was Nebula20 with a Threadripper PRO 9945WX, RTX PRO 6000 Blackwell Max-Q 96 GB, Kimi revision `e1df551a447157d4658b573f9a695d57658590e9`, BF16, batch 1, the reference short-convolution fallback, key tile 4096 and TF32 disabled. The main team used physical cores 0–3 and the worker team cores 6–9: 4 threads per team, 8 cores total. OpenMP used PASSIVE waiting and inter-op parallelism was 1. The predictor rejects mismatches in hardware, driver, numerical source, Torch/CUDA or thread context.

The scope is fixed global partitioning within 4K–128K, full/fine10, current serial and layer-level concurrent paths. GPU0 is a comparison of GPU partitions using the same split algorithm; these results do not automatically represent the performance of the default absorbed/selected backend or after switching kernels. No extrapolation to long-term generation beyond 1M, exceeding verified steps, other hardware/precision, batching, cross-layer prefetching, layer-by-layer dynamic strategy or rare tail latency. The performance simulator does not predict answer quality and EOS.

SHA-256 checks passed for 761 remote files, and semantic hashes matched for the tensors in six captured prefixes. Checks passed for 142 serial/concurrent logit pairs, 1,524 repeat comparisons, 142 diagnostic query/block-selection/output/routing comparisons and 88 cross-process diagnostic matches. Across 20 traces, 70 concurrent MLA intervals overlapped and 70 serial intervals showed zero overlap. The main evaluation used 9,600 clean training timings and 13,824 independent timings. Profiler-affected timings and controls were archived separately.

After removing the candidate timing records, the 72 predictions and four sets of joint recommendations generated by `baseline-only.jsonl` are completely consistent with the full log. All 18 component/state tests before the final hardware run passed, and the frozen fitting source code and five computational kernel hashes were verified to be consistent. All six GPU tasks were COMPLETE, with no active experimental processes; keeper has verified the identity and released it. The original file is about 5.36 GB (decimal), a locally hashed duplicate reused before repeated training prefixes. The list `evidence.sha256` covers both local analysis and the final report; `remote-evidence.sha256` retains the remote original list.

Input: [simulator-inputs.json](../../../results/kimi-concurrent-20261104/simulator-inputs.json) , [audit.json](../../../results/kimi-concurrent-20261104/audit.json) , [validation-table.csv](../../../results/kimi-concurrent-20261104/validation-table.csv) , [decision-table.csv](../../../results/kimi-concurrent-20261104/decision-table.csv). The default backend has not been changed, and the 1M experiment has not been restarted.

## Validation and reproduction

Run freeze acceptance in the project root directory and in a Python environment with NumPy. Output files are created exclusively to avoid overwriting historical results:

```bash
python analysis/kimi_concurrent_simulator.py evaluate \
  --input results/kimi-concurrent-20261104/validation-r1/validate.jsonl \
  --predictor results/kimi-concurrent-20261104/predictor-v3.json \
  --output /tmp/kimi-concurrent-validation-recheck.json
```

After completing independent acceptance and complete evidence audit, the output `simulator-inputs.json` provides the input contract; `validation-table.csv` and `decision-table.csv` retain each path and each decision set, and cannot only check the overall average. Simulate commands using inputs that only retain the GPU baseline selection block records:

```bash
python analysis/kimi_concurrent_simulator.py simulate \
  --input results/kimi-concurrent-20261104/validation-r1/baseline-only.jsonl \
  --predictor results/kimi-concurrent-20261104/predictor-v3.json \
  --validation results/kimi-concurrent-20261104/validation-v3.json \
  --shares 0 .125 .25 .375 .5 .625 .75 .875 1 \
  --output /tmp/kimi-concurrent-predictions.json
```

Input must include the frozen kernel source code and hardware records from the same run for verification. New inputs require the actual selection block trajectory on the GPU baseline; context length or text alone is insufficient input. When a matching predictor record is not provided through acceptance testing, the code only outputs a performance estimate and does not enable automatic task allocation suggestions.
