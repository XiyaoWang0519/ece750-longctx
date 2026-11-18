# CPU position costs near the Kimi decode context limit

The candidate predicts the cost of building and checking token positions at each of the final 32 context lengths. For the one-thread serial split configuration, its forecast rises from 1,767.9 ms at step 23 to 2,182.0 ms at step 30. The original v5 forecast changed by 0.014 ms between those steps.

| CPU threads | v5 step 23 / step 30 (ms) | Candidate step 23 / step 30 (ms) | Candidate increase (ms) |
|---|---:|---:|---:|
| 1 | 1,742.0 / 1,742.0 | 1,767.9 / 2,182.0 | 414.2 |
| 2 | 1,382.7 / 1,382.7 | 1,396.6 / 1,602.1 | 205.5 |

The historical one-thread measurements motivated this study. The original step medians differed by 810.4 ms and a later clean replay had a mean paired difference of 652.8 ms. The candidate recovers the direction and part of the magnitude. The fresh whole-model evaluation below tests this forecast on a different text. [Historical experiment](../../docs/kimi-simulator-experiment-20261117.md)

## How the prediction is calculated

The CPU-only training run measured each integer context length from 1,048,545 through 1,048,576 on the target Threadripper PRO 9945WX with the archived PyTorch and CPU kernel version. For each of one and two threads, the benchmark shuffled the 32 lengths separately in each of eight passes and discarded the first pass. It generated the full ordered block list, expanded it into positions and executed both partition checks through the original functions. One thread used core 10 and two threads used cores 10 and 11. Those cores differ from the main model benchmark's cores.

The estimator takes the median CPU time at each length and subtracts the median of the first 16 length medians. Those first 16 steps were present in v5 training. It multiplies the difference by the seven MLA layers and adds it to the whole-step forecast. Centering accounts for the CPU cost already present in v5. The same additive adjustment shifts the p95 annotation, whose calibration is tested separately. No scale factor was fitted to whole-model holdout or diagnostic measurements. [Training samples](calibration.json) · [CPU benchmark](../../bench/kimi_position_calibration.py)

The change applies to a 1,048,544-token prepared prefix with full-history selection, serial split execution, zero CPU attention share, prefetch disabled, tile size 4,096 and one or two threads. Full selection gives exact block geometry for later steps even though the training trajectories stopped at step 16. For those first 16 steps the analytical geometry reproduced the training-trace prediction at every step for both configurations. All 16 step medians per configuration fell within the original 15% tolerance on training data. Median absolute step errors were 0.55% and 7.48% for one and two threads, respectively.

## Reproduce the forecast

From the repository root, run the following with a new output path.

```sh
python3 -m analysis.kimi_workload_simulator \
  --bundle results/kimi-position-correction-v1/models.json \
  --scenario results/kimi-position-correction-v1/scenario.json \
  --output /tmp/kimi-position-forecast.json
```

The original bundle continues to select frozen v5. The new bundle verifies the content hash, dataset label, kernel, CPU and PyTorch version of the calibration. [Frozen forecast for all 64 steps](predictions.json)

## Fresh evaluation

The forecast was sealed before job `2f57c09c-406b-4aac-b5a9-2b6282127f19` was submitted. The job completed successfully on November 18 at 02:45 Toronto time. It built a new prefix from a separate English text, using the Linux v6.8 memory-management overview repeated to fill the context. The tokenizer produced 2,218 tokens before repetition. The job used flash-tiled prefill to construct the state, followed by one warm-up and six clean whole-model repeats at each thread count. The benchmark verifies repeat logits and full-history baseline equivalence. A server-side collector retains the evidence after termination. The job timeout is 6,890 seconds with five additional seconds for forced termination. [Corpus source](https://raw.githubusercontent.com/torvalds/linux/v6.8/Documentation/admin-guide/mm/concepts.rst) · [Source and input hashes](source.sha256) · [Job script](run.sh)

The original path criteria apply independently to each thread count. Median step latency and total decode time each allow 10% error, p95 allows 20%, and at least 29 of 32 step medians must fall within 15%. The diagnostic separately reports whether the predicted step-30 increase falls within 15% of the newly measured positive increase using six-repeat step medians. The same measurements also score v5. This targeted experiment covers two configurations on one new text. [Scoring implementation](score.py)

| Threads | Steps within 15%, v5 → candidate | Measured step-30 increase | Candidate increase | Error on increase | Original path gates |
|---|---:|---:|---:|---:|---|
| 1 | 26/32 → 32/32 | 509.1 ms | 414.2 ms | 18.6% low | Passed |
| 2 | 28/32 → 32/32 | 239.8 ms | 205.5 ms | 14.3% low | Passed |

The candidate passed the original median, p95, total and per-step criteria for both configurations. The separate 15% criterion on the difference between steps 30 and 23 passed for two threads and failed for one thread. Each configuration completed six formal repeats. The scorer reproduced the archived results from the raw timings, the forecast matched the pre-submission file byte for byte, and all 14 archive checksums matched. The next eight-configuration calibration uses separate training measurements. [Full scores](score.json) · [Scheduler record](scheduler.json)
