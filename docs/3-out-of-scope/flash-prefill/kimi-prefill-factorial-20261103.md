# Numerical effects of boundary normalization and merging (2026-11-03)

> **Label: OUT OF SCOPE, do not put in the report.** Flash prefill side track (phase 7). The report covers decode only, so prefill is excluded. Kept for history. See the [documentation map](../../README.md) for labels.

Fixed layer inputs and whole-model interventions separated two effects. Changing either boundary-block normalization order or cross-block merge order produced small FP32 differences. Some values then rounded differently in BF16. Running each variant through the full model produced percent-level differences in the final logits. Replacing SDPA on the short prefix with the candidate's explicit computation also contributed independently. These results support propagation of floating-point order effects through BF16 and later layers. They do not uniquely attribute the original 5.61% deviation to Flash.

This control used no Flash, introduced no new production default and did not restart 1M. The original STOPPED_GATE record and 5% threshold remain in force. All six variants answered the same question correctly and generated the same tokens. Top-1 predictions matched at all 9 sampled positions. General answer quality requires broader testing.

## Factorial design

Fixed checkpoint, input, 512-token prefill chunk, 4096-token KV tile, absorbed full-history decode. Input remains 15011 tokens, SHA256 `b6a2c2505faa1842c545c6a93453e63b55ef79a08e89ebd9abc432745cfb30b3`.

All four factorial units retain the original 4096 token path before the original version; all previous blocks use the same FP32 output and LSE, only changing:

- **Boundary LSE path**: `exp(scores - logsumexp(scores)) @ V`.
- **Boundary max path**: First rule `p = exp(scores - max(scores))`, then calculate `(p @ V) / sum(p)`; still returns the natural logarithm LSE.
- **Merge LSE path**: The original candidate `logaddexp` updates the normalization constant and re-weights the normalized output at each step.
- **Merge max path**: Outputs LSE for the same set of blocks, scaled by the maximum LSE to accumulate unnormalized molecules and denominators, then divided. It still uses normalized block outputs, which is not equivalent to the implementation of the old reference directly accumulating original scores.

There are also two groups: reference and short_only. short_only only uses the candidate calculation in the first 4096 tokens, and then completely returns to the original path.

During the reference run, 35 fixed input probes were used for 7 MLA layers, with query_start set to 0/3584/4096/8192/14848. Each time, the original output was obtained first, and then two boundary block results were generated from the same Q/K/V once; each merging method received the same block output and LSE, thereby eliminating upstream layer differences from being mixed into local comparisons. Probe outputs are not used in the model's subsequent calculations.

## Component-level attribution

Among the 35 probes, the LSE obtained from the two boundary formulas is **identical at every point**, but the outputs differ: the difference arises from the order of execution of `exp`, division and matrix multiplication, rather than natural logarithm/base or LSE layout errors.

Among all 35 positions, only the boundary normalization final FP32 attention output is relatively L2 maximum about 1.60e-6; only the merging is about 4.31e-7. The short prefix only contains one block and cannot represent cross-block merging. Consistent with the intervention of four whole models, looking at 21 long prefix probes, the results are:

| Local replacement of another factor | FP32 attention output maximum relative L2 | BF16 maximum relative L2 output | BF16 Maximum element ratio |
|---|---:|---:|---:|
| Boundary LSE→max, merge and keep LSE | 5.15e-7 | 6.37e-5 | 0.02396% |
| Combine LSE→max, keep the boundary LSE | 4.31e-7 | 6.69e-5 | 0.00868% |

These are the maximum values of each metric on different probes, and they do not necessarily come from the same location. Small FP32 differences do not always disappear after BF16 casting; indeed, a small number of elements are dropped into different values. The model's subsequent cumulative state, layer calculation, and final vocabulary projection will receive these different values. Here, there is no separate tracking of the amplification ratio of KDA state or MoE routing, and no module can be specified to take on all subsequent propagation.

## Whole-model interventions

Errors below are relative to the original reference. The raw-logit metric is the largest relative L2 over nine sampled positions. TV is the total variation distance between output probability distributions. Neither metric measures answer accuracy.

| Path | Maximum raw-logit relative L2 | Maximum probability TV |
|---|---:|---:|
| Only change the short prefix short_only | 2.8527% | 0.02646 |
| Boundary LSE + Merge LSE | 5.1289% | 0.03526 |
| Border max + Merge LSE | 4.3665% | 0.02748 |
| Boundary LSE + Merge max | 5.1209% | 0.02496 |
| Boundary max + Merge max | 3.9223% | 0.05961 |

More direct single-factor paired comparison:

- Based on "LSE/LSE", only the boundary was changed, and the maximum relative difference of logits was **3.2938%**.
- With the same baseline, only the merging changes, and the final maximum relative difference of logits is **4.2502%**.
- The effects of the two interventions are also different with respect to other units: the change of the boundary under the max boundary is 4.5217%; the change of the boundary under the max merge is 5.0319%. These differences are not additive, so they give no per-step share of the total error.

The complete sampling logits hash of the original version remains `90ca8797bb80668ac2c39f5aa9fdc59305f3187644f0ebad6bf8c0b3850bf6ef`, which is completely consistent with the previous two rounds, proving that the probe did not alter the baseline results. The hash of LSE/LSE is identical to the dense_keep_short from the previous round, confirming that the factorial connection in this round is along the same path, rather than an additional unexpected difference.

All six groups output `3526062`, generate IDs `[33867,37771,17]`, and stop normally at 163586. No truncation occurred. The top-1 values for nine positions in the original sample are consistent.

## Interpretation against the acceptance thresholds

The drift of this sample has an independent and reproducible source: changes in the short prefix path, the order of operations for boundary block normalization, and the merging order for repeated normalization across blocks. The fixed input local error is small, the BF16 rounding results are different, and the single-factor intervention in the full model also produces final differences, forming a specific evidence chain. It is not simply due to random operation, and it does not require Flash to participate in order to occur.

It cannot be called the sole "primary cause" of one of them, nor can it be excluded all implementation errors that do not cover the inputs. 35 probes and one complete model input do not constitute a proof for any given context.

In particular, switching to the default implementation should not be made simply because the max/max raw L2 drops to 3.92%: Although it is below the original 5% threshold, the maximum TV has increased from 0.03526 to 0.05961. Lowering this single metric does not equate to a more close-to-original model's answer behavior. Current remediation should not rely on these diagnostic replacements; future engineering acceptance testing should involve additional, multiple-location probability/answer comparison, and the original threshold failure records should be retained.

## Execution, tests and reproduction

- Queue task `0654e1a4-0153-4de5-a47b-8cb59370b6fd`, real RTX PRO 6000 Blackwell 96GB, original fixed model revision, status COMPLETE.
- 18 related CPU tests passed, with new items covering high-precision weighted merge oracle, full causal attention comparison of four units, and behavior of ignoring empty blocks. On-device results are independent of CPU tests.
- The allocator OOM allocation retry with recoverable errors is running, but all six groups are completed. reference includes probe overhead, and the other variants also calculate additional intermediate quantities for diagnosis; this time's time consumption is not used for performance conclusions.
- The original event, complete protocol, frozen source code, environment, structured summary, and checksum values are located at `results/kimi-prefill-factorial-20261103/`. Six complete sampling logits have been downloaded and verified, and they are retained locally in accordance with warehouse standards and ignored for submission.
- Experimental entry `bench/kimi_prefill_factorial_validation.py`; decomposition operator `bench/kimi_prefill_factorial.py`, both are diagnostic-specific, and the production default is still reference.

Not dependent on torch recalculation event summary:

```bash
python3 analysis/summarize_kimi_prefill_factorial.py \
  --run results/kimi-prefill-factorial-20261103 --output /tmp/factorial-summary.json
```

In the environment with torch and local tensor, adding `--with-tensors` can reverse-calculate the pairwise comparison of four groups of single-factor integral models.
