# Numerical drift in Flash prefill (2026-11-03)

> **Label: OUT OF SCOPE, do not put in the report.** Flash prefill side track (phase 7). The report covers decode only, so prefill is excluded. Kept for history. See the [documentation map](../../README.md) for labels.

Numerical drift reproduced on identical input. The candidate's FP32 tiled softmax and merge path exceeded the original 5% logits threshold even with Flash disabled, so the observation cannot isolate the Flash kernel or establish loss of model capability. Repeats of the original implementation matched exactly. All six variants returned the same answer. The original STOPPED_GATE record and reference default remain in place. This diagnostic did not run 32K, 128K or restart 1M.

## Controls and evidence

- RTX PRO 6000 Blackwell 96GB; complete Kimi Linear 48B-A3B checkpoint, revision `e1df551a447157d4658b573f9a695d57658590e9`.
- Initial threshold input `16384-needle-9101`, actual 15011 tokens, SHA256 `b6a2c2505faa1842c545c6a93453e63b55ef79a08e89ebd9abc432745cfb30b3`.
- Each group has independent and complete prefill; the same 512 query chunk, 4096 KV tile, and absorbed full-history decode. Compared to the final position of the prompt and the full vocabulary logits after fixed 8 token teacher forcing, there are a total of 9 positions.
- The original event, frozen protocol/source code, environment, results, and hashes are located at `results/kimi-prefill-drift-20261103/`. The complete sampling logits tensor has been downloaded locally, and `*.pt` is ignored in accordance with the repository strategy; structured statistics are retained.
- The original and real Flash logits SHA256 are consistent byte-by-byte with the previous round; the original is also consistent byte-by-byte the second time. Therefore, it is not random fluctuation from this repeated run, nor is it a change in input.

## Six hardware comparisons

The following percentages are the largest original logits relative to L2 among nine positions, not a decrease in accuracy.

| Path | Relative reference maximum L2 | Maximum total variation distance (TV) | 9 positions are the same as top-1 | Final answer |
|---|---:|---:|---|---|
| reference | — | — | — | 3526062, correct |
| reference repeat | 0% | 0 | Yes | Same |
| dense: candidate chunk/merge, past chunks are computed with FP32, no Flash | 5.4553% | 0.03094 | Yes | Same |
| dense_keep_short: As above, the first 4096 tokens will retain their original SDPA. | 5.1289% | 0.03526 | Yes | Same |
| rounded: the dense past block output is rounded to BF16 first, then merged | 5.1367% | 0.02745 | Yes | Same |
| flash_tiled: Original Flash candidate | 5.6122% | 0.03743 | Yes | Same |

All six groups output `[33867, 37771, 17]`, stopping normally at EOS 163586, with no generation length truncation. They are the implementation control for the same problem, not six independent quality samples.

## Interpretation of the drift

1. **Repeated run noise: This sample is excluded.** reference Two sampling logits are completely identical and hash the same as the previous round.
2. **Not just public offset.** Flash's error energy at each position of the reference is only about 0.27%–22.02% from common offset; the worst original L2 position is about 15.56%. The difference after normalization still exists. The denominator of the centralized L2 also changes, so it cannot be directly compared with the original L2 percentage.
3. **Flash is not a necessary condition for triggering the threshold.** FP32 dense also reaches 5.4553%; after retaining the short prefix original path, there is still 5.1289%. The boundary calculation/normalization/merge order of the candidate long history itself is sufficient to introduce a whole model difference exceeding the threshold, and cannot be eliminated solely by disabling Flash.
4. **BF16 rounding and Flash operations also have additional effects.** The maximum relative L2 for dense→rounded is 4.9305%; for rounded→Flash is 4.5610%. These are nonlinear propagation results from different paired benchmarks and cannot be added together or decomposed into total error based on proportion.
5. **Answers stayed the same while the probabilities shifted slightly.** All 9 sampling positions have the same top-1; the maximum TV for Flash is 0.03743, and the maximum KL(reference‖Flash) is 0.00619. The worst original L2 position is 3, with a TV of only about 0.00200; the position with the greatest probability change is instead 2. Therefore, a single raw-logit L2 cannot directly measure answer risk. There is no universal safety threshold derived from these numerical values.

The existing comparison narrows the problem to the numerical calculation path of the candidates, but it has not yet completely disentangled the long-history boundary blocks from the influence of merged operations, so harmlessness and implementation correctness remain open. If further optimization is continued in the next step, the boundary/merge errors should be further disentangled on the fixed same Q/K/V layer, and a quality verification protocol with multiple questions should be established separately; it cannot cover the original 5% threshold or treat this single question as a broad quality acceptance.

## Execution and verification

- Successful tasks `10b5312f-6acd-4cc7-8c83-bd1abbc7b286`, started at 17:08:03Z, all six groups completed; status COMPLETE. The first launcher `cbeb46b0-483e-49c6-af23-72cd1d5923e7` failed before experiment startup: the submission directory was in a quota-limited home, and logs could not be written. It was completed after submitting to an isolated RAM directory, without deleting user files.
- The original two prefill times were 5.117/4.454 seconds, and Flash was 3.993 seconds. This run had no repeated timing design and the allocator hit recoverable OOM retries, so these times are descriptive. All runs completed without unrecoverable OOM exceptions, but the remaining memory still remained very small.
- 15 related CPU tests passed, covering the overall invariance of the prefill test, the original threshold logic and the new probability measurements, changes in ordering and equality of duplicates; GPU results come separately from this hardware.
- Six downloaded tensors have been SHA256 verified against the server checksum; the frozen source code list has been verified. The environment is consistent with the previous round.

The base summary for the replay calculation does not require torch:

```bash
python3 analysis/summarize_kimi_prefill_drift.py \
  --run results/kimi-prefill-drift-20261103 --output /tmp/drift-summary.json
```

Add `--with-tensors` to enable additional paired comparisons in the reconstruction environment that supports torch and local tensor-ignoring environments. The original runner's equal vector offset_error_fraction is set to 1 due to zero-error protection; this position can be attributed to no error, and it should be interpreted as inapplicable. It cannot be said that the public offset explains the difference.
