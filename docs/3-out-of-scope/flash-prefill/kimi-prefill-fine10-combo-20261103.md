# Combined 128K Flash prefill and fine10 decode (2026-11-03)

> **Label: OUT OF SCOPE, do not put in the report.** Flash prefill side track (phase 7). The report covers decode only, so prefill is excluded. Kept for history. See the [documentation map](../../README.md) for labels.

Both configurations passed on the 128K synthetic set. Reference prefill with full decode and Flash prefill with fine10 decode each scored 12/12 correct answers, reached EOS normally on 12/12 and avoided the 512-token limit. Across the 12 pairs, the median total-time speedup was 2.260× (range 2.139–2.371×). No 1M run was restarted and the production default stayed unchanged.

## Paired protocol

Following the previous 6 needle and 6 two_hop, seed respectively 12000–12005, 13000–13005, all prompt hashes are consistent. Each backend is independently and completely prefilled, alternating in order according to the seed; the output limit is unified at 512. Real Kimi Linear 48B-A3B original revision, single RTX PRO 6000 Blackwell 96GB, BF16, query tile 512/KV tile 4096, fine10 using the original fine16 ranking and 10% budget. Both groups retain the same scale index; it is a full baseline that matches the index matching cost, not the simplest full implementation that saves index cost.

Timing starts from the first prefill and ends when greedy generation is finished, CUDA sync wall clock, including CPU index build, GPU index upload, selection/transfer/update, model forward and argmax, and a small amount of RAM/finite diagnosis overhead. Not including model loading, tokenization, adapter allocation and answer string decoding; there is no teacher forcing or cache reset in the middle. The peak is reset only once before each prefill, so the peak field of decode_memory at the end covers the entire measurement process.

## Results

|Indicators|reference/full|Flash/fine10|
|---|---:|---:|
|The answer is correct|12/12|12/12|
|Normal stop|12/12|12/12|
|mid-point seconds in prefill|126.350|53.388|
|Index upload/switching to middle seconds|0.01036|0.01054|
|Median seconds in the generation phase|5.208|4.278|
|Average seconds of total time consumption|131.622|57.736|
|Total time range in seconds|123.976–147.065|53.347–66.303|
|Generate the median (range) of the token|93 (3–367)|97 (3–287)|
|Peak allocated GiB throughout the process (maximum 12 times)|92.502|92.490|
|Peak reserved GiB throughout the journey (maximum 12 times)|94.006|94.111|

The median of the total time ratio for matching is 2.260×; it is not the median ratio of the total time of two columns. The 6/12 pair generates tokens completely consistent, while the rest of the phrases/lengths are different but the scores are correct. The scoring allows for interpretation, requiring only the appearance of a unique correct seven-digit access code; it is not equivalent to strictly outputting only the answer. Output lengths differ, so the generation-stage time ratio mixes speed and length.

Each decode of the combined path actually enters selected/fine10, and the layer decode number is equal to 7× the number of generated tokens. The application layer KV H2D payload is estimated to be 10.0008% of the actual total access history, which means about a 90% reduction; PCIe hardware bandwidth was not measured. The selector traffic field of reference is zero because the full path does not use this counter, so it cannot be claimed that reference has no KV transfer.

OOM that did not terminate execution completed all 24 times; reserved memory is still close to the card capacity, and the allocated difference of about 0.012GiB is negligible.

## Evidence and limitations

Task `e7653650-786e-4103-a02d-9e89800137a1`, final COMPLETE, 24 quality records, 12 pairing results, all gates passed. Frozen source code, protocol, input hashes, complete original answers, environment, and summary are in `results/kimi-prefill-fine10-combo-20261103/`. 11 related CPU tests passed; after the hardware is completed, re‑verify source code/protocol, all answer scores, pairing count, selected actual count and timing fields. Environment matches the previous multiple‑choice questions.

This is a comparison of two complete configurations on the same round, not a four-factor ablation, and cannot precisely separate the contributions of Flash and fine10 to the total reward or changes in phrasing. Each question and each configuration is run only once; the 12 seeds still share the corpus, so we cannot extrapolate to official benchmarks, arbitrary natural tasks, or 1M quality. The attribution of extraction/combination for the original 1M failed questions remains unresolved. This result provides 128K evidence of the feasibility of combinations and the quality of this batch of answers, without changing the default reference and without automatically adding experiments.

Summary of the recalculation including time/RAM/traffic audit:

```bash
python3 analysis/summarize_kimi_prefill_fine10_combo.py --run results/kimi-prefill-fine10-combo-20261103 --output /tmp/combo-summary.json
```
