# Whole-model Flash prefill evaluation and the first numerical failure

> **Label: OUT OF SCOPE, do not put in the report.** Flash prefill side track (phase 7). The report covers decode only, so prefill is excluded. Kept for history. See the [documentation map](../../README.md) for labels.

On 2026-11-03, job `20e66cdc-fffa-4225-acc9-cd8e29001b79` ended with **STOPPED_GATE**. The full checkpoint fit on the original single GPU. On the first question both backends gave the same answer and stopped normally. Their numerical agreement missed the prespecified threshold, ending the sequence before the 32K and 128K stages. The cancelled 1M job was not resubmitted.

## Frozen design

We used Kimi Linear 48B-A3B at revision `e1df551a447157d4658b573f9a695d57658590e9` in BF16, with the decay/KDA state in FP32. The server used the same software dependencies as the original 1M experiment and an RTX PRO 6000 Blackwell GPU.

The plan is to divide into three stages: 16K, 32K, and 128K. For 16K, use needle/9101 with two_hop/9001; for 32K/128K, add two_hop/9002 to each, and repeat needle three times for alternating order pairing timing. Maximum 24 run records, 12 pairs, 8 context-cases, only three sets of reused seeds, not 24 independent questions, nor a new blind test set.

Each backend independently prefills from the empty cache. The same token is input, and 512-token chunks and 4096-token KV tiles are generated. The prefill includes the construction of index retrieval for all layers and the CPU. After completion, the index is uploaded and retained to check the actual resident pressure; subsequent operations use the complete absorbed decode, without mixing in the influence of fine10.

The numerical comparison includes the final position of the prefill question, as well as the same positions after the 8 teacher-forced token inputs, resulting in a total of 9 complete vocabulary logits vectors. Subsequently, the cache is restored after each respective question, and then greedy generation is performed independently, with a maximum of 256 tokens, maintaining the original EOS and seven-digit scoring.

Running threshold: Both the baseline and the candidate must answer correctly, with no output truncation, and the logits of each tested position must not exceed **5%** in L2 distance relative to each other. Here, 5% is a conservative acceptance threshold value, not a precision loss or error probability.

## Whole-model results

Execute only the first pair: needle/9101 with a 16K budget, actual prompt **15011 token**. Input hash is `b6a2c2505faa1842c545c6a93453e63b55ef79a08e89ebd9abc432745cfb30b3`.

| Project | reference | flash_tiled |
|---|---:|---:|
| Synchronize the model prefill time | 5.212 s | 3.877 s |
| prefill peak allocated | 92.502 GiB | 92.490 GiB |
| prefill peak reserved | 94.006 GiB | 94.111 GiB |
| Correct answer/actual output | 3526062 | 3526062 |
| Output token number | 3 | 3 |
| Stop token | 163586 | 163586 |
| Output truncation | No | No |

The candidate indeed invoked Flash: 294 Flash tiles, 210 explicit masked tiles, across 7 MLA layers and all prefill chunks. After upload, the GPU index is approximately 0.0308 GiB.

The prefill ratio for this time is **1.344×**. It is a measurement of the first-round threshold sample, not a stable speed conclusion from three repeated trials; it cannot be considered a 32K/128K or 1M acceleration ratio. timing includes CPU index construction, excluding model loading, index upload, teacher forcing, and generation. `allocated` shows a slight decrease while `reserved` shows an increase, so memory use shows no clear improvement.

## Why measurement stopped

- The logits at the final position of the prompt relative to L2: **2.008%**.
- Relative L2 of 9 positions combined: **3.386%**.
- Maximum position relative to L2: **5.612%**, occurring at zero-base position 3 (after common teacher-forced input), exceeding the preset 5%.
- Maximum absolute logit difference: 0.90625.
- All top-1 tokens in 9 positions are consistent; the maximum `KL(reference || candidate)` is approximately 0.00619 nats.
- The actual greedy output token is completely the same: `[33867, 37771, 17]`, both answered correctly and stopped normally.

**This time, we did not observe a decline in the answer rate, but triggered the consistency threshold for numerical values.** We cannot interpret 5.612% as a 5.612% decrease in accuracy; nor can we arbitrarily relax the threshold after this sample answered correctly and continue the experiment.

After the first pair, the runner writes `validation_stopped`, the wrapper exits normally and marks `STOPPED_GATE`. This is the default control flow, not a CUDA crash or OOM. The 16K two-hop, subsequent 32K/128K, and original 1M single jump regression did not yield new results due to this.

## Findings and next diagnostic

The candidate passed the real model loading, memory and task answer check for this input, but has not yet passed the full numerical/quality acceptance of the stages, **will not replace the default reference prefill** for now.

Next, the same 16K input positioning difference should be fixed: the contribution of repeated fluctuations in the reference path, boundary block implementation, Flash block output rounding, and cross-block merging. Centralized logits, probability distributions, and task outputs should be observed simultaneously to avoid interpreting model behavior using only a single relative L2 value; a new diagnostic protocol should be established, retaining the failure threshold for this run and not covering the results. These new positioning experiments were not executed.

After the prefill arithmetic change, even if future 1M answers improve, it cannot be directly considered as the root cause of the original failed question; the original single jump diagnosis still needs to retain the comparability of the input and preprocessing conditions.

## Evidence and verification

Table of contents: `results/kimi-prefill-model-20261103/`.

- `protocol.json`, `snapshot/`: Input generation, thresholds, sequences, and codes were frozen before execution; 36 checklist items have been locally verified.
- `events.jsonl`: 2 quality records, 1 complete pairing value record, prefill/cache entries, and threshold stop events.
- `summary.json`: Re-scoring, hashing input, pairing completeness, token termination, speed ratio, and termination reasons are all offline reviewed.
- `environment.txt`, `nvidia-smi.txt`, `state.json`: Environment, equipment, and final state.
- The original predictions, generated tokens, teacher-forced top-1 IDs and numerical indicators are preserved; the complete logits tensor is not archived, only its SHA256 is saved, and cannot be recalculated from the hash error.

12 CPU tests passed (original capacity/new prefill threshold test), with additional local summary tests successfully covering threshold stop and evidence of damage refusal. Python/shell syntax and diff checks passed. Real GPU execution completed within approximately two minutes from started to threshold stop; no additional model downloads, quantitative or other environment upgrades.

```bash
python3 analysis/summarize_kimi_prefill_model.py \
  --events results/kimi-prefill-model-20261103/events.jsonl \
  --protocol results/kimi-prefill-model-20261103/protocol.json \
  --output /tmp/kimi-prefill-model-summary.json
```
