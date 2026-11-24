# Reconstructing the two-hop input and testing a short hardware control

> **Label: IN REPORT (limitations).** Diagnosis of the failed 1M two-hop question (phase 6). Use it in the answer-quality limits, not as a speed result. Quote only the numbers in the [evidence map](../evidence-map.md#1m-two-hop-diagnosis). See the [documentation map](../../README.md) for labels.

Completed 2026-11-03, following the [offline 1M audit](kimi-1m-two-hop-audit-20261102.md). The original input was audited and the short-input control was run. The 1M inference run and original quality threshold were left unchanged.

## Findings

The original input can be reconstructed exactly. The model answered the previously failed question correctly with a short input. The remaining explanations involve long-context fact retrieval, two-hop composition or instruction following, and the shared inference path. The present controls leave all three open.

1. Using the original server corpus, a fixed revision tokenizer, and a frozen generator, the common prefix and four complete prompts were reconstructed. All token hashes are completely consistent with the original events; the decoded token output is also consistent with the original prediction.
2. In the complete passage, the failed question KEY appears once, PERSON appears twice, and the access code appears once; the original background text does not contain these strings. Two target facts match the span decoding. The question suffix is complete, the chat control characters are correct; the stop ID `163586` corresponds to `<|im_end|>`.
3. Real BF16 checkpoint, same 96 GB GPU, same software dependency list, native MLA and absorbed each completed four short prompts. All 4/4 correct and stopped normally.

## Frozen short-input matrix and results

Only retain the two target facts and the original question format, using two original two-hop questions and two different fact orderings; each backend prefills independently from a new cache. The prompt is 71 or 73 tokens. Maximum output 256, greedy, seed 17, original stop and relaxed seven-digit score remain unchanged.

| Original question | Fact order | native | absorbed | Number of generated tokens (native/absorbed) | Is the output token consistent? |
|---|---|---|---|---|---|
| Sample 0, 1M, previously answered correctly | code → link | Correct | Correct | 157 / 157 | Yes |
| Sample 0, 1M, previously answered correctly | link → code | Correct | Correct | 3 / 3 | Yes |
| sample 1, 1M failed before | code → link | Correct | Correct | 123 / 113 | No, all access codes are 9203083. |
| sample 1, 1M failed before | link → code | Correct | Correct | 68 / 68 | Yes |

`native` indicates native MLA attention; both backends use the same FLA KDA kernel installation path as the original experiment. It is not completely independent of the software stack used in the original implementation. The prefill for short prompts is all within a chunk and cannot cover chunk boundaries at one million tokens, long‑distance behavior, or state recovery.

Only 2/8 outputs are strictly seven digits, and the rest have explanations; all scores based on pre-frozen and allowed explanations are correct. The explanation format follows the actual instability, and the original failure stands because that output has no access code at all.

The first output difference between sample 1 / code → link is zero-based step 47: the native top-2 logits are 23.25/23.0, and absorbed is 23.0/22.875, with the order of the two candidates swapped. This indicates that the two backend outputs are not universally equivalent token by token; the answer in this case remains unchanged. The top-2 and EOS logits for each step have been saved, but they are not complete logits, and the margin of the original 1M EOS has not been recalculated.

## Explanations supported or excluded by the measurements

- Excluded original input/label reconstruction inconsistency, missing target facts or conflict of target entities in the background; original rating and output length truncation are also excluded.
- The short text results refute the statement that "the model will not do two-hop for these two entity relations at all", and also indicate that the reverse fact order itself does not necessarily lead to failure.
- This round did not observe any errors in the answers caused by absorbed in these four short prompts, but cannot be extrapolated to prove the correctness of the 1M backend.
- Long-text interference, fact distance/position, two-jump combinations and response termination, prefill/KDA state and BF16 numerical path fragmentation remain unresolved. Both original strategies failed together and do not constitute unique fine10 error evidence.
- There are still only the original shared 1M passage and four questions; the original full/fine10 is both 3/4, and the original quality threshold has not been passed. The 8 questions in this round are backend matching of four short prompts, and cannot be mixed into the denominator of 1M accuracy.

## Proposed 1M control

Preserve the original passage and the original two-hop failed questions as replication anchors, adding two single-jump questions: “Which PERSON corresponds to KEY” and “Which code corresponds to PERSON”. Independently restore the clean prefix, record the complete input hash, generate tokens, and compute EOS logits; first observe the complete baseline, then compare with fine10.

- Code single jump also fails: prioritize investigating the long-distance extraction of the front-part access code or common inference path before investigation.
- Both single jumps were successful, the original combination problem failed: it supports combination/instruction execution problems under longer context.
- The original question cannot be stably reproduced: prioritize checking the numerical values and state recovery, and avoid treating a single result as a conclusion of model capability.

These are diagnostic directions, not observed results. This round of 1M has not yet been initiated; a time budget of about 110 minutes for joint prefill is required.

## Reproduction and evidence

Result directory: `results/kimi-twohop-diagnostic-20261103/`.

- `input-audit.json`: Original prefix/prompt hash, suffix text, entity count, corpus hash.
- `short-protocol.json`: Four complete prompts with fixed parameters before execution, including token IDs, order, answer, and scoring budget.
- `events.jsonl`: 8 real quality records and step-by-step top-2/EOS logits, including start and completion events.
- `summary.json`: A pairing summary after completeness and scoring verification.
- `snapshot/`: The three scripts and protocols frozen in this round; the model implementation relies on the original 1M frozen snapshot. For details, see the path in `state.json`.
- `environment.txt`: Completely identical to the original 1M pip freeze; `nvidia-smi.txt` saves device information.
- `state.json`: Task ID, running status, environmental issues, and processing records.

Execution entry: `analysis/reconstruct_kimi_1m_input.py`, `bench/kimi_twohop_short_diagnostic.py`, `scripts/kimi_twohop_short_job.sh`. Hardware diagnosis is executed in the `gpu-submit` queue after the course, with a 20-minute processing timeout, and the actual time from started to complete is approximately 106 seconds.

Offline recalculation (the output path must not exist):

```bash
python3 analysis/summarize_kimi_twohop_short.py \
  --events results/kimi-twohop-diagnostic-20261103/events.jsonl \
  --protocol results/kimi-twohop-diagnostic-20261103/short-protocol.json \
  --output /tmp/kimi-twohop-summary.json
python3 -m unittest discover -s tests -p 'test_kimi_twohop_summary.py'
```

Summary test covers normal pairing, as well as rejection of incomplete, duplicate/missing backends, incorrect scoring, incorrect token trajectories, prompt hashes and stop IDs. Python compilation, shell syntax and diff whitespace checks pass.

The disk soft quota limit for server group1 has expired. This round, a separate RAM temporary directory was used to store small diagnostic and compilation caches, which were subsequently copied back to the local system; no historical models or experimental assets were deleted or modified. The complete token array for the temporary reconstruction has not been stored in the database, but can be reconstructed using the original assets and hashes. The queue tool does not support `--help`; erroneous help requests have been withdrawn; a failure in the input script's tokenizer compatibility returning the format is logged in the status record, while successful reconstruction and GPU execution logs are stored locally.
