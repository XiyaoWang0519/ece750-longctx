# Offline audit of the failed 1M two-hop question

> **Label: IN REPORT (limitations).** Diagnosis of the failed 1M two-hop question (phase 6). Use it in the answer-quality limits, not as a speed result. Quote only the numbers in the [evidence map](../evidence-map.md#1m-two-hop-diagnosis). See the [documentation map](../../README.md) for labels.

The 2026-11-02 audit examined `two_hop/sample=1` from the frozen 2026-10-23 experiment.

Update, 2026-11-03. The original input has since been reconstructed exactly and tested in a short-input hardware control. This report preserves the evidence available on November 2. The original 1M failure stands. [Follow-up diagnostic](kimi-twohop-diagnostic-20261103.md)

## Findings

Both full and fine10 produced the correct person's name on the first hop, then emitted EOS before returning the access code. The output ended naturally before the length limit and contained no seven-digit answer for the scorer to reject. The question, facts and answer reconstructed from the generator agree with the event log. The audit found no conflicting synthetic facts.

The current model and inference path failed the task on this sample. General two-hop capability remains untested. Long-context retrieval, instruction adherence, BF16 absorbed operations, and common prefill/KDA state paths have not yet been separated by intervention experiments. The original 1M quality threshold has not yet been passed.

## Original question and outputs

Freeze generator requirements:

> Find the person assigned to KEY_FDLAURA, then their access code. Output only its seven digits.

Answer chain:

| Fact | token range (left closed right open) | Occupying the common passage position |
|---|---|---|
| The person assigned to KEY_FDLAURA is PERSON_SBASFXY. | 830711–830728 | Approximately 79.3% |
| The access code assigned to PERSON_SBASFXY is 9203083. | 109305–109322 | About 10.4% |

The standard answer is `9203083`. The actual outputs for full and fine10 are both:

> The person assigned to KEY_FDLAURA is PERSON_SBASFXY.

Both 16 generated tokens are completely identical, and then the generation stops at ID `163586`. This ID simultaneously belongs to the stop set recorded at runtime `[163585, 163586]` and equals the configuration of the archived model `eos_token_id`. The runner exits when a token belongs to the stop set, without any logic based on line endings, names, or line breaks.

## Four possible explanations

| Candidate reasons | Verification results | Evidence boundaries |
|---|---|---|
| The topic or tag is incorrect | Frozen generator reconstruction: 24 synthetic facts; 16 KEYs, 8 person names, and 16 codes are all unique. The two-step relationship matches the record, the answer is correct, and both spans are within the common prefix. | This machine does not have the original tokenizer or the complete corpus; it has not reconstructed the actual million-token input, recalculated the prompt hash, or scanned the entire background corpus. The generator verification cannot be considered a complete input reconstruction. |
| Score error | Call freeze `score_code` to recalculate all 8 records, all consistent. Scoring allows explanations, but only requires the unique seven‑digit candidate to equal the answer; if it fails, the output will completely lack seven digits. | `strict_answer_only` is an additional field and does not determine `correct`; the two-hop/sample=0 answer is also explained and scored normally. |
| Stop configuration or length truncation | 16/256 token; `hit_output_limit=false`; prompt 1048091, adding 256 still less than 1048576. The model's actual selection configuration is EOS. | "The model prematurely selects EOS" is an observed phenomenon; the rule's correctness is a separate question. Extending max tokens will not exceed EOS; ignoring EOS constitutes a new diagnostic protocol and cannot replace the original score. |
| Model/inference path failed | Both full and fine10 returned the correct first-hop answer and omitted the second-hop answer. | No step-by-step logits, EOS margin, independent new prefill, or other backend pairing data, cannot be uniquely attributed to model capability or exclude common implementation issues. |

Failed questions require first locating the back-end name mapping, then checking the front-end access code. The two facts start at a distance of 721406 tokens. The successful two-hop/sample=0 case is when the name mapping appears first, followed by the access code, with starting points 180959 and 447400. Direction, position, distance, entities, and answers all change simultaneously; with one sample, the reverse order remains one candidate cause.

## Retrieval coverage and state restoration

On the failed question, fine10 fully covered the first-hop target blocks on 112/112 layer calls and the second-hop targets on 77/112 (68.75%). Coverage aggregates 16 forward passes across 7 layers. How much attention the model assigned to a fact, and which omission affected the answer, remain open. Full history also failed. Fine10 matched full history on this item.

The `branch` freeze of the runner will reset the common prefix length, restore the common KDA cache, and reprocess the problematic suffix; `restore` will restore the cache after the issue, the effective length and index of KV. CPU KV reads based on the effective length, and subsequent branch additions will cover the old suffix. Code review did not find a clear leak at the end of the previous branch; the archived CPU preflight also reported cache branch integration passed. The 1M state isolation verification run this time is a separate check.

The first token logits shared by both strategies for the complete question after prefill are part of the experimental design; consistency of the first token is an additional observation, while consistency of subsequent outputs and EOS is not. The full coverage 0/0 means the retrieval coverage callback never fired, so it carries no information about whether full saw the target block.

## Verification performed

Run from the warehouse `python3 analysis/audit_kimi_1m_two_hop.py`, only relying on the Python standard library:

- Recalculate all 8 quality records using the freeze rating function, and both full/fine10 remain at 3/4.
- Before the first call of the frozen generator to the tokenizer, the generated synthetic facts are intercepted, and the uniqueness, target chain and answer are verified; no simulation of the tokenizer is performed.
- Verify that the two strategies output token, prompt hash fields, target span and stop ID are the same, and verify the context budget and output budget.

The original events, snapshots, ratings and summaries have not been modified. No GPU experiments were started this time.

## Proposed diagnostic matrix

1. **Rebuild the input first.** Use a fixed revision tokenizer and the original server corpus to verify common/prompt hashes, actual suffixes, special tokens, and the global occurrence of target entities, thereby completing the full input audit.
2. **Short context fact comparison.** The original entity, original question form, and original termination rules remain unchanged, only providing two facts; separately testing the original “code is before/link is after” and swapping order. Use native and absorbed path pairing. If only absorbed fails, prioritize checking implementation; if both pass, it indicates that at least the short context can complete the question.
3. **Original 1M three-question comparison.** Preserve the original two-hop question anchor, and additionally ask the code for `PERSON_SBASFXY` (bypass the first hop), as well as the person who only asked KEY. Each question should be recovered from the same clean, common prefix, and the actual complete prompt and hash should be preserved. If the code question fails directly, the investigation of remote fact extraction should be prioritized; if both single jumps succeed but the combination fails, it supports difficulty in combination/instruction execution, but it is still not an independent causal proof.
4. **Only add location data when necessary.** The original question should be re-run independently using prefill to check branch status; record the logit/ranking of the first EOS and the diagnostic branch that continues to be generated. Mandatory continuation, change of question method, or swapping factual positions should be recorded separately in the protocol and results, without modifying the failure determination of the original question. Position experiments should have multiple paired samples to avoid misinterpreting entity differences as order effects.

First complete input reconstruction and low-cost short-context comparison, then schedule 1M; the latter's original common prefill takes about 110 minutes. The above matrix is a diagnostic recommendation, not new quality evidence that has already been obtained.

## Evidence

- Original quality record: `results/kimi-microbound-1m-20261023/evidence/20261023T075803Z-108173/events.jsonl`  Rows 235–238 (two-hop full/fine10 for two lanes).
- Runtime model and stopping set: Lines 1 and 3 of the same file.
- Frozen question: `results/kimi-microbound-1m-20261023/snapshot/bench/kimi_1m_suite.py`.
- Frozen branch, generation and exit logic: same snapshot `bench/kimi_microbound_1m.py`.
- Frozen scores and stop collection: same snapshot `accuracy/kimi_protocol.py`.
- Original preflight: `results/kimi-microbound-1m-20261023/evidence/cpu-preflight.json`.
- Archived model EOS configuration: `results/deltanet-model-screen-20261019/kimi-config.json`.
