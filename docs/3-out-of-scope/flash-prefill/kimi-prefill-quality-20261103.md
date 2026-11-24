# Answer quality across Flash prefill workloads (2026-11-03)

> **Label: OUT OF SCOPE, do not put in the report.** Flash prefill side track (phase 7). The report covers decode only, so prefill is excluded. Kept for history. See the [documentation map](../../README.md) for labels.

The 32K stage passed. All 128K questions ran, but one reference answer hit the 256-token limit, producing STOPPED_GATE. Both backends scored 12/12 answers correct at each length. The sample showed no Flash answer-score regression. It is too small to establish general quality equivalence. The reference remained the default and the 1M job stayed stopped.

Each length used six needle questions and six two_hop questions from the same War and Peace corpus, reusing 12 seeds across lengths. The 24 cases therefore share inputs. Each question received an independent full prefill, alternating backend order, followed by the same full-history absorbed decode. Scoring allowed explanations and required a unique correct 7-digit code. Correctness, normal termination and finite values were separate criteria for both backends. The earlier failure against the 5% numerical threshold remains in the record.

| Token budget | Reference correct / normal stops | Flash correct / normal stops | Identical token sequences | Median paired prefill speedup | Median prefill seconds, reference → Flash |
|---|---|---|---|---|---|
|32768|12/12; 12/12|12/12; 12/12|9/12|1.415×|12.622→8.859|
|131072|12/12; 11/12|12/12; 12/12|8/12|2.366×|126.004→53.289|

The 32768-token budget yielded inputs of 31393–31553 tokens. Maximum per-position relative L2 logit error was 9.263%.

The 131072-token budget yielded inputs of 129697–129863 tokens. Maximum per-position relative L2 logit error was 11.129%.

## The one failed criterion

`131072-two_hop-13005`: Correct answer 7909985. The correct access code has already appeared in the reference explanation, but after generating 256 tokens, EOS still does not appear; Flash generated 245 tokens and correctly produced EOS 163586. Therefore, it is a failure of the baseline stop condition, not a Flash missing the answer. There is no need to extend the upper limit or delete this question afterward. This difference also indicates that the change in prefill values may indeed alter the response wording and length.

## Evidence and scope

Task fecd5969-54bf-471c-abfd-ae88bbc3b8f1, all 48 lines and 24 pairs have been verified; the frozen source code hash, protocol hash, step‑by‑step input hash and all answer scores have been re‑verified, and the summary has been independently recalculated and consistent. The result is in `results/kimi-prefill-quality-20261103/`, and all original answers and failure records are retained.

The timing is synchronized with the full model prefill, including CPU index construction, and does not include loading, index upload, teacher forcing, or generation; each question is processed once per backend, so the median across questions is a single-pass estimate. It cannot be extrapolated to 1M or end‑to‑end acceleration. 128K did not pass the full preset threshold, so the next step should first independently re‑examine the baseline cutoff case; this experiment is not automatically added this time.
