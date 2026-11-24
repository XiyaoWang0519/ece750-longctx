# Answer quality of exact and fine10 split decode

Written November 23, 2026, **before this run has started**.

The speed runs show that fine10 moves logits two to four times as far from GPU-only as the exact split does. They do not show whether that changes answers. This run measures answers directly.

## Design

- **Questions.** 24 synthetic questions at a 128K context budget: 12 needle and 12 two-hop. Seeds 12000 to 12005 and 13000 to 13005 are the published questions from the [November 3 evaluation](../kimi-prefill-fine10-combo-20261103/protocol.json), and the run fails if their prompt hashes differ. Seeds 12006 to 12011 and 13006 to 13011 are new.
- **Shared prefill.** Each question is prefilled once with the reference path. Every decode path restores that state, so only the decode path differs.
- **Generation.** Free-running greedy decode, up to 512 tokens, stopping at EOS. A wrong token can change later inputs, unlike the teacher-forced speed runs.
- **Scoring.** The existing rule: the output must contain exactly one distinct seven-digit code, and it must be the right one.

| Path | History | Attention |
|---|---|---|
| `full-gpu` | full | GPU, the reference |
| `full-split` | full | two-ended CPU/GPU split |
| `fine10-gpu` | fine10 | GPU |
| `fine10-split` | fine10 | two-ended CPU/GPU split |

The order of the four paths is randomized for each question.

## Reading

1. Report correct answers out of 24 for each path, overall and by task.
2. Report how many questions generated exactly the same tokens as `full-gpu`.
3. List every question on which the paths disagree.

**What this can show.** A loss on these questions is direct evidence of a quality cost. A tie is weak evidence, because 24 synthetic questions at 128K cannot rule out a small loss, and it does not establish quality at 512K or 1M.

## Result

Course-queue task `3f0ee291-162f-44b8-a1a0-232224ad818f` exited 0. All 24 questions completed on all four paths, and the 55 fetched files passed their checksums. The figures below were recomputed from the raw `result/quality.jsonl` and match `result/summary.json`.

| Path | Correct | Needle | Two-hop | Answer only | Stopped normally | Same tokens as `full-gpu` |
|---|---:|---:|---:|---:|---:|---:|
| `full-gpu` | 24/24 | 12/12 | 12/12 | 10 | 24 | 24 (reference) |
| `full-split` | 24/24 | 12/12 | 12/12 | 10 | 24 | 17 |
| `fine10-gpu` | 24/24 | 12/12 | 12/12 | 10 | 24 | 13 |
| `fine10-split` | 24/24 | 12/12 | 12/12 | 10 | 24 | 12 |

- **No path lost an answer.** There were no disagreements on correctness, and no path hit the 512-token limit.
- **Wording did change.** All four paths produced identical tokens on the 12 needle questions. On the 12 two-hop questions, `full-split` matched the reference on 5, `fine10-gpu` on 1 and `fine10-split` on 0. The answers stayed correct, but the text is not a byte-for-byte reproduction of GPU-only decode, including on the exact split, where small rounding differences can change a close token choice in free-running generation.
- **The test hit its ceiling.** Because every path scored 24/24, this run cannot rank them. With 24 of 24 correct, the one-sided 95% lower bound on a path's accuracy for this kind of question is 88.3%, so a loss smaller than about 12 points would not be visible here.
- **Scope.** This covers synthetic retrieval questions at 128K only. It does not establish answer quality at 512K or 1M.
