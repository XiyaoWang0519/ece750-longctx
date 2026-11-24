# Answer quality at 512K and 1M

Written November 23, 2026, **before this run has started**.

The speed results at 512K and 1M have no matching answer-quality test. The earlier test covered 128K only. This run asks whether the faster decode paths still answer correctly at the context lengths where their speedups were measured.

## Design

- **One shared passage.** Prefilling 1M separately for each question is not practical, so all questions use one long passage built from *War and Peace* with planted facts. The corpus has 786,425 tokens, so the last part of the 1M passage repeats earlier text. The planted facts are unique.
- **Two checkpoints of the same passage.** The context grows from 0 to 523,264 tokens, where the 512K questions run, then continues to 1,047,552 tokens, where the 1M questions run. This matches context that accumulates over time.
- **Questions.** 24 per length: 12 needle and 12 two-hop. Facts for each length are spread evenly across its context. Each length also has 12 unasked needle keys and 12 unasked two-hop chains as distractors.
- **Same starting state.** The question tokens run on the exact GPU path for every decode path. The first-token logits are hashed so the run can confirm that all four paths start from the same state.
- **Generation.** Free-running greedy decode, up to 512 tokens, stopping at EOS.
- **Scoring.** The existing rule: the output must contain exactly one distinct seven-digit code, and it must be the right one.
- **Prefill.** The Flash tiled prefill path, shared by all decode paths. Prefill speed is outside this test.

| Path | History | Attention |
|---|---|---|
| `full-gpu` | full | GPU, the reference |
| `full-split` | full | two-ended CPU/GPU split |
| `fine10-gpu` | fine10 | GPU |
| `fine10-paced` | fine10 | paced CPU/GPU split, the fastest path in the final timing matrix |

The order of the four paths is randomized for each question.

## Reading

1. Report correct answers out of 24 for each path at each length, overall and by task.
2. For each path, count questions the reference answered correctly and the path missed, and the reverse.
3. Report how many questions generated exactly the same tokens as `full-gpu`.
4. List every question on which the paths disagree.

**What this can show.** A question the reference answers and a faster path misses is direct evidence of a quality cost. With 24 questions from one passage, a tie cannot rule out a small loss. If `full-gpu` itself misses questions, those questions measure the model at that length and say nothing against the faster paths.

## Result

Course-queue tasks `ed2b47e5-7028-4717-9c20-5a67e0c2ba5a` (512K) and `7cb908b3-2fa6-4514-8027-33f5c5485665` (1M) both exited 0. All 24 questions completed on all four paths at both lengths. The summaries were recomputed from the raw `result/quality-512k.jsonl` and `result/quality-1m.jsonl` and match the stored `result/summary-*.json`. All 48 questions started every path from the same first-token logits.

| Path | 512K correct | 512K needle / two-hop | 1M correct | 1M needle / two-hop |
|---|---:|---:|---:|---:|
| `full-gpu` | 23/24 | 12/12, 11/12 | 15/24 | 12/12, 3/12 |
| `full-split` | 23/24 | 12/12, 11/12 | 15/24 | 12/12, 3/12 |
| `fine10-gpu` | 23/24 | 12/12, 11/12 | 16/24 | 12/12, 4/12 |
| `fine10-paced` | 23/24 | 12/12, 11/12 | 16/24 | 12/12, 4/12 |

Paired against `full-gpu`, counting questions the reference answered and the path missed (lost) and the reverse (gained):

| Path | 512K lost / gained | 1M lost / gained |
|---|---:|---:|
| `full-split` | 0 / 0 | 0 / 0 |
| `fine10-gpu` | 0 / 0 | 1 / 2 |
| `fine10-paced` | 0 / 0 | 0 / 1 |

- **No path lost a question at 512K.** All four paths missed the same two-hop question with the same wrong code.
- **The exact split matched the reference on every question at both lengths.** Its correct and incorrect answers were the same as `full-gpu`'s.
- **The model itself fails most two-hop questions at 1M.** `full-gpu` answered 3 of 12. In four of its misses it stopped after naming the person, without giving a code, the same behavior recorded in the October 1M test. In four others it gave a wrong code, and in one it gave the right code together with a second code. These misses come from the model at this length, not from the faster paths.
- **Fine10 did not lose answers at 1M on balance.** `fine10-gpu` lost one two-hop question and gained two. `fine10-paced` lost none and gained one. On `1m-two_hop-8`, the reference reached the right code but also listed a second code, which the scoring rule counts as wrong. With this few disagreements, the gains are not evidence that fine10 is better.
- **Needle recall was perfect.** Every path answered all 12 needle questions at both lengths.
- **Wording changed slightly.** At 1M, `full-split`, `fine10-gpu` and `fine10-paced` generated exactly the same tokens as `full-gpu` on 21, 18 and 20 of 24 questions. At 512K the counts were 22, 23 and 24.

**Limits.** All questions at each length come from one passage, and the 1M passage repeats part of the corpus. Two-hop accuracy at 1M is low for the reference itself, so that task has little room to show a loss. A tie on 24 questions cannot rule out a small quality cost.

### Run details

| | 512K | 1M |
|---|---:|---:|
| Prefill (Flash tiled) | 0 to 523,264 tokens, 692.2 s | 523,264 to 1,047,552 tokens, 1,797.1 s |
| Questions and decode | 24 questions, 21.1 min for the whole run | 24 questions, 54.8 min for the whole run |
| Peak allocated GPU memory | 98,904,417,792 bytes | 98,904,933,888 bytes |

The 8K smoke run before the 512K questions checked the job end to end. At 8K, fine10 keeps about 6 of 57 blocks and 5 of those are fixed sink and recent blocks, so its two fine10 misses there are not evidence about long context. Its record is in `result/smoke.jsonl`.

The 512K checkpoint (6.4 GB) and model state stayed on the server and are not in the repository.
