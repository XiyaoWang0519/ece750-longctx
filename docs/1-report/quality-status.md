# Answer quality status

> **Label: IN REPORT.** Main-line document for the final report. Cite numbers from here, checked against the [evidence map](evidence-map.md). See the [documentation map](../README.md) for labels.

This page holds the full answer-quality tables at 512K and 1M. The README, the timeline, the experiment index and the evidence map give the short result and link here.

## 512K and 1M

<!-- QUALITY-512K-1M:START -->
**Status: measured.** Jobs `ed2b47e5` (512K) and `7cb908b3` (1M) ran 24 synthetic questions per length (12 needle, 12 two-hop) on one shared passage, with free-running greedy decode of up to 512 tokens. All 48 questions started every path from the same first-token logits. [Run README](../../results/kimi-quality-512k-1m-20261123/README.md)

| Path | 512K correct | 512K needle / two-hop | 1M correct | 1M needle / two-hop |
|---|---:|---:|---:|---:|
| `full-gpu` | 23/24 | 12/12, 11/12 | 15/24 | 12/12, 3/12 |
| `full-split` | 23/24 | 12/12, 11/12 | 15/24 | 12/12, 3/12 |
| `fine10-gpu` | 23/24 | 12/12, 11/12 | 16/24 | 12/12, 4/12 |
| `fine10-paced` | 23/24 | 12/12, 11/12 | 16/24 | 12/12, 4/12 |

Paired against `full-gpu`: questions the reference answered and the path missed (lost), and the reverse (gained).

| Path | 512K lost / gained | 1M lost / gained | Same tokens as `full-gpu`, 512K | Same tokens as `full-gpu`, 1M |
|---|---:|---:|---:|---:|
| `full-split` | 0 / 0 | 0 / 0 | 22 | 21 |
| `fine10-gpu` | 0 / 0 | 1 / 2 | 23 | 18 |
| `fine10-paced` | 0 / 0 | 0 / 1 | 24 | 20 |

- **512K.** No path lost a question. All four paths missed the same two-hop question with the same wrong code.
- **Exact split.** `full-split` gave the same correct and incorrect answers as `full-gpu` on every question at both lengths.
- **1M two-hop.** `full-gpu` itself answered 3 of 12. These misses come from the model or the inference path that every decode path shares at this length, not from the faster paths. The earlier [1M two-hop diagnosis](1m-quality-diagnosis/README.md) could not separate those two causes.
- **Fine10 at 1M.** `fine10-gpu` lost one two-hop question and gained two. `fine10-paced` lost none and gained one. With this few disagreements, the gains are not evidence that fine10 is better.
- **Needle recall.** Every path answered all 12 needle questions at both lengths.

**Supported wording:** "At 512K and 1M, none of the faster paths answered fewer questions than GPU-only decode on 24 synthetic questions per length. The exact split matched GPU-only on every question." At 1M, `fine10-gpu` missed one question the reference answered and answered two it missed, so do not say that no path lost a single question.

**Limits (keep next to the wording).** All questions at each length come from one passage, and the 1M passage repeats part of the corpus. Two-hop accuracy at 1M is low for the reference itself, so that task has little room to show a loss. A tie on 24 questions cannot rule out a small quality cost.
<!-- QUALITY-512K-1M:END -->

## Measured so far at 128K

Job `3f0ee291` ran 24 synthetic questions (12 needle, 12 two-hop) with free-running greedy decode of up to 512 tokens. [Run README](../../results/kimi-split-quality-20261123/README.md)

| Path | Correct | Needle | Two-hop | Stopped normally | Same tokens as `full-gpu` |
|---|---:|---:|---:|---:|---:|
| `full-gpu` | 24/24 | 12/12 | 12/12 | 24 | 24 (reference) |
| `full-split` | 24/24 | 12/12 | 12/12 | 24 | 17 |
| `fine10-gpu` | 24/24 | 12/12 | 12/12 | 24 | 13 |
| `fine10-split` | 24/24 | 12/12 | 12/12 | 24 | 12 |

Every path scored 24/24, so this test cannot rank them. With 24 of 24 correct, the one-sided 95% lower bound on accuracy is 88.3%, so a loss smaller than about 12 points would not be visible.

## Earlier 1M result

The October 23 run is a different test and stays on record: full history and fine10 each answered 3/4 synthetic questions, so its quality gate **failed**. The failed question and its diagnosis are in the [timeline](../2-context/timeline.md#phase-6-diagnosing-the-1m-failure-november-2-to-3).

## How to update this page

When the new runs finish:

1. Replace the table and wording between the `QUALITY-512K-1M` markers. Link each new `results/kimi-quality-*` folder.
2. Add one row per new run to the [experiment index](../2-context/experiments.md#answer-quality-at-512k-and-1m).
3. Add the supported numbers to the [evidence map](evidence-map.md#answer-quality).
4. Add a dated note to the [final record](kimi-two-ended-cpu-gpu-20261123.md), which describes 512K and 1M quality as of November 23.
5. Find any remaining statements with this command:

```bash
git grep -nE 'QUALITY-512K|(512K|1M).{0,40}(untested|quality)|quality.{0,40}(512K|1M)' -- README.md 'docs/*.md' 'docs/2-context/*.md'
```
