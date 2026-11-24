# Two-ended decode with asynchronous merge at 1M

Written November 23, 2026, **before this experiment has run on the GPU**.

## Why this run exists

At [512K](../kimi-async-merge-20261123/README.md), the asynchronous merge was bit-identical to the blocking merge and made the two-ended paths 0.9% to 1.4% faster than their blocking versions. Both two-ended paths still tied GPU-only.

The CPU's saving grows with context length, while the fixed split cost does not. At 512K the two-ended path gives the CPU about 7.4% of the tokens, worth about 1.47 ms per layer at 1M against about 0.69 ms of fixed cost. **The pre-run prediction is about 3% faster than GPU-only**, which sits on the project's practical gate, so a pass is not assured.

## Run

[`run-course.sh`](run-course.sh) extends the verified 512K prefix (SHA-256 `337617b5c185e9de8ac993c840a6cfc9a512d9d62fb7618695921ac5f7ebb785`) to 1,048,544 tokens and decodes 16 more. The corpus has 786,425 tokens, so the last quarter of this context repeats the start of the text. That repeat is acceptable for a full-history timing test, but this prefix does not measure retrieval quality.

Each path gets one warm-up, 12 randomized timed rounds and two instrumented rounds:

- GPU-only, the control.
- Fixed 3/32 CPU share, blocking and asynchronous.
- Two-ended scheduling with 2,048-token CPU tiles, blocking and asynchronous.
- Paced two-ended scheduling, blocking and asynchronous.

## Frozen reading

1. **Safety.** The asynchronous fixed-share path must be bit-identical to its blocking path. A mismatch fails the job.
2. **Goal.** `versus_gpu_only` applies the [project gates](../kimi-two-ended-512k-20261122/PROTOCOL.md) over all 12 rounds:
   - Faster: faster in every round, with a median reduction above 3%.
   - Small gain: faster in every round, with a median reduction of 3% or less.
   - Tie: median change within ±1%, without being faster in every round.
   - Slower: median change above +1%.
   - Unclassified: anything else.
3. **Primary path.** `two-ended-c2048-async` is the primary path because it had the best median at 512K. The other paths are reported for context and cannot replace it as a win from this run.

## Result

The run finished on November 23 (job `f602e80b`, exit 0, 65 CUDA tests passed, [raw record](result/measure.jsonl)). The 1,048,544-token prefix has SHA-256 `e984b6b7abd0ae341dd3b7cf962378d48a056f80c33f7fa777828706f44cdafe`. GPU-only took a median of 3,183 ms.

**The primary path passed the Faster gate.** Two-ended decode with the asynchronous merge took 3,084 ms, a median paired change of **-3.52%** (95% bootstrap interval -3.98% to -3.05%), and was faster in all 12 rounds.

| Path | Median | Change vs GPU-only (95% interval) | Faster rounds | Gate |
|---|---:|---:|---:|---|
| **Two-ended, async (primary)** | **3,084 ms** | **-3.52% (-3.98 to -3.05)** | **12 of 12** | **Faster** |
| Two-ended, blocking | 3,096 ms | -3.23% (-3.59 to -1.97) | 12 of 12 | Faster |
| Paced two-ended, async | 3,098 ms | -2.97% (-3.52 to -2.25) | 12 of 12 | Small gain |
| Paced two-ended, blocking | 3,104 ms | -2.69% (-3.35 to -1.83) | 12 of 12 | Small gain |
| Fixed 3/32, blocking | 3,161 ms | -1.10% (-2.46 to +4.21) | 8 of 12 | Unclassified |
| Fixed 3/32, async | 3,159 ms | -1.02% (-2.88 to +12.14) | 7 of 12 | Unclassified |

- **Safety passed.** The asynchronous fixed-share path was bit-identical to its blocking path.
- **The balance was found at run time.** The primary path gave the CPU a median 8.2% of the tokens. The CPU took 19.7 ms and the GPU 20.2 ms per layer.
- **The asynchronous merge added little here.** Against the blocking two-ended path it changed time by -0.46% (-1.01 to -0.24), faster in 10 of 12 rounds.
- **Numerical equivalence is not established.** Split logits differ from GPU-only by 1.9% to 2.3% in relative L2, with top-1 agreement on all 16 steps. This has not been shown to be rounding alone.
- The last quarter of this context repeats the corpus, so this run measures full-history timing and says nothing about retrieval quality.
