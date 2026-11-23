# Asynchronous CPU-partial merge at 512K

Written November 22, 2026 (Toronto), **before this experiment has run on the GPU**.

## Why this run exists

The [overhead probe](../kimi-overhead-probe-20261122/README.md) measured a fixed split penalty of 0.71 ms per MLA layer (95% bootstrap interval 0.55 to 0.98). Archived stage timelines attribute it as follows:

| Part | ms per layer | Evidence |
|---|---:|---|
| CPU partial H2D and merge | 0.29 | 448 direct stage measurements with the GPU already idle |
| Lost asynchronous overlap | 0.19 | Forced-sync control, interval -0.02 to 0.39 |
| Query D2H | 0.04 | 1,568 direct stage measurements |
| Not located | 0.19 | Remainder |

The blocking `.to(device)` of the CPU partial makes the host wait for all queued GPU work. This run moves the partial through reusable pinned buffers with a non-blocking copy, so the host queues the merge behind running GPU work.

## Paths

[`run-course.sh`](run-course.sh) reuses the 512K prefix with SHA-256 `337617b5c185e9de8ac993c840a6cfc9a512d9d62fb7618695921ac5f7ebb785`. It runs one warm-up, 12 randomized timed rounds and two instrumented rounds of each path:

- GPU-only, the control.
- Fixed CPU shares 1/128 and 3/32, each blocking and asynchronous.
- Two-ended scheduling with 2,048-token CPU tiles, blocking and asynchronous.
- Paced two-ended scheduling, blocking and asynchronous. With the asynchronous merge, the pacer also reserves the measured host time needed to queue the merge.

## Frozen reading

1. **Safety.** Each asynchronous fixed-share path must be bit-identical to its blocking path. A mismatch fails the job.
2. **Merge effect.** `versus_blocking` reports the paired change of each asynchronous path against its blocking path.
3. **Goal.** `versus_gpu_only` applies the [project gates](../kimi-two-ended-512k-20261122/PROTOCOL.md) over all 12 rounds:
   - Faster: faster in every round, with a median reduction above 3%.
   - Small gain: faster in every round, with a median reduction of 3% or less.
   - Tie: median change within ±1%, without being faster in every round.
   - Slower: median change above +1%.
   - Unclassified: anything else, including a median gain above 1% without winning every round.

The upper bound from the archived attribution is about 4.25% if both the merge cost and the lost overlap disappear. Report every path, including slower ones. Best-path selection among these variants needs a fresh prefix before it is reported as a held-out result.

## Result

The run finished on November 23 (job `763ae041`, exit 0, 65 CUDA tests passed, [raw record](result/measure.jsonl)). GPU-only took a median of 1,981 ms in this run, against 1,797 ms in the overhead probe, so compare paths only within a run.

| Path | Blocking vs GPU-only | Async vs GPU-only | Async gate | Async vs blocking (95% interval) | Async faster rounds |
|---|---:|---:|---|---:|---:|
| Fixed 1/128 | +6.08% | +1.80% | Slower | -3.53% (-4.81 to -2.27) | 12 of 12 |
| Fixed 3/32 | +3.57% | +4.99% | Slower | +2.14% (-0.77 to +10.14) | 4 of 12 |
| Two-ended, 2,048-token CPU tile | +0.39% | -0.26% | Tie | -0.93% (-1.62 to -0.08) | 9 of 12 |
| Paced two-ended, 2,048-token CPU tile | +0.73% | +0.01% | Tie | -1.42% (-1.78 to -0.05) | 9 of 12 |

- **Safety passed.** Both asynchronous fixed-share paths were bit-identical to their blocking paths.
- **The mechanism works when the CPU finishes early.** At the 1/128 share, the host again ran 8.10 ms ahead of the GPU at MLA exit, against 8.67 ms for GPU-only and -0.02 ms for the blocking path.
- **No path beat GPU-only at 512K.** Near the balance point the host still waits for the CPU until the GPU is almost done, so little overlap returns.
- Logits of split paths differ from GPU-only by 1.4% to 1.9% in relative L2, with top-1 agreement on all 16 steps. This has not been shown to be rounding alone.
