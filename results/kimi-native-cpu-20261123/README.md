# Coarse-grained native CPU kernel for two-ended decode

Written November 23, 2026, **before this kernel has run on the course server**.

## Why this run exists

The CPU limits how much history the two-ended scheduler can take from the GPU. In [archived CPU-limited runs](../kimi-config-sweep-20261118/run/paths.csv), six threads reached only about 3.5 times the speed of one thread, and eight or twelve threads were slower than six. The PyTorch path runs about a dozen separate parallel operations per CPU tile, so threads repeatedly wait for each other and sleep between them.

[`kimi_cpu_kernel.c`](../../kvoffload/kimi_cpu_kernel.c) changes the unit of parallel work. Each thread claims a 256-token chunk and computes it from start to finish in AVX-512. Chunk results are folded in chunk order, so the output does not depend on the thread count or claim timing. The PyTorch path remains the default.

## Run

[`run-course.sh`](run-course.sh) runs these stages:

1. The CUDA test suite, including the native kernel tests.
2. A CPU-only probe on 131,072 tokens at Kimi's real dimensions, with PyTorch at 1, 2, 4 and 6 threads, native at 1, 2, 4, 6, 8 and 11 threads, and native at six threads with other chunk sizes.
3. Decode at 512K, using the verified prefix with SHA-256 `337617b5c185e9de8ac993c840a6cfc9a512d9d62fb7618695921ac5f7ebb785`.
4. Decode at 1M, if the [1M asynchronous-merge run](../kimi-async-merge-1m-20261123/README.md) left its prefix. The prefix is checked against its internal tensor hashes and its SHA-256 is recorded.

Each decode stage has one warm-up, 12 randomized timed rounds and two instrumented rounds of GPU-only, two-ended and paced two-ended scheduling, each with the PyTorch and native CPU kernels. All split paths use the asynchronous merge and 2,048-token CPU claims.

## Frozen reading

1. **Safety.** The CUDA tests must pass. Native output must be bit-identical across thread counts, or the job fails. Logit differences against GPU-only are reported.
2. **Mechanism.** `native-t6-c256` against `torch-t6` in the CPU-only probe gives the CPU speedup.
3. **Goal.** `native-two-ended-c2048-async` at 1M is the primary path. `versus_gpu_only` applies the [project gates](../kimi-two-ended-512k-20261122/PROTOCOL.md) over all 12 rounds:
   - Faster: faster in every round, with a median reduction above 3%.
   - Small gain: faster in every round, with a median reduction of 3% or less.
   - Tie: median change within ±1%, without being faster in every round.
   - Slower: median change above +1%.
   - Unclassified: anything else.
4. **Secondary.** The same path at 512K is reported with the same gates. Other paths, thread counts and chunk sizes are context, and choosing a better one from this run needs a fresh prefix before it counts as held out.

## Pre-run predictions

The [two-ended model](../kimi-async-merge-1m-20261123/PREDICTION.md), with split cost held at its calibrated value, predicts these reductions against GPU-only:

| CPU speedup | 512K | 1M |
|---:|---:|---:|
| 1.3x | 1.3% | 5.1% |
| 1.6x | 2.5% | 6.6% |
| 2x | 3.9% | 8.6% |

These are model predictions. A local Apple M4 Pro test confirmed correctness and near-linear scaling to four threads, but it cannot predict AVX-512 speed on the course server's Threadripper.

## Outcome

Added after the job ended. **This run produced no measurements.** Job `a3f7afab` was cancelled at 07:16:33 UTC on November 23 while still queued, because its frozen package had two defects: the build disabled fused multiply-add, and the CPU probe could compare the kernel with single-threaded PyTorch. The [corrected rerun](../kimi-native-cpu-r2-20261123/README.md) replaced it.
