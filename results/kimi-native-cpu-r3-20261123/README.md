# Native CPU kernel, rewritten hot paths

Written November 23, 2026, **before this run has started**.

The [previous run](../kimi-native-cpu-r2-20261123/README.md) showed that the native kernel was 7% slower than six-thread PyTorch at its default setting. One thread took 110 ms against PyTorch's 88 ms, and a 2048-token claim cut into eight chunks gave six threads the throughput of four.

## Changes

1. **Default chunk.** 128 tokens instead of 256, so a claim splits into 16 pieces.
2. **BF16 widening.** Each thread widens its chunk to FP32 sixteen values at a time, instead of converting one scalar per multiply.
3. **Register-blocked kernels.** Scores and numerators use a 12-by-2-vector kernel. On the server's GCC 13.3, its 24 accumulators stay in registers with no stack references.
4. **Parallel fold.** Numerator folding runs across column blocks. Each element still folds chunks in the same order, so the result does not depend on the thread count.
5. **Cache lines.** The claim counter and barrier no longer share a line with the read-only job description.
6. **Profile rounds.** After the timed rounds, the CPU probe records compute time, fold time and per-thread busy time for each native configuration. These rounds do not enter any timing comparison.

## Reading

- `native-t6-c128` against `torch-t6` gives the CPU speedup.
- `native-two-ended-c2048-async` against `gpu-only` and against `two-ended-c2048-async` gives the end-to-end result at 512K and 1M.
- This run reuses the earlier 512K and 1M prefixes. The project owner waived the fresh-prefix requirement for choosing the chunk size, so the chunk choice is **not** held out.

## Result

Job `064068c6` exited 0. All 57 fetched files passed SHA-256 verification, and 79 tests passed on CUDA.

**CPU kernel, 131,072 tokens, median of 15 rounds.**

| Threads | PyTorch | Native, chunk 128 | Speedup |
|---:|---:|---:|---:|
| 1 | 94.96 ms | 45.69 ms | 2.08x |
| 2 | 61.66 ms | 24.28 ms | 2.54x |
| 4 | 42.38 ms | 14.60 ms | 2.90x |
| 6 | 33.20 ms | 11.65 ms | 2.85x |
| 8 | not run | 10.57 ms | |
| 11 | not run | 8.97 ms | |

Native output was identical across thread counts and within 7.1e-7 relative L2 of PyTorch.

**End to end, 16 decode steps, 12 paired rounds.**

| Context | GPU-only | PyTorch two-ended | Native two-ended | Native vs GPU-only | Native vs PyTorch |
|---|---:|---:|---:|---:|---:|
| 512K | 1,954.5 ms | 1,933.4 ms | 1,843.1 ms | -5.75%, 12/12, Faster | -4.54%, 12/12, Faster |
| 1M | 3,205.9 ms | 3,094.7 ms | 2,884.7 ms | -10.18%, 12/12, Faster | -7.02%, 12/12, Faster |

The CPU took a median 16.4% of the tokens, up from about 8% with PyTorch.

## Limits

- **The 1M baseline drifted.** GPU-only took 3,040.7 ms in r2 and 3,205.9 ms here, while native two-ended moved from 2,900.3 ms to 2,884.7 ms. The paired −10.18% is valid within this run, but it should not be read as a 10% drop from the r2 absolute time. The 512K baseline did not drift (1,961.0 ms to 1,954.5 ms).
- **Split logits are not bit-equal to GPU-only.** Relative L2 was 1.6% at 512K and 1.9% at 1M, with top-1 agreement on 16 of 16 steps. The PyTorch split path differs by a similar amount. The source of this difference has not been isolated.
- **Thread scaling is below linear.** The profile rounds show threads stay busy, so the loss is slower per-thread work rather than idle waiting. Each configuration has one profile round, and the cause (clock speed, memory or cache) was not measured.
