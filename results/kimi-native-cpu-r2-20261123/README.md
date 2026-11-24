# Native CPU kernel, corrected rerun

Written November 23, 2026, **before this run has started**.

This run replaces [`kimi-native-cpu-20261123`](../kimi-native-cpu-20261123/README.md). That job (`a3f7afab-4f28-480e-8fd8-71dcbdbdc86b`) was cancelled at 07:16:33 UTC while still queued, so it produced no measurements. The stages, paths, primary path, gates and prefixes are unchanged, and that README's frozen reading applies here.

## Corrections

1. **PyTorch thread counts.** A worker's first PyTorch use adopted the latest process-wide count. On the server's PyTorch 2.14 build, workers created for 2, 4, 6 and 1 threads all ran with 1 thread before the fix and with 2, 4, 6 and 1 after it. The old CPU probe would have compared the native kernel against single-threaded PyTorch baselines. The probe now fails if a worker's count is wrong.
2. **FMA.** GCC's `-std=c11` disabled fused multiply-add. On the server's GCC 13.3, the kernel's 512-bit fused instruction count rose from 0 to 93 with `-ffp-contract=fast`.
3. **Safety gates.** The CPU probe now checks every native round, and the decode probe checks the warm-up and all timed rounds of each fixed-schedule path. Both previously compared only the warm-up. Two-ended paths are excluded because their partition depends on timing. The two instrumented profile rounds are not checked and do not enter the verdict.
4. **CPU timer.** The timed interval now includes per-query setup.
5. **Native boundary.** Stale or failed softmax states are rejected, outputs are always allocated on the CPU, and empty tiles are accepted.
6. **Gate arithmetic.** Paired changes use exact fractions of the logged millisecond totals.

The local suite on PyTorch 2.14.0 and Transformers 5.19.0 ran 100 tests, with 92 passing and 8 skipped. CUDA and AVX-512 execution are first exercised by this job.

## Known limits of this snapshot

Independent review recommended keeping this job. These limits remain in the frozen source:

- The CPU identity gate uses `torch.equal`, which treats `+0.0` and `-0.0` as equal, so it is value identity and not strict bit identity.
- Logged totals are summed floats, so a median within rounding of exactly 1% or 3% can land on the wrong side of a gate. Any median that close must be recomputed from the per-step timings before it is reported.

## Result

Added after job `e9539010` exited 0. All 57 fetched files passed SHA-256 verification. **This kernel was superseded by [r3](../kimi-native-cpu-r3-20261123/README.md)**, which rewrote its hot paths.

**CPU kernel, 131,072 tokens, median of 15 rounds.**

| Threads | PyTorch | Native, chunk 256 |
|---:|---:|---:|
| 1 | 88.42 ms | 109.81 ms |
| 2 | 59.26 ms | 56.30 ms |
| 4 | 37.54 ms | 29.42 ms |
| 6 | 26.94 ms | 28.98 ms |
| 8 | not run | 27.52 ms |
| 11 | not run | 26.12 ms |

At six threads, other chunk sizes took 23.54 ms (64), 23.37 ms (128), 28.66 ms (512) and 62.17 ms (1,024). Native output was identical across thread counts and within 3.3e-7 to 9.7e-7 relative L2 of PyTorch, depending on chunk size.

**End to end, 16 decode steps, 12 paired rounds, against GPU-only.**

| Path | 512K | Change | 1M | Change |
|---|---:|---:|---:|---:|
| GPU-only | 1,961.0 ms | | 3,040.7 ms | |
| PyTorch two-ended | 1,928.7 ms | -1.77%, 10/12, Unclassified | 2,940.6 ms | -3.73%, 12/12, Faster |
| PyTorch paced | 1,967.9 ms | +0.16%, 5/12, Tie | 2,952.3 ms | -3.01%, 12/12, Faster |
| **Native two-ended (primary)** | 1,938.5 ms | -1.64%, 9/12, Unclassified | **2,900.3 ms** | **-4.17%, 12/12, Faster** |
| Native paced | 1,959.2 ms | -0.97%, 7/12, Tie | 2,939.4 ms | -3.91%, 12/12, Faster |

## Reading

- **The primary path passed at 1M, but the kernel was not yet fast.** At its default chunk of 256 tokens, the native kernel was 7.6% slower than six-thread PyTorch on the CPU alone. It took about the same token share as PyTorch, about 8%.
- **One thread was slower than PyTorch.** The per-element work needed rewriting, which r3 did.
- **Chunk size mattered.** A 2,048-token claim cut into eight 256-token chunks gave six threads little to balance. Chunks of 64 or 128 tokens were about 19% faster.
