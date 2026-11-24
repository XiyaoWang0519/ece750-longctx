# Rounding control for the split-decode logits

Written November 23, 2026, **before this run has started**.

Split decode gives logits about 1.7% (relative L2) away from GPU-only, with the same top-1 token on all 16 steps. Both paths compute the attention sum in FP32 and then round the result to BF16, so small differences can grow as they pass through later layers and steps.

This run asks how large that drift is when nothing changes except the grouping of the same sum.

| Case | Change from GPU-only |
|---|---|
| `gpu-only` | none, GPU tile 32,768 |
| `gpu-only-tile16k` | GPU tile 16,384 |
| `gpu-only-tile64k` | GPU tile 65,536 |
| `native-t6-c64-async` | two-ended split with the native CPU kernel |

## Reading

- If the tiled GPU-only cases differ from `gpu-only` by a similar amount to the split path, the split difference is consistent with ordinary rounding drift.
- If they differ by much less, the split path has a difference that rounding of this kind does not explain, and it needs its own investigation.
- The tile cases also check that 32,768 is not an unfairly slow GPU-only baseline.

## Result

Job `56ee7390` exited 0. All 55 fetched files passed SHA-256 verification, and 79 tests passed on CUDA. Each case ran 12 paired rounds.

**Logit distance from `gpu-only`, relative L2. All cases chose the same top-1 token on 16 of 16 steps.**

| Case | 512K | 1M |
|---|---:|---:|
| GPU tile 16,384 | 1.64% | 1.68% |
| GPU tile 65,536 | 1.34% | 1.65% |
| Native split | 1.95% | 2.02% |

**Native split against each GPU-only tiling.**

| Baseline | 512K baseline | Split change | 1M baseline | Split change |
|---|---:|---:|---:|---:|
| Tile 16,384 | 1,941.1 ms | -7.00%, 12/12, Faster | 3,190.6 ms | -12.71%, 12/12, Faster |
| Tile 32,768 | 1,967.0 ms | -7.69%, 12/12, Faster | 3,208.9 ms | -13.10%, 12/12, Faster |
| Tile 65,536 | 2,002.9 ms | -9.53%, 12/12, Faster | 3,216.9 ms | -13.44%, 12/12, Faster |

The native split took 1,810.2 ms at 512K and 2,791.0 ms at 1M.

## Reading

- **Most of the split difference is the size of ordinary rounding drift.** Regrouping the same GPU-only sum moved the logits by 1.3% to 1.7%, against 2.0% for the split path.
- **This does not prove the two are the same.** The split distance is 1.2 to 1.5 times the tiling controls in this run, and two controls cannot show whether that excess is noise. A correctness claim needs an FP64 or similarly higher-precision reference.
- **The speedup does not depend on the baseline tile.** The most conservative comparison uses the fastest GPU-only tile, 16,384: -7.00% at 512K and -12.71% at 1M.
