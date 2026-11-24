# Native CPU kernel, host and team on separate cores

Written November 23, 2026, **before this run has started**.

In the [previous run](../kimi-native-teams-20261123/README.md), teams above six threads slowed the whole decode. Those teams shared CPUs 1 to 5 with the host threads that drive the GPU. This run gives each side its own CPUs.

## Cases

All native cases use the two-ended schedule, asynchronous merge, 2048-token claims and chunk 64.

| Case | Team threads | Team CPUs | Host CPUs |
|---|---:|---|---|
| `gpu-only` | 0 | none | 0-5 |
| `gpu-only-h2` | 0 | none | 0-1 |
| `native-t6-c64-h6-async` | 6 | 6-11 | 0-5 |
| `native-t6-c64-h2-async` | 6 | 6-11 | 0-1 |
| `native-t8-c64-h4-async` | 8 | 6-11, 4-5 | 0-3 |
| `native-t10-c64-h2-async` | 10 | 6-11, 2-5 | 0-1 |
| `native-t11-c64-h1-async` | 11 | 6-11, 1-5 | 0 |

`gpu-only-h2` shows whether a smaller host slows the GPU-only path. If it is faster than `gpu-only`, it is the fairer baseline.

The run reuses the 512K and 1M prefixes, as the project owner allowed, so the chosen configuration is **not** held out.

## Result

Job `de45a166` exited 0. All 55 fetched files passed SHA-256 verification, and 79 tests passed on CUDA. Each case ran 12 paired rounds.

| Case | 512K | vs GPU-only | 1M | vs GPU-only |
|---|---:|---:|---:|---:|
| GPU-only, 6 host CPUs | 1,966.9 ms | | 3,211.4 ms | |
| GPU-only, 2 host CPUs | 2,303.8 ms | +15.79%, 5/12 | 3,714.6 ms | +15.28%, 2/12 |
| **6 threads, 6 host CPUs** | **1,828.0 ms** | **-8.07%, 11/12** | **2,778.3 ms** | **-13.33%, 12/12** |
| 6 threads, 2 host CPUs | 2,058.7 ms | +4.13%, 5/12 | 3,374.5 ms | +4.94%, 2/12 |
| 8 threads, 4 host CPUs | 1,891.2 ms | -4.69%, 8/12 | 3,061.9 ms | -5.15%, 10/12 |
| 10 threads, 2 host CPUs | 2,197.8 ms | +11.41%, 2/12 | 3,319.4 ms | +2.61%, 4/12 |
| 11 threads, 1 host CPU | 2,195.7 ms | +10.90%, 3/12 | 3,332.9 ms | +3.56%, 3/12 |

## Reading

- **Six and six is the best split of the twelve cores.** It repeated the previous run: -8.08% then -8.07% at 512K, and -13.05% then -13.33% at 1M. Under the project gates the 1M result is Faster. The 512K result here is Unclassified because one of 12 rounds was slower.
- **Sharing cores was what stretched the 11-thread decode.** With separate cores, the 1M CPU and GPU partitions returned from about 27.5 ms to about 17 ms.
- **The host needs its cores.** GPU-only became about 15% slower on two host CPUs, so larger CPU teams lose more outside attention than they gain inside it. Slow and fast rounds were mixed in every narrowed-host case, and they did not follow any one preceding case.
- **The partition is close to its ideal.** At 1M, GPU-only spends about 22.0 ms per MLA layer and the CPU's rate implies about 90 ms for the whole history. A perfect split of those rates would take about 17.7 ms, and the measured partition took about 18.0 ms.
