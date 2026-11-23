# Native CPU kernel, larger thread teams

Written November 23, 2026, **before this run has started**.

The [previous run](../kimi-native-cpu-r3-20261123/README.md) used six CPU threads end to end. On the CPU alone, eleven threads took 8.97 ms against 11.65 ms for six. This run tests whether the extra cores also shorten the full decode.

## Cases

All native cases use the two-ended schedule with asynchronous merge and 2048-token claims. They are compared with GPU-only and with `native-t6-c128-async` in the same shuffled rounds.

| Case | Threads | Chunk |
|---|---:|---:|
| `native-t6-c128-async` | 6 | 128 |
| `native-t6-c64-async` | 6 | 64 |
| `native-t8-c64-async` | 8 | 64 |
| `native-t11-c64-async` | 11 | 64 |
| `native-t11-c128-async` | 11 | 128 |

Teams take CPUs 6 to 11 first, then 1 to 5. CPU 0 stays free for the host thread. The host's PyTorch threads may still run on CPUs 1 to 5, so teams above six can compete with them. That cost is part of what this run measures.

The run reuses the 512K and 1M prefixes, as the project owner allowed, so the chosen team size is **not** held out.

## Result

Job `02c59489` exited 0. All 55 fetched files passed SHA-256 verification, and 79 tests passed on CUDA. Each case ran 12 paired rounds.

| Case | 512K | vs GPU-only | 1M | vs GPU-only |
|---|---:|---:|---:|---:|
| GPU-only | 1,976.4 ms | | 3,199.2 ms | |
| 6 threads, chunk 128 | 1,852.2 ms | -6.22%, 12/12 | 2,860.9 ms | -10.65%, 12/12 |
| **6 threads, chunk 64** | **1,824.5 ms** | **-8.08%, 12/12** | **2,783.6 ms** | **-13.05%, 12/12** |
| 8 threads, chunk 64 | 1,940.5 ms | -1.90%, 10/12 | 2,968.2 ms | -7.09%, 12/12 |
| 11 threads, chunk 64 | 2,437.7 ms | +22.81%, 0/12 | 3,798.6 ms | +17.95%, 2/12 |
| 11 threads, chunk 128 | 2,482.9 ms | +25.69%, 0/12 | 3,946.8 ms | +22.63%, 0/12 |

Six threads with chunk 64 is the fastest case. Against chunk 128 it is -1.30% at 512K (8/12) and -1.97% at 1M (11/12), so that step alone is Unclassified under the project gates.

## Reading

Teams above six slowed the whole decode. In the 1M profile rounds at 11 threads, the GPU partition took about 2,970 ms against about 1,970 ms at six threads, even though the CPU took a similar share. These teams occupied CPUs 1 to 5, which the host threads were also allowed to use, so the likely cause is CPU contention with the host. This run does not prove that cause. The next run confines the host to CPUs the team does not use.
