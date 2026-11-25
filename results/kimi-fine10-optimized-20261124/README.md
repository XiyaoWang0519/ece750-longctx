# Two fine10 optimizations: batched CPU claims and a native copy team

Written November 24, 2026, **before this run has started**.

The [stage runs](../kimi-fine10-stages-20261124/README.md) and the [idle-server matrix](../kimi-final-matrix-r2-20261124/README.md) showed two losses on the fine10 paths.

1. **The CPU team is mostly idle on fine10.** On the full history at 1M, the CPU side computed about 12,000 tokens per ms (19.1% of 1,048,544 tokens in 16.7 ms). On fine10 it computed about 4,600 (33.3% of 104,937 tokens in 7.7 ms). Retrieval cuts the history into runs of 128 tokens. The CPU side called the kernel once per run, and the kernel splits each call into 64-token chunks, so at most two of six threads worked on a short run.
2. **Packing selected runs for the GPU is a single-thread copy.** It is 71% to 73% of fine10's GPU-only MLA time, and most of the GPU side's time in the fine10 split.

## Changes

- **Batched CPU claims (`batch_spans`).** The CPU side passes every run of one claim to the kernel in one call (`kimi_update_spans`). Chunks still never cross a run, so the fold sees the same chunks in the same order. A C test and a unit test found the result bit-identical to one call per run, on one and on several threads.
- **Native copy team (`copy_threads`).** Selected runs are packed by a second native thread team (`kimi_gather`) on the host CPUs, for the staged gather, the streamed GPU-only path and the split's GPU side. The copied bytes are identical.

Both are opt-in. With neither set, every path runs as before.

## Cases

One warm-up, 12 randomized timed rounds and four profile rounds at 512K and 1M. Every fine10 case uses a 16K GPU tile. A copy team of `n` threads always runs with `n` host CPUs.

| Path | Variants |
|---|---|
| Full-history GPU-only, and full-history split | 6 host CPUs, as controls |
| Fine10 GPU-only, staged gather | 1 and 4 host CPUs unchanged. Copy teams of 2, 4 and 6 |
| Fine10 GPU-only, streamed runs | 4 host CPUs: unchanged, and with a copy team of 4 |
| Fine10 paced split | 1 and 4 host CPUs unchanged. Batched claims at 1 and 4. Copy team of 4 alone. Both at 2, 4 and 6. Both with a 2,048-token CPU claim at 4 |

## Reading

Each optimization is compared with the same path, tile and host size without it, using the project gates over 12 paired rounds.

1. **Copy team.** Staged fine10 with a copy team of 4 against staged fine10 on 4 host CPUs. Report the synchronized `gather` span.
2. **Batched claims.** The paced split with batched claims against the paced split, at 1 and at 4 host CPUs. Report the CPU's share and its tokens per ms.
3. **Both.** The fastest optimized split against the fastest optimized GPU-only fine10, and each against full-history GPU-only.

The prefixes are reused, so this run is not held out. Another group's GPU job was running when this job was queued, so the load records in `load-*.txt` decide whether the server was idle during the run.

## Pre-run prediction

At 1M:

| Quantity | Now | Predicted |
|---|---:|---:|
| Staged `gather` span per layer, copy team of 4 | 9.2 ms | 2.5 to 4 ms |
| Staged fine10 GPU-only, total | 1,940 to 1,960 ms on 4 host CPUs | 1,250 to 1,450 ms |
| CPU tokens per ms in the paced split, batched claims | about 4,600 | 8,000 to 12,000 |
| Paced split with both, total | 1,583 ms at best | 1,000 to 1,200 ms |
| Paced split with both against the fastest optimized GPU-only fine10 | | 8% to 16% faster, 12 of 12 |

- **Batched claims alone pass the Faster gate** against the unchanged paced split at 4 host CPUs.
- **The copy team helps GPU-only fine10 more than it helps the split**, because the split's CPU side already skips the copy.

A staged `gather` above 6 ms with four copy threads, or batched claims that do not raise the CPU's tokens per ms by half, would refute the diagnosis.
