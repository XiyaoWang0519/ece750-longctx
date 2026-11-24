# Kimi CPU attention and profiling: bounded development protocol

> **Label: CONTEXT.** Background or project history. Use it for motivation, related work or limitations, not as a reported result. See the [documentation map](../../README.md) for labels.

Date: 2026-11-03 (America/Toronto). Scope follows `docs/4-archive/handoff-log-20261123.md`.

## Parallel ownership and resource schedule

- A: compressed-latent attention, per-head natural-log normalizers, stable merge,
  explicit absolute positions, selection/partition validation, CPU correctness.
- B: CPU access/packing/conversion, pinned H2D/D2H, launch/synchronization,
  actual attention, controlled split concurrency, empirical cost interpolation.
- Integration: explicit split decode adapter and short-context acceptance.
- Coordinator: source freeze, server access, exclusive timing, evidence and review.

Development and small CPU correctness tests may overlap on the Mac, using at most
two torch threads per worker. The Mac is not a proxy for server performance.
Server measurements run one process at a time under the course `gpu-submit`
queue. CPU-only server measurements also run inside that allocation to prevent
our CPU benchmark from competing with our CUDA benchmark. Deliberate CPU/GPU
overlap is a separately labelled experiment inside that single job.

Server inspected before work: AMD Ryzen Threadripper PRO 9945WX (12 physical
cores, 24 logical CPUs), 124 GiB RAM, torch 2.14.0+cu132, Python 3.12.3. No active
group1 experiment was present. Home is over soft quota. The isolated run root is
`/dev/shm/group1-kimi-split-20261103-r1`; an SSH keeper protects its lifetime until
evidence is copied locally. Only the coordinator submits jobs.

## Shared representation and gates

KV remains compressed BF16: latent `[N,512]`, shared RoPE key `[N,64]` for the
real checkpoint. The GPU absorbs the key projection into Q. A device-generic
partial routine consumes FP32 Q `[H,Q,512]` and `[H,Q,64]`, BF16 stored KV, key and
query absolute positions, and the module's attention scale. It computes in FP32
and returns normalized latent output `[H,Q,512]` plus per-head natural-log LSE
`[H,Q]`. The merged latent output receives the value projection once on GPU.
Weights and KDA states stay on GPU; no expanded historical K/V or quantization.

CPU and GPU token sets must be disjoint and exactly cover the selected union.
Sinks/recent are deduplicated. Empty partitions have zero output and negative
infinity LSE; two empty partitions merge to the same. Use the same Q/KV and
selected set for all split shares. The default reference backend is unchanged.

Gate order:

1. CPU FP64-oracle tests: shares 0/partial/1, unequal scores, empty partitions,
   extreme normalizers, non-aligned lengths, causal boundaries, varied heads.
2. Actual CUDA partial and merged-output checks, keeping CPU-only results distinct.
3. Isolated server microbenchmarks with raw samples, warmups, thread/block sweeps,
   BF16-to-FP32 cost and measured transfer scopes. Controlled serial/concurrent
   comparisons include query D2H and partial-output/LSE H2D.
4. Fit only same-host/layout/precision measurements, validate held-out lengths,
   and rank a small measured set of CPU shares including zero. Do not extrapolate
   unmeasured long contexts or infer quality from a timing simulator.
5. Short-context whole-model acceptance after component correctness; no 1M run.

The initial component suite is bounded to small contexts (at most 32K); a real
checkpoint acceptance, if run, is bounded to 1K prompt tokens and a few decode
steps. Numerical agreement and teacher-forced top-1 agreement are implementation
checks, not task-quality or long-context evidence.

## Evidence and scope

New artifacts live in `results/kimi-cpu-split-20261103/`. Freeze source SHA256,
protocol arguments, seed, model revision where used, software/hardware identity,
raw samples and failure records. Keep earlier results and uncommitted work intact.
Do not commit, push, notify teammates, change reference defaults, restart 1M, or
expand into a generic serving framework.

Existing results have distinct scopes: the archived 128K combo report measures
independent whole-run Flash/fine10 versus reference/full configurations; the
earlier activity profiler attributes elapsed device/CPU intervals. Neither is
an isolated measurement of the new CPU kernel or a calibrated split-cost model.
