# Kimi CPU MLA and isolated profiling (2026-11-03)

> **Label: CONTEXT.** Background or project history. Use it for motivation, related work or limitations, not as a reported result. See the [documentation map](../../README.md) for labels.

The implementation added compressed-latent CPU attention, CPU/GPU partial-result merging and an explicit split interface. Profiling covered transfers, actual kernels and controlled overlap. All 86 hardware tests passed, and 12 production-shape components passed an FP64 oracle check. The real 48B checkpoint completed a 512-token prefix and 4 teacher-forced tokens. This stage retained the reference default and ended without starting a 1M run, committing or pushing.

The serial adapter's largest held-out latency error at 8K was 8.49%. Instability in the packed concurrent path caused the overall cost model to return `heldout_validation_failed`. The study produced no validated partition recommendation, whole-model speedup claim or long-context quality result.

## Implementation and interfaces

- `kvoffload/kimi_cpu_attention.py`: GPU absorbs Q's key projection; CPU directly uses BF16 compressed latent/shared KV for FP32 computation. `[H,Q,R]` partial output and `[H,Q]` natural logarithmic LSE. After normalizer merging per head, a value projection is performed on the GPU. Supports absolute causal positions, empty partitions, non-contiguous tail portions, sink/recent deduplication, and complete non-overlapping coverage check.
- `kvoffload/kimi_split.py`: The selected collection is partitioned at a fixed ratio; the CPU reads consecutive cache views, and the GPU only moves the bounded tiles that are responsible for it. Supports full or existing fine10 selection of block collections. Current whole model dispatch is serial; concurrency is only experimented in independent benchmarks.
- `KimiCapacityOffload(..., decode_backend="split", split_cpu_share=...)`: Explicitly enabled, the proportion includes 0 and 1; default parameters remain unchanged. Weights and KDA are left on the GPU, and historical data is not expanded into K/V per head, and no quantization is performed. Automatic model loading calibration or online scheduler is not implemented.
- `bench/kimi_split_profile.py`, `analysis/kimi_split_cost.py`: Isolation measurement, original samples, and machine-independent interpolation models; cannot mix or extrapolate across machines, shapes, threads, layouts, or paths.

The CPU test covers different head counts, BF16/FP32, 0/partial/100% partitioning, uneven/extreme scores, empty partition, non-contiguous selection and causal boundaries. Micro-whole-model testing includes the union selected by full and fine10; the random selection blocks in performance data only simulate the same storage/access form, and do not include fine10 ranking cost.

## Numerical correctness

85 of 86 tests on the machine passed, 1 CUDA test skipped as expected; all 86 tests on the server passed as well. Previously, 9 tests on the independent CUDA partial stage also passed.

The 12 device component checks used H=32, rank=512, NoPE=128, shared=64, V=128 and a 257-token history. They crossed full or noncontiguous target sets with FP32 or BF16 and CPU shares of 0/0.25/1. Against an expanded FP64 oracle, maximum relative L2 was `2.8204e-7` in FP32 and `4.3898e-5` in BF16. The maximum absolute BF16 error was `0.000244140625`.

The real model is fixed revision `e1df551a447157d4658b573f9a695d57658590e9`. After common reference prefill with 512 tokens, the same KDA cache and MLA prefix are restored, and the same 4 teacher tokens are input. Each split configuration is actually called 28 times (7 MLA layers × 4 tokens), and the 7-layer cache reaches 516.

| Decode path | CPU share | Relative absorbed logits L2 | Maximum absolute difference | Top-1 consistency |
|---|---:|---:|---:|---:|
| absorbed | 0 | 0 | 0 | 4/4 |
| expanded reference | 0 | 0.8760% | 0.425781 | 4/4 |
| split | 0 | 0.6076% | 0.136719 | 4/4 |
| split | 0.25 | 0.7502% | 0.203125 | 4/4 |
| split | 1 | 1.0187% | 0.375000 | 4/4 |

The archive contains the input IDs and their hash, top-1 IDs by configuration, per-layer dispatch and transfer fields, and aggregate differences. Without the full logits tensor, the recorded differences can only be checked against the validation code. The 4 positions tested here do not measure answer quality, EOS behavior or throughput. The earlier 5% raw-logit threshold applied to a different test.

## Hardware resources and profiling protocol

Development is parallelized on the local machine; the server performance phase allocates a single course exclusively for a thread. `gpu-submit` allocation. The server is Threadripper PRO 9945WX, using physical cores 0–11 (no SMT siblings); a single RTX PRO 6000 Blackwell Max-Q, torch 2.14.0+cu132. The entire source cache is pre-pinned in CUDA measurements, with BF16 storage/FP32 operations consistent with the adapter.

fit History 1K/4K/16K, independent held-out 8K; threads 1/4/12, access block 128/4096, fetch ratio 10%/100%, CPU share 0/0.25/0.5/1. Each point 2 warmup + 5 original samples, complete synchronization wall clock timing. 48 geometric configurations, 1104 measurement records, profiling itself 11.498 seconds, excluding model loading/correctness phase. Only single-round, fixed measurement order, hot cache/reuse buffers, cannot be considered as continuous DRAM/PCIe peak bandwidth.

Three different paths are modeled separately:

1. `dispatch_serial`: Actual adapter includes partition, Q absorption, CPU local read, Q D2H, GPU KV H2D, position construction/checksumming, partial H2D/merge, value projection, and completion synchronization; does not include selector, current KV append, and other model layers.
2. `split_serial`: A pre-allocated packed baseline for staging and two gather operations for CPU/GPU; includes transport/attention/merge, excluding Q absorption, value projection, buffer allocation, and selector.
3. `split_concurrent`: Same packed path, CPU worker and main thread GPU branching overlap significantly; record the number of worker threads and include actual CPU packing/attention contention. Do not simply add or take the maximum of independent stages.

Separate save of contiguous read/copy, block copy, gather, BF16→FP32, pinned H2D/D2H, sync/launch, CPU/GPU attention. Example: 16K full retrieval, CPU kernel of 4 threads ~ 5.00 ms, GPU kernel ~ 0.54 ms; H2D of 18.87 MB application KV payload ~ 0.338 ms. This is wall clock result of specified hot cache component path, not hardware PCIe count.

## Partitioning and cost-model results

Among the 48 configurations of the actual adapter: the fastest are 38 with CPU share 0, and the fastest are 10 with share 1, with no mixed share being faster. 100% retrieval is prioritized for GPU. The CPU advantage mainly appears in fragmented 128-token blocks, 10% retrieval:

| Actual serial adapter, 4 threads | CPU share 0 | CPU share 1 |
|---|---:|---:|
| 8K history, 128-token blocks, 10% | 2.478 ms | 1.334 ms |
| 16K history, 128-token blocks, 10% | 4.068 ms | 2.098 ms |
| 8K history, 4096-token blocks, 10% | **0.538 ms** | 0.694 ms |

The above is the minimum observed value within the component, not a stable deployment recommendation. CPU advantages may mainly come from avoiding multiple GPU dispatch/validation/data transfer overheads; the packed GPU path description also indicates optimization space, and cannot be claimed that CPU attention is universally superior to GPU.

The cost model only fits the fit length and performs linear interpolation tests on the held-out data. A fixed maximum relative error of 25% is set before running, with no relaxation of the threshold:

| Path | Held-out points | Average absolute relative error | Maximum error | Over 25% |
|---|---:|---:|---:|---:|
| Actual `dispatch_serial` | 48 | 2.686% | 8.491% | 0 |
| Packed serial | 48 | 6.613% | 40.883% | 1 |
| Packed concurrent | 48 | 20.235% | 418.828% | 5 |

Global model threshold failed, `recommendations=[]`; the candidates were only retained in `exploratory_candidates`. The actual serial subset satisfies the same 25% value condition, but does not bypass the global failure based on this. The original sample for the worst concurrent fit point was 1.17–13.45 ms, corresponding to a 8K held-out median of 0.559 ms; no outliers were removed. Scheduling/thread contention is a possible cause, and trace data has not been collected at the moment, so the attribution cannot be determined.

If the next step continues, it should be limited to the fragmented 10% scenario of the real selector, the crossover repetition pairing of 4 threads and share 0 and 1, and then determine whether a longer context or automatic loading calibration is needed. There is no basis at present to expand the mixed-share sweep, the online concurrent path, or restart 1M.

## Evidence, reproduction and failed runs

`results/kimi-cpu-split-20261103/summary.json` for audit summary, `server-r2/` saved the complete source code hash, protocol, environment, original samples, component/model events, and cost summary. The first round `server-r1/` failed to package two historical audit-test fixtures due to missing them, with 84/86 tests passing but not entering profiling/model; the failed log was preserved as is. r2 only completed the read-only fixture after supplementing it and passed all tests, without modifying the old results.

Successful task `2c855d57-ab4a-49f8-a3c1-f7cf459c83a1`, final `COMPLETE`. After downloading the evidence, verification confirmed that no activity experiment process was executed, and the SSH keeper has been released; records are available in `resource-release.json`. Home has a super-soft allocation, therefore the experiment used an independent `/dev/shm`, and no historical assets were deleted.

```bash
python3 analysis/summarize_kimi_cpu_split.py \
  results/kimi-cpu-split-20261103/server-r2 --output /tmp/kimi-split-audit.json
python3 analysis/kimi_split_cost.py \
  results/kimi-cpu-split-20261103/server-r2/profile.jsonl \
  --output /tmp/kimi-split-cost.json
```

Two orders refuse to cover existing outputs. For development division/resource planning, see `docs/2-context/cpu-split-first-attempt/kimi-cpu-split-plan-20261103.md`; the original 1M quality threshold and the boundary of the previous 128K combination results remain unchanged.
