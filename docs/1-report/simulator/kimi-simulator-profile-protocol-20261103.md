# Profiling protocol for simulator inputs (2026-11-03)

> **Label: IN REPORT (methodology).** Simulator work (phase 9). Report what it found and how it shaped the method, not its speed predictions. Quote only the numbers listed in the [evidence map](../evidence-map.md#simulator-methodology). See the [documentation map](../../README.md) for labels.

This round only completes measurements within the specified range, does not develop a simulator, does not optimize the attention kernel, does not change the default settings, and does not run 1M. The frozen source and protocol are in `results/kimi-simulator-profile-20261103/run-r1/`. The original results are not covered.

## Scope

| Stage | Purpose | Configuration number |
|---|---|---:|
| base-a / base-b | Same input, two independent processes, different random order, verify reproducibility | Each 26 |
| holdout | Length, proportion, thread combination, and new input seed of the basic matrix that did not participate are left for subsequent simulator verification. | 5 |
| resident | Same component protocol, real BF16 48B weight-resident GPU, and standalone pairing | 8 |
| resident-repeat | Independent processes, different measurement orders, repeated weights are embedded in the matrix and the real model | 8+10 paths |
| real model | 8K real prefill, after restoring the same cache, count one teacher token; real full/fine10 selector | 10 paths |

Base history length 4K/16K/64K/128K; block size 128/4096; 10%/100% choice; main 4 threads, and 1/12 threads counter. Also have 256MiB CPU and 256MiB GPU cache eviction attempts, main thread/CPU worker ingress thread affinity probe. Record the affinity of all visible threads, without assuming that internal OpenMP pools are completely isolated.

Each configuration compares CPU share 0/0.1/0.25/0.5/1, with each share tested separately for packed serial, packed concurrent, and actual contiguous adapter. Each item includes 5 warmup +30 official samples; each round randomly scrambles all paths and records the actual order. Independent components are also tested for gather, BF16→FP32, CPU/GPU attention, H2D/D2H, Q D2H, partial H2D, launch, and sync. Timing is from host wall to CUDA completion; explicit recording of component allocation and synchronization ranges. Fixed BF16 storage, FP32 computation, H32/R512/shared64/NoPE128/V128, disabled TF32.

The target was 65 configurations × 25 operations × 30 repeats = 48,750 component/path samples, plus 300 real-model token samples. The separate resident-repeat run added 6,000 component/path and 300 model samples, bringing the total to 55,350. Every run used identical source. Base runs used order seeds 11/29 and input seed 750. The holdout used seed 1750 and order 41. The resident run used seed 750 and order 53; resident-repeat used order 71.

## Timelines and instrumentation overhead

Do not add profiler for the official delayed sample. The pre-specified representative scenarios will also capture CPU stage start and end, CUDA stream event windows, and Chrome/Kineto trace. The manual timeline of CPU workers is used to supplement the profiler's cross-thread coverage limits. CUDA stream event windows may include waiting and cannot be equivalent to GPU busy time; host inclusive time, CUDA windows, and kernel duration cannot be added together.

Real model trace uses the original `KimiActivityProfiler` annotation to label KDA, MLP/MoE, norm, embedding, MLA projection, and attention; it saves the actual CUDA activity and its range intersection. Side‑channel recording captures GPU temperature/frequency/power consumption/utilization and memory, as well as process context switching/small‑page errors per run. They help explain anomalies and are not equivalent to hardware bandwidth counters or OS scheduler trace.

## Whole-model protocol

Fixed original revision, BF16 checkpoint, weights and KDA retained on GPU. After 8192 token reference prefill, for selector fraction0.1/1 ×5 CPU share, restore the same KDA and MLA prefix, test the same teacher token; restore does not count towards the decode wall clock, selector, current KV append, all model layers and completion synchronization are counted. Save input IDs/hash, raw logits, top1, dispatch/select/logical payload fields. This experiment is for performance execution and numerical comparison, not for generating answer quality test.

## Data acceptance and resources

First, pass all 88 Kimi tests (including actual CUDA). The completeness verification checks include the hash of the source code, configuration/sample count, random order, original sample p50/p95 recalculation, partitioning and real model dispatch, and actual CUDA activity in trace. A 10% relative difference in p50 across the same configuration across processes is a reproducibility observation threshold set before running; it does not mean that samples are deleted due to failure or the threshold is relaxed. The p95 of 30 samples is only an empirical percentile and does not represent that rare long tails have been modeled.

There is only one gpu-submit task, physical CPU0–11; execution in order of stages, independent Python process. The baseline has a hard upper limit of 1800s per round, holdout 900s, resident + real model 1500s, the first task's total budget is less than the queue limit; resident-repeat has another queue task with a hard upper limit of 1800s, executed in order. home has an over-allocated quota, using independent `/dev/shm/group1-kimi-simprofile-20261103`, keeper remains until the evidence download and verification is completed. After that, release the own process, do not delete the historical assets.

"Coverage complete" only means that the above matrix is complete and cannot be expressed as a simulator with an approximated real hardware built. 1M, other GPU/CPU, other models, extreme tail latency, hardware PCIe/DRAM counters, prefill pipeline concurrency are not included.

## Execution amendments and retained data

The original resident-repeat task still executes in reality after receiving the revoke request; its result is retained as an additional independent reference, not deleted or rewritten. resident-repeat-v2 only adds 10 types of real selector layout playback after the official timing is complete, recording each layer's block IDs; the timed code and kernel remain unchanged. Finally, there are 3 rounds of independent weight resident/real model data.

Another fixed-stage task with a 180-second queue: measure Q absorption, value projection, and GPU merge separately on 100 samples; add nested stage windows to the internal function of the actual adapter outside the timer to verify bit-consistent output before and after instrumentation. It complements the projection/actual continuous interval path that the packed timeline does not cover. The baseline/stationary original samples are 60,750, the real model 900, the fixed stage 300, totaling 61,950; there are also independent instrumented timelines/traces.

The real model log shows that causal_conv1d short convolution uses PyTorch reference fallback; this round retains the current environment and does not install or switch the kernel during measurement. In the subsequent simulator, this software path must be bound, and these numbers cannot be directly used for the short convolution implementation after optimization.
