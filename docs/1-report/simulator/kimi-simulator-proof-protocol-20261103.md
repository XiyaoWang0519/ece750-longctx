# Profiling adequacy: frozen replay and independent prediction

> **Label: IN REPORT (methodology).** Simulator work (phase 9). Report what it found and how it shaped the method, not its speed predictions. Quote only the numbers listed in the [evidence map](../evidence-map.md#simulator-methodology). See the [documentation map](../../README.md) for labels.

This supersedes matrix completion as a stopping criterion. Existing evidence is immutable. Target is a host/software-specific, batch-one decode performance simulator; not a cycle-accurate device simulator, answer-quality model, or 1M extrapolation. No production kernels/defaults change.

## Frozen before measuring

Hardware/software: the same ECE Nebula20 CPU/GPU, BF16 Kimi revision e1df551, FLA KDA and existing reference short convolution. Four intra-op threads, one inter-op thread, TF32 disabled. GPU jobs exclusively through gpu-submit, sequential, bounded below course limits. No other experiments launched concurrently. CPU affinity and software timing sources recorded.

Capture complete CPU MLA prefixes, selector bounds, all recurrent/conv cache fields, input IDs, tensor hashes and layer projection weights. Persist tensors, not just RNG seeds. Independent processes load these exact artifacts. Numerical equality, selection geometry and MoE routes are audited independently of wall timing. Raw failures stay in the archive.

Training workloads: 4096 and 16384 token disjoint War and Peace passages. Holdout: 8192 token structured laboratory records and 12288 token third disjoint passage. Each has 16 consecutive teacher-forced decode steps: states advance normally inside the sequence; only reset between trajectories. Fraction .1/1 and CPU share 0/.25/1. Six measured trajectories after one warmup per variant, randomly interleaved by trajectory. Holdout timings are not collected until predictor coefficients have been frozen. A second process repeats training and evaluates holdout. Diagnostic hooks run separately from clean latency.

Capture exact single-layer queries/KV/positions for first and last MLA layers at decode steps 0/15, with full and fine10, GPU-share reference trajectories. Replay serial adapter and packed serial/concurrent independently, including captured query values. Record data hashes and numerical comparison before profiling. Synthetic 4K/16K/128K probes supplement real traces for scheduling diagnosis, not full-model generalization.

## Acceptance, frozen before new data

- Frozen-state replay: all consumed tensors verified by hash; same variant independent process outputs compared bitwise and by raw relative L2; route and selected-block equality reported. Drift must be localized; no top1-only substitute.
- Complete-model predictor: on EACH held-out workload/variant, pooled per-token p50 error <=10%, empirical p95 error <=20%; at least 90% of step medians within15%. For each workload/fraction, chosen CPU share's measured p50 <=1.05 times best measured p50. Report per-trajectory total and prediction error as well, with total p50 <=10%.
- Single-layer frozen replay: independent-process p50 error <=10%, p95 <=20% per variant; failure identifies unsupported paths, not something to hide with a global average.
- Concurrency: fresh-process experiments with fixed thread counts, OpenMP wait policy, affinity and warmup; independent repetitions plus per-thread scheduler/CPU telemetry. Serial and concurrent branches remain separate. A failing concurrent mode must be rejected by the predictor with a reason; no unconditional max(CPU,GPU) formula.
- No refitting on holdout. A failed model becomes a recorded diagnostic. Any revision needs new untouched validation data/run and retains original thresholds. Explicit domain rejection outside measured hardware/kernel/layout/thread/length envelope.

Initial predictor: nonnegative regression on measured serial execution geometry (per-device run/tile/token counts and mixed-branch count), plus model fixed cost, using ONLY training timing and diagnostics. A simpler measured whole-path interpolation is a comparison, not a claim that costs compose. Quantile intervals estimated on training; independent validation assesses them. Profiler-inclusive stages never subtracted from uninstrumented timing.

Linux perf_event_paranoid=4 denied even task-clock/context-switch perf events. No privilege changes. /proc/self/task/*/schedstat and status, thread CPU clocks, physical CPU topology and GPU telemetry are available. They can identify scheduling delay; they cannot prove PCIe/DRAM saturation. Tail claims remain limited to empirical p95 and recorded workload; no rare-event SLA.

Stop only with explicit passed supported-domain gates, or documented irreducible environment/information blocker. Matrix/sample counts alone do not establish adequacy.

## Extension declared before measuring the long domain

Even a successful 4K–16K prediction gate cannot establish long-context adequacy. Extend exact-state real-model capture to 32K/128K training passages and a distinct64K holdout passage (War and Peace character offsets30000/500000/1600000). Same16-step, six-trajectory, fraction/share protocol and unchanged thresholds. These are reference-prefill/serial-split decode measurements; no1M. Long-domain tensors go to a separate archive to preserve the initial32 layer artifacts. Fit new coefficients only on32K/128K timing;64K timing collected only in an independent validation process after the new predictor is frozen. A model that fails is retained, and diagnostics guide the next intervention.

## Scheduling follow-up, declared from training/control observations

Two fresh-process controls showed large-workload concurrency strongly depends on OMP_WAIT_POLICY; reducing Python switch interval alone did not reproduce the benefit. Instrumented repeated paths differ from interleaved clean observations. Run ABBA(default/passive/passive/default), reversing blocked/interleaved order in the second half,200 samples per path at16K/128K fine10. These windows diagnose prior execution context; their timings are not pooled with the original mixed-order matrix.

The original frozen-layer training data also show heavy tails. Preserve and evaluate the v1 predictor, including its inadequate packed feature convention (selected runs are not packed attention runs). A separate candidate calibrates the same frozen tensors with PASSIVE waiting and blocked repeated paths; packed compute features use the actual gathered-contiguous runs/tiles. Candidate fitting may minimize relative timing error and fit p95 costs separately, using training data only, with original validation thresholds unchanged. The predictor binds wait policy, switch interval, execution order and kernel hashes; this controlled domain is not silently substituted for default execution. No production policy change.

For the long-domain acceptance probe, training may pool4K/16K/32K/128K calibration trajectories after verifying identical numerical-kernel hashes and execution context. Include total history length as a selector-cost feature. Repartition only the GPU baseline's block trace for alternative CPU shares, so predictions do not need the alternative's eventual selections/routes. Freeze the joint model before any64K timing is collected. The already-observed8K/12K data remain regression checks, not a fresh blind test of the joint model. All original thresholds remain unchanged.

## Internal-pool and working-set follow-up

PASSIVE/blocked training still exposed uncontrolled workers: three initial OpenMP threads retained masks0–23 although the main entry had been restricted to0–11. A new calibration restricts all existing startup threads to physical cores0–3 BEFORE torch.set_num_threads and places the CPU worker on6–9 BEFORE its pool initialization. After warming both teams, assert every observed mask is one of those disjoint sets and at least four threads exist in each set. Capture actual masks per case. This is a different experimental runtime, not a production change.

CPU packed cost also bends with working-set size. Add training-only derived prefixes of the real train16K/full/step0/layer3 artifact at1024,2048,3072,6144,8192,8193,10240,12288,12289,14336 tokens. These preserve real Q/KV values, with explicit parent/input hashes and fresh GPU reference outputs; they are component calibration inputs, not new full-model workloads. Powers-of-two plus one deliberately probe tile-count discontinuities. No holdout tensor or timing enters calibration. Packed cost may use per-share/fraction interpolation of complete measured paths across these knots; adapter keeps geometry regression. New input/state and independent process validation remain required, at unchanged10%/20%/5% gates. This tests generalization across real tensor values and process state, not wholly unseen tensor shapes.
