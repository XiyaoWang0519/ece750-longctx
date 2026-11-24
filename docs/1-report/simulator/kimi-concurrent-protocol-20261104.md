# Real resident-model concurrency and independent split validation

> **Label: IN REPORT (methodology).** Simulator work (phase 9). Report what it found and how it shaped the method, not its speed predictions. Quote only the numbers listed in the [evidence map](../evidence-map.md#simulator-methodology). See the [documentation map](../../README.md) for labels.

Declared before collecting this execution path's timings. This extends the
serial-only proof; previous results and thresholds remain unchanged.

## Implementation and resources

The opt-in split adapter uses one persistent CPU worker shared across all seven
MLA layers. Complete absorbed-query D2H precedes submission; CPU partition and
GPU partition execute concurrently; join and per-head LSE merge precede value
projection. Both modes use identical partition, tiles, arithmetic and merge
order. Weights and all KDA work remain on GPU. This is within-layer attention
overlap, not cross-layer prefetch. Default execution remains serial.

Same Nebula20 hardware/model revision/BF16/batch1 as the prior proof. Reference
prefill/short-convolution fallback, key tile4096. PASSIVE OpenMP waiting, four
threads per team, main physical cores0–3 and worker6–9 (eight-core compute
budget), interop1, TF32 off. Bind before pool initialization and verify all
thread masks after warmup. Serial and concurrent comparisons reserve the same
core budget. One GPU job at a time through gpu-submit, <=5000s per job. No1M.

## Training and blind evaluation

Calibration reuses hashed real prefixes4K/16K/32K/128K from the previous proof,
but collects fresh resident-model timings for BOTH serial/concurrent modes and
shares0/.25/.5/.75/1, fraction.1/1, sixteen consecutive teacher-forced steps.
Each variant gets a complete warmup trajectory and six measured trajectories,
randomized by trajectory with recorded seeds/order. Reset only between
trajectories. Model load, prefix restore and diagnostic hashes excluded.

New holdout prefixes24K structured experiment records and96K War and Peace
offset1100000 are captured without decode timing during calibration. Freeze
predictor and source hashes before collecting any holdout timing. Holdout uses
32 consecutive steps, six measured trajectories after warmup, BOTH execution
modes, fractions.1/1, and shares0/.125/.25/.375/.5/.625/.75/.875/1. Thus four
shares, both workloads, two lengths, and steps16–31 are unseen in fitting.
The predictor may consume only the share0 baseline selection trace for each
workload/fraction, repartitioning it counterfactually for other shares.

## Gates and evidence

For EVERY workload/fraction/share/execution: pooled token p50 error<=10%,
empirical p95 error<=20%, >=90% of step medians within15%, trajectory-total
median error<=10%. For each workload/fraction/execution and jointly over both
modes, chosen candidate measured p50<=1.05*best measured p50. Report all
candidate errors, measured speedups and margins. Numerical repeat and
serial/concurrent same-share logits, selections, Q and MoE routes compared;
exact matches reported, differences investigated, never hidden by top1 alone.

Clean uninstrumented timing is primary. Separate resident-model stage spans
and CUPTI CPU/CUDA traces establish actual overlap (CPU partition interval
intersecting device kernel activity). Profiler costs are not summed into clean
latency. Preserve GPU telemetry, thread affinity, raw samples, prefix and
source hashes, failures, predictor freeze and validation-run metadata.

Training-only selection of a geometry/critical-path empirical predictor is
allowed; do not fit coefficients to holdout. Failed models remain archived.
A revised model requires fresh untouched validation data, not rerun-until-pass.
Refuse unsupported hardware/runtime, lengths outside4K–128K, other selector
fractions, cross-layer pipelines, batching, and other kernels. Success here
supports fixed global split experiments on the implemented concurrent path;
it does not establish a cycle-accurate or arbitrary-schedule simulator.

## Training-only refinement, declared before independent validation

The first candidate's blocked training CV exposed a12.50% normalized error
when withholding full/concurrent share.25 (and10.10% at.5). Preserve
`predictor-v1.json` as an unvalidated candidate. No24K/96K decode timing has
been collected. Add full/concurrent shares.1/.2/.3/.4 at the same four hashed
training prefixes, sixteen steps and six repetitions. Repeat share0/serial as
a fresh-process control; save untimed serial references for every new share
and verify identical logits/selection/routes. This targets the branch-cost
transition without repeating the entire matrix. Pool only matching
hardware/kernel/runtime training inputs, fit a new predictor, then freeze
before the unchanged holdout protocol. The held-out shares.125/.375/.625/.875
remain absent from fitting. Thresholds are unchanged.

## Cross-process control failure and profiler carryover diagnosis

Refinement's share0/serial control is faster by16.48%/15.33%/15.35% at16K/32K/128K
despite matching Q/selection/routes/logits hashes;4K differs only0.52%. Training
CV of the pooled v2 still fails (13.17%). Do not accept this pool or start blind
validation. GPU median SM/memory clocks match between runs. Initial calibration
ran CUPTI traces after each workload; refinement did not. Hypothesis: profiler
state persists into subsequent clean windows.

Use two fresh resident-model processes on the same16K prefix. Both collect
full/share0 serial, full/share.25 concurrent, fine10/share.25 concurrent, three
phases each with a complete warmup and six16-step trajectories. First compare
before/after observer-only diagnostic calls. Then one process performs CPU+CUDA
profiler captures, while the other performs the same observer-only sham calls.
Compare subsequent clean timing and raw logits, with GPU telemetry. Diagnostic
work is outside clean timing. Preserve all failed candidate/data versions.

Both controls completed. Observer-only calls leave medians stable. CPU+CUDA
profiling changes the subsequent full/share0 serial median57.447→68.700ms,
full/share.25 concurrent60.207→70.709ms, fine/share.25 concurrent59.600→70.834ms.
The fresh sham process stays57.444→57.355ms,60.473→60.550ms,59.932→59.723ms.
Same-variant logits remain bit-identical throughout. These observations identify
persistent post-profiler overhead on this stack; they do not identify the exact
internal profiler implementation mechanism.

Recollect all primary calibration paths in a fresh `calibrate_clean` process
that never invokes a profiler. Preserve and reuse the two unchanged holdout
prefix files without re-prefill. The trace-free refinement may join this pool
only with matching runtime/kernel/hardware and checked cross-process controls.
The predictor rejects training from a profiler-containing process. Independent
validation also runs without any profiler; existing separate diagnostic traces
remain concurrency evidence only. Holdout timing is still untouched and all
acceptance thresholds remain unchanged.
