# Simulator profiling data interface

> **Label: IN REPORT (methodology).** Simulator work (phase 9). Report what it found and how it shaped the method, not its speed predictions. Quote only the numbers listed in the [evidence map](../evidence-map.md#simulator-methodology). See the [documentation map](../../README.md) for labels.

Read `run-r1/{base-a,base-b,holdout,resident}.jsonl`, do not mix the timing ranges of different events or paths. Source code, environment, and protocol are archived with the run.

- `started`: Input/sequence seed, parameters, torch parallel library configuration, machine/CPU affinity, dtype and fixed model dimensions, source code hash.
- `components`: Independent phase measurement; for each operation, `samples` saves round, wall clock ms, voluntary/non-voluntary context switches, and minor faults, while `order` records the actual random order. `summaries` can only recalculate from the original samples.
- `case`: 15 complete component paths (5 shares × 3 execution paths), same raw samples/order. `geometry` saves the total number of selected tokens, the list of consecutive intervals and lengths, and the selected hash; CPU affinity per thread is retained. CPU data pin, thermal cache, or eviction attempts must be as input conditions.
- `timeline`: The host stage interval and CUDA event stream window for independent diagnosis execution; includes instrumentation overhead and is not included in the official latency samples.
- `trace`: Independent Kineto Chrome trace file hash and event category statistics; CPU worker also has manual spans. Event duration may overlap, so it cannot be directly accumulated to estimate the inference wall clock.
- `model_loaded`: Real checkpoint revision and resident memory.
- `model_input`: Add an 8K prefix and a teacher token for complete IDs/hashes, prefill wall clock; not for generating quality inputs.
- `model_decode`: 30 times token latency with real model and prefix recovery, random interleaving; including selector, append, model layers and CUDA completion; reset/deep copy outside the timer. The actual selected/cpu/gpu token and payload in each layer are shown in dispatch.
- `activity_profile`: A combined instrumented trace and GPU activity intervals for the real model; do not use this to replace the model_decode wall clock without instrumentation.
- `complete` / `failed`: Only complete can be used to determine that the matrix coverage of the process is complete; all failed instances are retained as they are.

## Execution paths

`packed_serial` / `packed_concurrent`: Absorbed Q has been generated; the GPU partition is first gathered into reuse pinned buffers, and the CPU partition is also gathered, then the existing partial kernel is called. Includes Q return, KV/position upload, CPU/GPU attention, partial upload and merge; does not include selector, Q absorption, value projection or cache allocation.

`adapter`: Directly call the existing split_decode; CPU directly reads consecutive cache views, GPU sequentially runs/moves tiles within bounds. Includes partitioning, GPU projection, position creation/verification, transfer, attention, and merge; selector is provided outside the timing period. Whole-model integration of packed concurrency was still pending.

Actual model path: selector fraction0.1 or 1, not strictly selected_tokens/history==fraction, mandatory sink/recent and block tail will affect the actual quantity. It must be based on the dispatch field.

## Application payload and transfer dependencies

Compressed KV is `(512+64)*2=1152` bytes per token. Let N be the number of selected items, `floor(N*share)` be the number of CPUs, and GPU be the complement set:

- KV H2D: GPU count ×1152 bytes.
- Packed position H2D: GPU count ×8 bytes; the GPU position of the adapter is created on the device.
- When the CPU partition is not empty, Q D2H: 32×(512+64)×4 =73,728 bytes.
- Partial/LSE H2D when CPU partition is not empty: 32×(512+1)×4 =65,664 bytes.

This application uses tensor payload, which does not include PCIe protocol overhead, page/cache traffic, or full model append. The basic dependencies are Q ready→CPU compute→partial ready; GPU partition gather→KV upload→GPU compute; merge dependencies are partial on both sides. The actual concurrency level needs to be verified by the timeline, and it cannot be simply added or taken the maximum of independent stages.

## Conditions for use

First run `analysis/audit_kimi_sim_profile.py` to check the number of occurrences, hash, percentiles, and cross-process repeatability. Points that do not pass the repeatability threshold should be treated as noisy observations and cannot be considered as deterministic constants. The holdout data is temporarily only available for future simulator acceptance testing and has not been used to fit or adjust the cost model in this round. The sample size is insufficient to prove rare tail latency or cross-machine compatibility.
