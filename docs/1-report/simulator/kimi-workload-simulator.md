# Local Kimi workload simulator

> **Label: IN REPORT (methodology).** Simulator work (phase 9). Report what it found and how it shaped the method, not its speed predictions. Quote only the numbers listed in the [evidence map](../evidence-map.md#simulator-methodology). See the [documentation map](../../README.md) for labels.

The default model combines the frozen decode and prefill predictors with whole-step timings fitted on training data for eight full-history split configurations near one million tokens. All eight passed the targeted independent evaluation. Use the simulator to estimate runtime and screen CPU/GPU partition and prefetch choices on the measured hardware. Confirm predicted gains of 2%–3% on hardware. [Independent results](../../../results/kimi-step-repair-v2/result/REPORT.md)

## Running the example

Run the example from the repository root with Python 3.10+ and NumPy. The November 17 snapshot includes the two training traces and frozen predictors needed for the example. Fitting the predictors again requires the full local training archive.

```sh
mkdir -p /private/tmp/kimi-sim-demo
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 -m analysis.kimi_workload_simulator \
  --scenario examples/kimi-workload/three-requests.json \
  --output /private/tmp/kimi-sim-demo/report.json \
  --trace /private/tmp/kimi-sim-demo/trace.json

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 -m unittest discover \
  -s tests -p test_kimi_workload_simulator.py -v
```

To exercise the repaired paths directly, use the same command with `--scenario results/kimi-position-correction-v1/scenario.json` and a fresh output path. It simulates 32 steps with one and two CPU threads. The one-thread prediction for step 30 exceeds step 23 by 579.2 ms. An explicit `--bundle examples/kimi-workload/models-v1.json` selects the historical v5 model.

To build the portable distribution from a committed checkout, run `make simulator`. Extract `dist/kimi-simulator.tar.gz`, enter `kimi-simulator/`, and run the example above with Python 3.10+ and NumPy. The archive contains the runtime, both example workloads, their inputs, the validated bundle and its independent scores. The full test suite runs from the checkout.

Output is generated exclusively, and existing files will not be overwritten. `trace.json` is in Chrome/Perfetto trace format, with all segments being predicted, not real-time profiler traces. The example uses three requests with different arrival times and a 4K training trajectory, with each executing 16 decode steps; the backends are absorbed/full, split/full/concurrent/prefetch, and selected/fine10. It is used to demonstrate configuration access and does not constitute a fair backend ranking of equal quality.

## Implementation

- Single resident model, batch=1, non-preemptive FIFO. Only queued upon arrival; the next request starts only after the previous request is completed, breaking ties at the same arrival time in order of input.
- `prefill` Initialization: Divide the entire prompt into blocks of 32–512 tokens, predict each block using the frozen prefill model, count the index upload once, and finally execute the decode within the capture range.
- `prepared_prefix` Initialization: Explicit assumption prefix is ready, only simulates decode; does not account for loading, recovery, prefill, or indexing upload times.
- decode uses seven MLA layers as the training baseline to select block trajectories and measured configuration metadata. CPU/GPU share, serial/concurrent, backend, thread, cross-layer prefetch are all entered into prediction through the frozen **whole model per step cost**. No component time is added and repeated for overlapping parts.
- Each operation is exclusive to `resident_node` resources. No construction of unmeasured cross-request CPU/GPU/DMA overlaps.
- Output the waiting, service, response times for each request, the time spent at each stage and the start/end times of each step, as well as the throughput and idle/busy time within the window. Idle time does not include the time before the first request arrives.
- The scheduling uses the predicted p50 for each operation; p95 is only an operation annotation and is not considered as the p95 of the total response time or the upper bound of confidence. The cumulative p50 is not the exact median of the entire request delay distribution.

## Input requirements and data separation

The current manifest lists the decode predictor, prefill predictor and whole-step profile. The program checks that the two models share the same hardware and numerical kernels.

Each request must specify `id`, non-negative finite `arrival_ms`, `decode`, and `initialization`.

- `decode.trace` can only be the predictor `training`, the only path registered in the list; **before reading the path content**, check the list; then verify the SHA of the entire file and `dataset=train`, reject mixed/holdout data.
- `decode.workload` and `config_name` must be included in the training file. The number of threads comes from the capture environment and is not arbitrarily covered; `steps` cannot exceed the actual capture steps (and at most 32), and the length cannot exceed the model range and the 1M limit.
- Each step must have seven different MLA layers and legal, non-repeating blocks. It will not repeat the last trajectory step to extrapolate any length of output.
- The prefill backend must have frozen models. The current initialization and decode combination requires 4 threads to avoid the overhead of thread switching. The capacity must cover prompt+decode and be between 512–1M.
- The uploaded payload/capacity must match the records in the prefill training log; the uploaded actual test time will not participate in the simulation.
- Predicting without reading the candidate `samples`, `total_ms`, and uploaded `timing`; these fields, even if synthesized test data is replaced with invalid data, do not change the timeline. Changing the actual training file will first be rejected by SHA.
- No fit/tune/evaluate/validation parameters were specified, and no independent validation output was invoked; `recommendations_enabled` is fixed to false. The report includes the SHA of the training input, predictor, simulator, and scenario used.

## Scope and further validation

The released latency bundle describes the archived runtime measured before the [full-history preparation repair](../../../results/kimi-full-history-range-20261118/README.md). The same configuration names now reach different code in full-history split decode. Predictions from this bundle remain reproducible for the archived implementation. Reusing it to tune the repaired runtime requires new cost measurements.

This version is a **training trajectory driven workload simulation**, not a generation of text, quality evaluation of answers, cycle-accurate hardware models, or multi-request concurrent serving implementation.

The prefill multi-block combination is a cost combination that has not yet been independently verified; the captured decode is teacher-forced and cannot indicate the actual generation selection trajectory. Output name `time_to_first_decode_completion_ms` is deliberately not called TTFT: the prefill first token logits, sampling, etc., are not modeled separately. Weight loading, prefix restoration, request state cleanup/switching between requests, and memory capacity feasibility are not included in the prediction. Reserved capacity matches the upload training shape, but the caching behavior of combining into a complete request still requires end-to-end verification later.

Concurrent requests, batching, preempting, KV admission/eviction, and component-level resource scheduling should be considered as subsequent extensions, and a corresponding training measurement is required to provide a reliable cost. These gaps cannot be filled by reading the current independent acceptance results.

During development the server ran its frozen evaluation independently. Any future cost-model revision must use training data and undergo evaluation on fresh independent data. The server controller, gpu-submit jobs, source-v19, evaluation matrix and thresholds were outside the scope of this development work.

## Training-trace comparison of partitioning and prefetch

On November 15, 2026, the comparison covered 20 configurations at 32K context with 4 threads, full block selection, a prepared prefix and 16 decode steps. It crossed five CPU shares (0%, 25%, 50%, 75%, 100%) with serial or concurrent execution and prefetch off or on. Each simulation started independently from the same state. After generating all predictions, the script read total execution times from six repeats of each registered training trace.

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 scripts/compare_kimi_workload_training.py \
  --bundle examples/kimi-workload/models-v1.json \
  --trace results/kimi-expanded-20261104/calibration-short-t4-r2/measure.jsonl \
  --workload train-32768 --steps 16 \
  --output-dir /private/tmp/kimi-training-comparison-32k
```

Use a new output directory. The JSON, CSV and Markdown results are in `results/kimi-workload-dev-20261115/compare-32k-t4/`. The simulator predicted that serial execution with 0% CPU attention share and prefetch off would be fastest (1261.8 ms). On the training traces, concurrent execution with 0% CPU share and prefetch on was fastest (1272.2 ms). The predicted choice took 0.66% longer in the measurements. The maximum total-time error across the 20 configurations was 1.84%. This comparison used training data only and did not change coefficients or enable automatic selection.

## CPU position costs near the context limit

An optional bundle adds length-specific CPU position costs to serial full-history split decode at zero CPU attention share, with prefetch disabled and one or two threads. It covers the 32 steps following a 1,048,544-token prefix. Its full-history input computes the exact selected geometry without a captured trace. The original bundle still reproduces frozen v5. [Forecast, training method and fresh evaluation](../../../results/kimi-position-correction-v1/REPORT.md)
