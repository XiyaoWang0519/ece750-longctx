# Relative-runtime simulator and its resolution on training data

> **Label: IN REPORT (methodology).** Simulator work (phase 9). Report what it found and how it shaped the method, not its speed predictions. Quote only the numbers listed in the [evidence map](../evidence-map.md#simulator-methodology). See the [documentation map](../../README.md) for labels.

`analysis/kimi_delta_simulator.py` is a local research implementation, separate from frozen v5 and workload v1. It tests whether CPU/GPU partitioning, serial/concurrent execution and prefetch schemes can be distinguished at a 2%–3% difference. This round used only the 52 raw logs listed in the frozen model's training manifest. It used no independent observations for coefficient or method selection and ran no SSH or GPU jobs.

**Neither tested candidate demonstrated reliable resolution of 2%–3% gains.** The original version remains in use. All candidates, counterexamples, coverage gaps and failed trials were archived.

## Models and validation

- Each pair comes from the same capture, workload and thread count and differs in one factor. Predict the ratio of total runtimes over 16 steps, then calculate the fraction of runtime saved as `1 - candidate / baseline`.
- First-round candidates interpolated absolute runtime over length and share, used log-length interpolation, interpolated same-capture log ratios directly, or fitted a relative CPU-share cost curve constrained by paired differences. The last method requires a connected set of share comparisons and declines to predict disconnected cases.
- The second round added the existing 17 trajectory-geometry features, with shared coefficients and terms for execution/prefetch mode. It fitted absolute times and paired differences jointly, with ridge fixed at 0.01 and difference-loss weights of 0/1/4. The archive retains the first-round trials and their lack of consistent improvement.
- The 17 outer folds held out 5 intermediate context lengths and 12 intermediate CPU shares, one entire group at a time. Training pairs were formed only after removing that group from every source. All six repeats of each path stayed together.
- Within each outer training set, grouped inner folds selected the method and estimated its error distribution. CV predictions excluded the original v5 coefficients fitted on all data. Each fold refitted its own absolute-time baseline using the method selected in the inner folds. Its errors therefore describe a different evaluation from the original v5 independent report.
- Comparisons cover the split backend, matched thread counts, registered full/fine10 environments and 16 steps. Prefill, cross-thread comparisons, new hardware and request queuing fall outside that scope. Extrapolation at the 1M and 4K endpoints has yet to be validated. The interface rejects out-of-support queries.

## Results and limitations

The results are in `results/kimi-delta-dev-20261115/REPORT.md` and each trial's `validation.json`. Across 1602 training paths, the 17 folds evaluated 4026 pairs within common interpolation support and recorded 2790 additional pairs with insufficient support. Pairs overlap, and a path can appear on different holdout axes. The record count therefore exceeds the number of independent observations.

Among 70 grouped holdouts with a measured runtime reduction of 2%–3%, the second candidate predicted the correct direction in 57 cases. Its median speedup error was 1.135 percentage points and its 95th-percentile error was 3.388 percentage points. The absolute-runtime baseline got 58 directions right. Neither candidate demonstrated reliable resolution of 2%–3% gains across the full range.

The empirical training error band uses the 95th percentile of absolute difference errors in inner CV. Reliability for small predicted gains remains unvalidated. The validation JSON field `resolved_count` is a diagnostic count of bands that exclude zero. The published interface returns `resolution=unresolved` and `recommendations_enabled=false`. `empirical_direction` reports only the direction implied arithmetically by the band; this is not a confidence interval.

In 643 of 1602 training paths, the range across six repeats exceeded 2% of the median. This range quantifies observed within-capture variation. It establishes neither an irreducible noise floor nor a confidence interval for the median. Resolving small effects requires paired measurements and independent run blocks to assess between-run drift.

This was an adaptive study within training. Once a new candidate is fixed, its independent evaluation requires a fresh holdout that was unavailable during inspection and development. The existing server-side independent matrix evaluates the original frozen version only.

## Reproduction

Run from the project root directory, dependent on Python and NumPy, without requiring torch, GPU, VPN or server.

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python3 -m analysis.kimi_delta_simulator train \
  --bundle examples/kimi-workload/models-v1.json \
  --output-dir /private/tmp/kimi-delta-new-training-run

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
python3 -m analysis.kimi_delta_simulator compare \
  --model results/kimi-delta-dev-20261115/candidate-v1/model.json \
  --query examples/kimi-workload/delta-comparison.json \
  --output /private/tmp/kimi-delta-comparison.json

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
python3 -m unittest tests.test_kimi_delta_simulator
```

Output paths must be new. The model binds the prediction-code SHA. Training inputs must match the original frozen model's hash-bound training manifest. Holdouts, hash changes and incomplete repeats are rejected. Geometry queries check registration before opening a training baseline trace and exclude candidate timings from their features. Interpolated predictions use the fitted model and configuration alone.

`results/kimi-delta-dev-20261115/training-ab-protocol.md` proposes alternating A/B and B/A, independent run blocks, a prespecified target precision and budget, and fresh independent data after training. The proposal did not submit, queue or modify a server job.
