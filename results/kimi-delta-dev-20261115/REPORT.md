# Training-only evaluation of small runtime differences

Neither candidate reliably resolved 2%–3% speedups. Both ran locally on CPU using 52 registered training logs. Frozen v5 and workload simulator v1 remained the production references throughout the independent server evaluation.

## The 144 held-out comparisons with a measured difference of 2%–3%

This subset includes both speedups and slowdowns. The pairs share configurations. Errors below are absolute errors in predicted speedup, expressed in percentage points (pp).

| Method | Median error | 95th-percentile error | Correct direction |
|---|---:|---:|---:|
| Absolute-time baseline refitted within each fold | 1.128 pp | 3.835 pp | 123/144 |
| Direct ratio and response-curve candidate | 1.121 pp | 3.791 pp | 123/144 |
| Extended geometry and joint-difference candidate | 1.372 pp | 3.791 pp | 123/144 |

Of 70 comparisons with an actual 2%–3% reduction in runtime, the second candidate predicted the direction correctly in 57, compared with 58 for the baseline. Its median error was 1.135 pp and its 95th-percentile error was 3.388 pp.

## Coverage and model selection

Seventeen outer grouped folds yielded 4,026 comparisons within common support. The validation output records a further 2,790 exclusions for insufficient support by fold. Each outer split removed the held-out length or CPU-share group from every source. Inner folds selected the method and empirical error band. The absolute-time baseline was refitted per fold, so its errors here describe training cross-validation rather than the independent evaluation of frozen v5.

Across all supported comparisons, 95th-percentile errors were 5.102 pp for the baseline, 7.302 pp for the first candidate and 8.456 pp for the second. Added model complexity produced no consistent improvement.

## Uncertainty and interpretation

The empirical error band summarizes observed residuals. Its overall coverage does not establish coverage for small gains or provide a confidence interval. The validation JSON field `resolved_count` counts bands that exclude zero. The research interface still returns `unresolved`, and automatic recommendations remain disabled. Both `promoted` and `small_effect_resolution_validated` are false.

Across six repeats per training path, the median relative range was 1.649% and the 95th percentile was 5.667%. The range exceeded 2% on 643/1602 paths. These measurements describe observed variation. Additional repeats may improve precision.

All candidates and failed attempts are archived. Model selection used training data only. A future independent evaluation requires fresh, unexposed data.

## Follow-up

Alternate A/B and B/A on identical inputs within an allocation, estimate drift across independent run blocks, and choose the repeat count from the target interval width. No new training job was submitted or queued. The collection design is in [the paired training protocol](training-ab-protocol.md). The trial code, protocol, validation JSON and candidate models are archived alongside this report. [Reproduction and interface](../../docs/kimi-delta-simulator.md)
