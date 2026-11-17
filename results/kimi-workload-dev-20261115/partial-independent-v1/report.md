# Interim independent decode evaluation

This snapshot covers 548/792 frozen paths from 60 locally verified run directories.
Under the original per-path criteria, 548 paths passed and 0 failed. Overall independent certification was still false at this checkpoint.

| Context length | Paths | Passed/failed | p50 error, median/max | Total-time error, median/max | Max p95 error |
|---|---:|---:|---:|---:|---:|
| 49152 | 198 | 198/0 | 1.31% / 8.26% | 1.33% / 9.11% | 11.85% |
| 393216 | 198 | 198/0 | 1.11% / 6.25% | 1.13% / 5.84% | 12.51% |
| 786432 | 152 | 152/0 | 1.80% / 7.95% | 1.09% / 5.64% | 14.42% |

## Configuration selection by candidate group

- hold-1048544 fraction=0.1: 0/66 candidates available. Regret relative to the best of the full group is undefined.
- hold-1048544 fraction=1.0: 0/132 candidates available. Regret relative to the best of the full group is undefined.
- hold-393216 fraction=0.1: regret=0.00%, passed=True; predicted t1 selected-fine10, measured best t1 selected-fine10
- hold-393216 fraction=1.0: regret=0.68%, passed=True; predicted t4 absorbed-full, measured best t12 absorbed-full
- hold-49152 fraction=0.1: regret=1.08%, passed=True; predicted t6 selected-fine10, measured best t1 selected-fine10
- hold-49152 fraction=1.0: regret=0.48%, passed=True; predicted t12 absorbed-full, measured best t8 absorbed-full
- hold-786432 fraction=0.1: 52/66 candidates available. Regret relative to the best of the full group is undefined.
- hold-786432 fraction=1.0: 100/132 candidates available. Regret relative to the best of the full group is undefined.

## Ten paths with the largest total-time errors

- hold-49152 t12 split-f1.0-s0.375-serial-p0: predicted=4476.6ms, actual=4925.3ms, error=9.11%, failed_gates=[]
- hold-49152 t12 split-f1.0-s0.625-serial-p0: predicted=5330.6ms, actual=5795.8ms, error=8.03%, failed_gates=[]
- hold-49152 t12 split-f1.0-s0.125-serial-p0: predicted=3741.9ms, actual=4031.5ms, error=7.18%, failed_gates=[]
- hold-49152 t2 split-f1.0-s0.125-concurrent-p0: predicted=3415.1ms, actual=3189.8ms, error=7.06%, failed_gates=[]
- hold-49152 t2 split-f1.0-s0.125-serial-p1: predicted=4249.3ms, actual=3974.2ms, error=6.92%, failed_gates=[]
- hold-49152 t2 split-f1.0-s0.125-concurrent-p1: predicted=3431.3ms, actual=3234.8ms, error=6.07%, failed_gates=[]
- hold-49152 t12 split-f1.0-s0.875-serial-p0: predicted=6304.6ms, actual=6704.8ms, error=5.97%, failed_gates=[]
- hold-393216 t8 split-f1.0-s0.875-serial-p1: predicted=35938.5ms, actual=38167.9ms, error=5.84%, failed_gates=[]
- hold-786432 t1 split-f1.0-s0.125-concurrent-p1: predicted=41432.2ms, actual=39221.1ms, error=5.64%, failed_gates=[]
- hold-786432 t6 split-f1.0-s0.375-concurrent-p0: predicted=32476.7ms, actual=30762.9ms, error=5.57%, failed_gates=[]

The JSON preserves all paths and failures. This interim comparison used the original full-matrix evaluation code, predictor and thresholds. No holdout observations entered fitting, coefficient selection or cost-model development.
Checks covered the frozen model, source, hardware, runtime, freeze timing, previously audited data hashes, repeat counts, coverage and duplicate configurations. The logits check used the existing numerical audit of the original tensors.
Large remote logs were transferred outside GPU timing windows. The coverage denominator includes outstanding groups and completed groups whose data had yet to arrive.
FIFO request scheduling, combined prefill paths and end-to-end time to first token require separate validation.
