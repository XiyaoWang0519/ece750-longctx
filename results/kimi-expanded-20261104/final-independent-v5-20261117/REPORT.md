# Final independent evaluation of frozen v5

**November 17, 2026. The evaluation is complete. Eight decode configurations missed a frozen accuracy threshold, so v5 failed the overall acceptance test.** The audits verified the numerical results, source, archive integrity and timing of the freeze. All failures were retained. Successful configurations were counted once, thresholds stayed fixed and holdout data were used only for evaluation.

| Test | Coverage | Result |
|---|---:|---|
| Decode configurations | All 792, each counted once | 784 passed, 8 failed |
| Decode configuration selection | 8 groups | All passed, maximum selection regret 1.08% |
| Prefill configurations | 134 | All passed |
| Prefill backend selection | 67 groups | All passed, maximum selection regret 2.46% |
| Index upload | 5 | All passed |
| Raw results and freeze audit | 60 earlier successful directories plus 58 v12 directories | Passed. The local computation reproduced the server results. |

## Decode error and failed configurations

Absolute relative error in total decode time had a median of 1.269%, a 95th percentile of 4.557% and a maximum of 10.494%. These descriptive statistics establish neither a confidence interval nor the minimum detectable speedup.

All eight failures occurred on hold-1048544/full with CPU attention shares of 0 or 0.125. Seven used one thread and one used two threads. Each missed the requirement that at least 90% of steps have at most 15% prediction error. The two-thread configuration also exceeded the p95 error threshold (20.017% observed) and total-time threshold (10.494% observed). The raw measurements passed the numerical audit and remain in the evaluation. These results identify the affected configurations and metrics. Hardware attribution requires diagnostic measurements.

| Threads | Configuration | Fraction of steps within tolerance | Failed thresholds |
|---:|---|---:|---|
| 1 | split-f1.0-s0.0-serial-p0 | 81.250% | at_least_90pct_steps_within_15pct |
| 1 | split-f1.0-s0.0-concurrent-p0 | 81.250% | at_least_90pct_steps_within_15pct |
| 1 | split-f1.0-s0.0-serial-p1 | 81.250% | at_least_90pct_steps_within_15pct |
| 1 | split-f1.0-s0.0-concurrent-p1 | 81.250% | at_least_90pct_steps_within_15pct |
| 1 | split-f1.0-s0.125-concurrent-p0 | 75.000% | at_least_90pct_steps_within_15pct |
| 1 | split-f1.0-s0.125-serial-p0 | 87.500% | at_least_90pct_steps_within_15pct |
| 1 | split-f1.0-s0.125-concurrent-p1 | 87.500% | at_least_90pct_steps_within_15pct |
| 2 | split-f1.0-s0.0-serial-p0 | 71.875% | p95_error_le_20pct, total_error_le_10pct, at_least_90pct_steps_within_15pct |

## Scope

The freeze covers the RTX PRO 6000 Blackwell Max-Q and Threadripper PRO 9945WX with the measured kernels and runtime. Decode covered 49K, 393K, 786K and approximately 1M tokens, with 1, 2, 4, 6, 8 and 12 threads, the frozen combinations of backend, CPU/GPU share and prefetch, and six repeats of 32 steps per configuration. Prefill and index upload used separate frozen matrices.

Within this scope, the simulator can estimate performance and screen candidates. Decode failed overall. Passing the selection-regret criterion in eight groups does not establish correct ordering for every pair. The evaluation leaves 2%–3% speedups, arbitrary cross-request concurrency, FIFO request scheduling, end-to-end TTFT and other hardware unverified. Both training-only relative-cost candidates remain experimental. Any new model requires training-only development and a fresh, unexposed independent evaluation set.

## Archive and resource release

The export contains 13,884 files, approximately 3.80 GB uncompressed. Another 13,774 historical archive entries were checked locally. The 2,166,292,853-byte `evidence.tar.gz` has SHA-256 `1a4583333a9751b557f2fe6119064ff7a36d84488ea4973ee06103af6e51bb4f`. The Mac verified the corresponding archives byte for byte and reran both acceptance calculations with the original frozen predictor. The Torch numerical audit was performed on the server.

All five prefix backups, totaling 37,632,039,343 bytes, passed a fresh SHA check. All five sampling logs were stopped, synchronized and audited line by line. The longest of the 30 v12 allocations lasted 6,303 seconds. The archive retains evidence from the 78-second allocation that failed during model loading.

After backup verification, the run released about 18.46 GB of remote RAM used by prefixes and compressed blocks and stopped the keeper. A final read-only check confirmed that all task processes had exited. A fresh SSH session could no longer see the former RAM directory. Recovery uses the verified local archives. Cleanup required neither a replacement directory nor another job. The half-hour `kimi-profiling` automation was deleted, as recorded in `automation-deletion.json`.

The main evidence files are `local-decode-acceptance.json`, `local-prefill-acceptance.json`, `decode-failures.json`, `local-integrity-audit.json`, `prefix-backup-audit.json` and `resource-cleanup-confirmation.json`. The original server reports are under `evidence/server-v12/`.
