# Simulator profiling results (2026-11-03)

> **Label: OUT OF SCOPE, do not put in the report.** Simulator side track (phase 9). It was a planning tool, and its speed predictions were replaced by direct same-job measurements. Kept for history and for `make simulator`. See the [documentation map](../../README.md) for labels.

On the same course server, profiling covered the fixed Kimi BF16/FP32 implementation, synthetic KV histories up to 128K, and teacher-forced decode on the real model at 8K. The archive contains **61,950 formal timings, 90 independent stage timelines and 10 CPU/CUDA traces**. All jobs completed and the keeper was released after archival. This stage left defaults unchanged and ended without a 1M run, commit or push.

Independent-process repeats found instability in several components, particularly concurrent paths. The measurements need their runtime context and uncertainty to support a simulator. This round completed the bounded profiling protocol without fitting a new simulator or tuning on the holdout.

## Measurements added in this round

| Data | Actually completed |
|---|---|
| Basic matrix | 26 configuration × 2 independent processes; same input, different random measurement order |
| No configuration found | 5 kinds of length/thread/ratio combination, another input seed; reserved for future simulator acceptance |
| Weight permanent residence | 8 configuration × 3 independent processes, real 48B weight permanently resident on the GPU, paired with standalone |
| Real model | 8K reference prefill per round; full/fine 10 selector × 5 CPU share, 30 times per path; 3 independent processes, a total of 900 token timing. |
| Basic sub-items | gather, BF16→FP32, CPU/GPU attention, KV H2D/D2H, Q D2H, partial H2D, launch, sync |
| Fixed installments | Q absorption, value projection, GPU merge, each with 100 samples |
| Timeline | 84 groups packed serial/concurrent stage windows, 6 groups actual adapter nested windows; separated from the official timer |
| Trace | 7 components trace, 3 real model trace; confirm there is actual CUDA kernel/copy activity |

Base history 4K/16K/64K/128K, block 128/4096, ratio 10%/100%, mainly 4 threads and includes 1/12 thread comparison. CPU share is 0/0.1/0.25/0.5/1. Includes hot cache, CPU/GPU each 256MiB eviction attempts, and entry thread affinity comparison. Random interleaving paths for each round, each item 5 warmup +30 original samples, saving actual order, context switches and minor faults; GPU temperature/frequency/power consumption/utilization rate/VRAM are also in CSV.

All official timing uses synchronized wall clocks; profiling windows and trace overheads are not mixed in with them. Cache eviction is not a cold cache verification of hardware, and the entry thread pin is not fully isolated from all OpenMP internal threads; thread mask is recorded.

## Independent retest of the earlier 8.49% error

The p50 relative difference between base-a and base-b with the same configuration is relatively large (denominator base-a):

| Path | Comparison points | Difference ≤10% | Relative median difference | Maximum relative difference |
|---|---:|---:|---:|---:|
| Actual serial adapter | 130 | 58 | 11.42% | 34.44% |
| Packed serial | 130 | 92 | 5.89% | 33.22% |
| Packed concurrent | 130 | 72 | 9.20% | 494.46% |

This is cross-process repeatability, not simulator prediction error. The 8.49% previously was interpolation holdout within the same sweep, which was much weaker in verification conditions. Accuracy under the new runtime state needs its own test. The outlier points and complete original samples were not deleted; there was no relaxation of the reproducibility observation threshold before the run by 10%.

When the real weight is constant, the ratio of the actual adapter in the first round to the average of two standalone p50s is 0.906–1.268, the median is 1.054; the median in packed serial is 0.996, the median in packed concurrent is 0.997 but the range is 0.490–1.622. Conditional data is required because a unified "weight constant penalty coefficient" does not fit these ranges; these ratios also have running fluctuations, and are not pure causal effects of the actual consumption.

## Measured data layout and fixed costs

128K history, 10% withdrawal, 128-token block example includes 13,108 selected tokens, 93 consecutive intervals. The actual adapter for the first round of hot measurement: CPU share0 is about 30.005ms, share1 is about 15.084ms; this indicates that the simulator must input the distribution of the number/length of consecutive intervals, not only the number of selected tokens. The result is the cost of the existing one-run implementation, and cannot be extrapolated to the packaged or fused implementation.

Independent fixed-shape segments, 4 threads, host wall to CUDA completion:

| Subdivision | p50 | p95 |
|---|---:|---:|
| Q absorption | 0.02252ms | 0.02520ms |
| value projection | 0.02274ms | 0.02505ms |
| GPU merge | 0.09974ms | 0.10376ms |

These numbers include existing PyTorch calls/necessary casts, which cannot be considered as raw GPU hardware latency. The 6 groups of instrumented replay outputs of the actual adapter are consistent with the uninstrumented reference bit by bit; their nested intervals cannot be added together.

## Three 8K whole-model runs: timing stability and numerical agreement

Common 8192-token input, after restoring the same prefix, a fixed teacher token is timed. The restore does not time, the selector, the current KV append, and all model layers and CUDA complete the timing. Each path is timed 30 times per round, with random interleaving in order.

| Selector / CPU share | Main wheel p50 | Independent control p50 | Independent v2 p50 |
|---|---:|---:|---:|
| fine10 / 0 | 52.059ms | 52.797ms | 53.318ms |
| fine10 / 0.1 | 55.747ms | 55.917ms | 56.230ms |
| fine10 / 0.25 | 55.874ms | 56.703ms | 56.537ms |
| fine10 / 0.5 | 53.194ms | 53.726ms | 53.927ms |
| fine10 / 1 | 51.731ms | 52.992ms | 52.788ms |
| full / 0 | 58.902ms | 59.471ms | 59.733ms |
| full / 0.1 | 61.747ms | 62.848ms | 63.322ms |
| full / 0.25 | 65.456ms | 66.703ms | 66.825ms |
| full / 0.5 | 69.498ms | 71.478ms | 71.319ms |
| full / 1 | 72.534ms | 75.220ms | 74.382ms |

In the same input of three rounds, all paths are relative to the main round p50 and the change does not exceed 3.71%; the two ends of fine10 are close, so it cannot be selected based on the difference less than the fluctuation. This is fixed token/cache replication, not free generation of throughput or answer quality. full also retains selector, only fraction=1, cannot be directly equivalent to the simplest full baseline with the selector removed.

In each fine10 layer, 769/8193 tokens were actually selected, and the cost cannot be directly calculated by 10%. v2 saved 10 paths × 7 layers of actual block IDs after the official timing ended; the original input IDs/hash, layer partition/logical payload and complete logits tensor were all saved, and the audit was independent and passed.

**Numerical checks.** All 10 sets of logits matched bit for bit between the main run and v2. Against the main run, the additional control had a maximum relative L2 difference of 4.523% and a maximum absolute logit difference of 1.1875. Top-1 predictions and input hashes matched. The cause remains unresolved. These observations establish neither bitwise replay of the internal state nor answer quality. `model-numeric-audit.json` and the logits files retain the differences.

The environment log shows that KDA uses the installed FLA path, but `causal_conv1d` short convolution uses PyTorch reference fallback. This round did not change the kernel in the middle. The simulator must bind to this actual software implementation; if installing optimizes short convolution or modifies the attention implementation, new calibration is required.

## Data access and reproduction

Root directory: `results/kimi-simulator-profile-20261103/`.

- `audit.json`: Completeness, source hash, statistical replication, cross-process replication, permanent control, model/selection block information.
- `calibration-table.csv`: 2,025 row components/path summaries, marking `repeat_p50_within10pct`, `repeat_p50_unstable`, and retained holdouts; are measurement tables, not parameter estimates.
- `run-r1/`: Two-round baseline, holdout, first-round resident/real model, raw samples/trace/environment/telemetry.
- `resident-repeat/` and `resident-repeat-v2/`: Two additional independent constant-stay control trials; v2 also includes actual block re-playback selection.
- `fixed-stages/`: Fixed projection/merge cost and actual adapter phase diagnosis.
- `model-numeric-audit.json`: The cross-run numerical differences from independently re-calculating the tensor saved.
- `resource-release.json`: All tasks COMPLETE, no active experiment process, keeper release record.

```bash
python3 analysis/audit_kimi_sim_profile.py results/kimi-simulator-profile-20261103/run-r1 --output /tmp/sim-profile-audit.json
python3 analysis/export_kimi_sim_profile.py results/kimi-simulator-profile-20261103 --output /tmp/sim-profile-table.csv
python3 analysis/check_kimi_sim_logits.py results/kimi-simulator-profile-20261103 --output /tmp/sim-profile-numeric.json
```

The last line requires torch. The command is rejected because it overwrites existing outputs. Fields and timing boundaries are see `docs/3-out-of-scope/simulator/kimi-simulator-profile-data-20261103.md`, and the default matrix/resource limit is see `docs/3-out-of-scope/simulator/kimi-simulator-profile-protocol-20261103.md`.

The revoke request of original resident-repeat did not actually stop execution; it was retained as an additional control, without deleting its numerical differences or performance samples. All tasks are executed in order by the course queue, without running performance tasks simultaneously. 88 server Kimi tests passed completely; the CPU/GPU and adapter correctness checks for each case were passed before performance measurement.

## Implications for the simulator

Now you can start building a layered simulator with uncertainty based on explicit host/shape/layout/software conditions; holdout retains the acceptance test. First constrain to the current measurement range, simulate the serial adapter, packed experiments and complete models separately, input the actual run structure, thread/cache status, partition and dependencies. This round leaves 1M accuracy, portability to other hardware, rare tail latency, concurrent performance prediction, and hardware PCIe/DRAM counters open. Coverage completion and the reliability of the performance model are two independent conclusions.
