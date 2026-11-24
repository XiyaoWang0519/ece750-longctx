# Simulator (phase 9): OUT OF SCOPE

**Not in the report's results.** The simulator was built to predict which CPU/GPU split would help before spending GPU time. Its v5 evaluation failed on 8 of 792 configurations, it could not resolve 2% to 3% gains, and its fixed-share prediction was not supported by measurement. The final claims come from direct same-job timing instead.

Read in this order. Protocols were written before the run they describe.

| Step | Protocol | Result |
|---|---|---|
| Profiling | [kimi-simulator-profile-protocol-20261103.md](kimi-simulator-profile-protocol-20261103.md), [data format](kimi-simulator-profile-data-20261103.md) | [kimi-simulator-profile-20261103.md](kimi-simulator-profile-20261103.md) |
| First validation | [kimi-simulator-proof-protocol-20261103.md](kimi-simulator-proof-protocol-20261103.md) | [kimi-simulator-proof-20261103.md](kimi-simulator-proof-20261103.md) |
| Whole-model concurrency | [kimi-concurrent-protocol-20261104.md](kimi-concurrent-protocol-20261104.md) | [kimi-concurrent-20261104.md](kimi-concurrent-20261104.md) |
| Expanded v5 evaluation | [kimi-expanded-profile-20261104.md](kimi-expanded-profile-20261104.md) | [kimi-simulator-experiment-20261117.md](kimi-simulator-experiment-20261117.md) |
| Relative predictor | | [kimi-delta-simulator.md](kimi-delta-simulator.md) |

**Tool guide.** [kimi-workload-simulator.md](kimi-workload-simulator.md) explains the runnable simulator that `make simulator` packages.
