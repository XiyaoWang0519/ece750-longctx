# Simulator (phases 9 and 10): IN REPORT, methodology

**Put this in the report as methodology, not as speed results.** We built the simulator so we could choose CPU/GPU splits from archived timings instead of spending scarce GPU queue time. It shaped the final method in four ways:

1. **It found the split-path bottleneck.** An offline sweep of archived traces, with no new GPU jobs, showed the `split` path losing to the plain GPU backends in all 84 primary cells, by 1.12× to 8.15×. That pointed at the split code rather than the idea of splitting. The range-based repair then cut 512K decode from 10.03 s to 3.23 s. [Sweep](../../../results/kimi-config-sweep-20261118/README.md) · [Repair](../../../results/kimi-full-history-range-20261118/README.md)
2. **It located the cost.** In the slow-step diagnosis, three CPU bookkeeping operations (generating, deduplicating and sorting token positions) made up 730.8 of the 733.9 ms extra (99.6%). Attention itself was not the cost. [Diagnosis](kimi-simulator-experiment-20261117.md)
3. **It set the target for two-ended decode.** The two-ended model showed that a balanced split could only win if the fixed cost per layer stayed small. That is why the next GPU run measured the overhead and why the non-blocking merge was built. [Two-ended simulator](../../../results/kimi-two-ended-sim-20261122/README.md)
4. **It shaped how we measure.** It showed that running the profiler leaves later timings about 17% to 20% slower, so clean timing was separated from profiling. It also showed that 2% to 3% gains are below what a predictor can resolve, which is why the final numbers time every path in the same job.

**Do not report its speed predictions as results.** The −6.5% (512K) and −9.6% (1M) two-ended predictions and the 17% to 22% expected slowdown are superseded. Quote only the numbers in the [evidence map](../evidence-map.md#simulator-methodology).

## Records, in reading order

Protocols were written before the run they describe.

| Step | Protocol | Result |
|---|---|---|
| Profiling | [kimi-simulator-profile-protocol-20261103.md](kimi-simulator-profile-protocol-20261103.md), [data format](kimi-simulator-profile-data-20261103.md) | [kimi-simulator-profile-20261103.md](kimi-simulator-profile-20261103.md) |
| First validation | [kimi-simulator-proof-protocol-20261103.md](kimi-simulator-proof-protocol-20261103.md) | [kimi-simulator-proof-20261103.md](kimi-simulator-proof-20261103.md) |
| Whole-model concurrency | [kimi-concurrent-protocol-20261104.md](kimi-concurrent-protocol-20261104.md) | [kimi-concurrent-20261104.md](kimi-concurrent-20261104.md) |
| Expanded v5 evaluation and slow-step diagnosis | [kimi-expanded-profile-20261104.md](kimi-expanded-profile-20261104.md) | [kimi-simulator-experiment-20261117.md](kimi-simulator-experiment-20261117.md) |
| Relative predictor | | [kimi-delta-simulator.md](kimi-delta-simulator.md) |

The phase 10 runs that used the simulator (config sweep, range repair, two-ended predictions) live under `results/` and are listed in the [experiment index](../../2-context/experiments.md#split-repair-phase-10).

**Tool guide.** [kimi-workload-simulator.md](kimi-workload-simulator.md) explains the runnable simulator that `make simulator` packages.
