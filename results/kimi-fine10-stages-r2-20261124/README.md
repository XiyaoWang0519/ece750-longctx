# Fine10 stage timing, repeat

Written November 24, 2026, **before this run has started**.

The [first stage run](../kimi-fine10-stages-20261124/README.md) measured fine10 GPU-only at 1,955.8 ms at 1M. The same case took 2,833.1 ms in the [final matrix](../kimi-final-matrix-20261123/README.md), with the same selected tokens and the same logit hash. Across four jobs, the fine10 path was preempted 5,130 to 9,390 times per trajectory in the three earlier jobs and 68 times in the stage run. The server's load average was 0.00 when the stage run was submitted.

**This run repeats the stage run to check that its fine10 timing was not a one-off.**

## Changes

The benchmark source, cases and arguments are identical to the first stage run. The job script also records the load average and the busiest processes before the 512K probe, between the probes and after the 1M probe.

A read-only check at 19:28 UTC, before submission, showed a load average of 0.00, no process above 0.1% CPU and an empty GPU queue.

## Reading

1. **Repeat.** Compare each case's median with the first stage run. The fine10 timing repeats if every fine10 case is within 5% of its first-run median at both lengths.
2. **Load.** Report the recorded load averages and the involuntary context switches of the fine10 GPU-only path.
3. **Same-job comparisons.** Report the same paired comparisons as the first stage run.

## Pre-run prediction

With the server idle, every case is predicted to be within 5% of the first stage run, and the fine10 GPU-only path is predicted to see fewer than 500 involuntary context switches per trajectory.

## Result

Course-queue task `81ff0768-059b-46e6-a174-23759623633c` exited 0. All 12 cases completed at both lengths, and both summaries were reproduced from the raw logs.

**The stage run repeated. Every case was within 1% of its first-run median**, from -0.63% to -0.01% at 512K and from -0.96% to +0.02% at 1M.

| Case | 512K, first | 512K, repeat | 1M, first | 1M, repeat |
|---|---:|---:|---:|---:|
| Fastest full-history GPU-only | 1,732.2 ms | 1,726.2 ms | 2,908.8 ms | 2,908.6 ms |
| Full-history split, 6 host | 1,556.6 ms | 1,554.0 ms | 2,499.0 ms | 2,492.6 ms |
| Fastest fine10 GPU-only, staged gather | 1,220.9 ms | 1,217.7 ms | 1,955.8 ms | 1,937.0 ms |
| Fastest fine10 GPU-only, streamed runs | 1,152.1 ms | 1,148.7 ms | 1,823.8 ms | 1,813.2 ms |
| Fastest fine10 paced split | 1,101.1 ms | 1,098.5 ms | 1,687.3 ms | 1,671.2 ms |

| Comparison, repeat | 512K | 1M |
|---|---|---|
| Streamed vs fastest staged fine10 | -5.74%, 12/12, Faster | -6.25%, 12/12, Faster |
| Paced split vs fastest staged fine10 | -9.78%, 12/12, Faster | -13.80%, 12/12, Faster |
| Paced split vs fastest streamed fine10 | -4.23%, 12/12, Faster | -7.95%, 12/12, Faster |
| Full-history split vs fastest full GPU-only | -10.06%, 12/12, Faster | -14.32%, 12/12, Faster |
| Fastest staged fine10 vs fastest full GPU-only | -29.43%, 12/12, Faster | -33.41%, 12/12, Faster |

- **Stages repeated.** At 1M the synchronized spans were 0.94 ms for scoring, 9.15 ms for the staging copy and 2.46 ms for attention, against 0.95, 9.16 and 2.48 ms in the first run.
- **Load.** The load average was 0.22 before the 512K probe. It was 2.06 and 2.85 at the two later records, which include this job's own threads. No other user's process used more than 1.2% of a CPU at any record.
- **Preemption.** The fine10 GPU-only path saw 22 to 78 involuntary context switches per trajectory, against 5,130 to 9,390 in the three November 23 jobs.
- **Both predictions held.**
