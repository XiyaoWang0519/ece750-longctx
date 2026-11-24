# Final same-job timing matrix, repeat on an idle server

Written November 24, 2026, **before this run has started**.

The [final matrix](../kimi-final-matrix-20261123/README.md) ran while another user's CPU job was visible on the server. In the [stage run](../kimi-fine10-stages-20261124/README.md), on an idle server, the same fine10 GPU-only case took 1,955.8 ms at 1M instead of 2,833.1 ms, with the same selected tokens and logit hash. The fine10 path was preempted 9,390 times per trajectory in the final matrix and 68 times in the stage run.

**This run repeats all 24 cases of the final matrix while the server is idle.** A read-only check at 19:28 UTC showed a load average of 0.00, no process above 0.1% CPU and an empty GPU queue. This job is queued behind our own [stage repeat](../kimi-fine10-stages-r2-20261124/README.md), and the two do not overlap.

## Changes

The case set and arguments are those of the final matrix: one warm-up, 12 randomized timed rounds and two profile rounds at 512K and 1M. The source is the stage run's, which adds stage hooks that are inactive in timed rounds. The job script records the load average and the busiest processes before, between and after the two probes.

## Reading

The reading is the final matrix's: take the fastest median in each family and apply the project gates over 12 paired rounds.

1. **Exact split.** Fastest full-history split against fastest full-history GPU-only.
2. **Retrieval.** Fastest fine10 GPU-only against fastest full-history GPU-only.
3. **Combination.** Fastest fine10 split against fastest fine10 GPU-only.

Then compare each family's time with the first final matrix, and report the recorded load and each path's involuntary context switches. Whether these figures replace the report's headline numbers is decided after the run.

## Pre-run prediction

If the server stays idle:

- **Fine10 GPU-only** is 28% to 35% faster than full-history GPU-only at both lengths, not 5.77% and 10.37%.
- **The exact split** is 9% to 15% faster than full-history GPU-only.
- **Fine10 with the paced split** is 8% to 15% faster than fine10 GPU-only, and wins every round.
- **The two gains are less than additive** at both lengths.

## Result

Course-queue task `82f62bc9-cec1-4d99-9506-6c3f95f0cdcc` exited 0. All 82 tests passed on CUDA. All 24 cases completed 12 timed rounds at both lengths, and both summaries were reproduced from the raw logs.

### Fastest case in each family

| Family | 512K case | 512K | First matrix | 1M case | 1M | First matrix |
|---|---|---:|---:|---|---:|---:|
| Full-history GPU-only | 16K tile, 6 host | 1,737.1 ms | 1,927.7 ms | 32K tile, 6 host | 2,910.0 ms | 3,155.6 ms |
| Full-history split | 4 host | 1,559.8 ms | 1,847.1 ms | 4 host | 2,503.6 ms | 2,795.4 ms |
| Fine10 GPU-only | 16K tile, 1 host | 1,169.5 ms | 1,825.6 ms | 16K tile, 1 host | 1,783.7 ms | 2,816.9 ms |
| Fine10 two-ended split | 1 host | 1,136.3 ms | 1,671.3 ms | 1 host | 1,649.9 ms | 2,472.1 ms |
| Fine10 paced split | 1 host | 1,075.4 ms | 1,666.0 ms | 1 host | 1,582.6 ms | 2,419.2 ms |

### Pre-registered comparisons

| Comparison | 512K | First matrix | 1M | First matrix |
|---|---|---|---|---|
| 1. Exact split vs full-history GPU-only | **-10.33%, 12/12, Faster** | -4.33%, 11/12 | **-14.00%, 12/12, Faster** | -11.46%, 12/12 |
| 2. Fine10 GPU-only vs full-history GPU-only | **-32.67%, 12/12, Faster** | -5.77%, 9/12 | **-38.71%, 12/12, Faster** | -10.37%, 12/12 |
| 3. Fine10 paced split vs fine10 GPU-only | **-7.98%, 12/12, Faster** | -8.31%, 11/12 | -11.29%, 11/12, Unclassified | -16.51%, 12/12 |

| Further comparison | 512K | 1M |
|---|---|---|
| Fine10 paced split vs full-history GPU-only | **-38.07%, 12/12, Faster** | **-45.64%, 12/12, Faster** |
| Fine10 two-ended split vs full-history GPU-only | **-34.63%, 12/12, Faster** | **-43.31%, 12/12, Faster** |
| Fine10 two-ended split vs fine10 GPU-only | -2.74%, 10/12, Unclassified | **-7.47%, 12/12, Faster** |
| Fine10 GPU-only vs exact split | **-24.98%, 12/12, Faster** | **-28.74%, 12/12, Faster** |

Logit distances match the first matrix: 1.73% and 1.92% for the exact split, and 4.28% to 4.44% and 7.91% to 8.19% for the fine10 paths.

## Reading

- **Every path was faster than in the first matrix.** Full-history GPU-only was 8% to 12% faster, and the fine10 paths were 30% to 46% faster.
- **Fine10 alone is now far ahead of the exact split.** In the first matrix the two were about equal.
- **Fine10 was fastest on one host CPU.** In the first matrix the fastest host size was four. Its four- and six-host cases saw 921 to 9,390 involuntary context switches per trajectory there, and 23 to 75 here.
- **The two gains are less than additive.** At 1M fine10 saved 1,126 ms, the exact split saved 406 ms, and the combination saved 1,328 ms. At 512K the figures are 568, 177 and 662 ms.
- **The split still adds speed on fine10.** The paced split lost one round at 1M, where its one-host case ranged over 205 ms between rounds while most 1M cases ranged over less than 30 ms.
- **512K timing was noisier than 1M.** Most 512K cases ranged over 80 to 170 ms between rounds. The stage runs earlier the same day did not show this.
- **Load.** The load average was 2.44, 1.56 and 2.73 at the three records. These include this job's own threads and the tail of our preceding job. No other user's process used more than 1.1% of a CPU at any record.

### Predictions

| Prediction | Outcome |
|---|---|
| Fine10 GPU-only 28% to 35% faster than full history | Held at 512K (-32.67%). Wrong at 1M (-38.71%), because one host CPU was faster than the stage runs' four. |
| Exact split 9% to 15% faster | Held: -10.33% and -14.00%. |
| Paced split 8% to 15% faster than fine10 GPU-only, winning every round | Wrong. -7.98% at 512K, and 11 of 12 rounds at 1M. |
| Gains less than additive | Held at both lengths. |
