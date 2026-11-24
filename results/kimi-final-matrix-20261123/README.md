# Final same-job timing matrix

Written November 23, 2026, **before this run has started**.

Fine10 timing moved by about 20% between jobs. The same fine10 paced split took 2,434.5 ms at 1M in the [host-core baseline](../kimi-host-baseline-20261123/README.md) and 2,026.5 ms in the [fine10 host-size run](../kimi-fine10-hosts-20261123/README.md). In the second job, fine10 GPU-only on one host CPU took 2,086.0 ms, so the split no longer clearly beat fine10 alone. A read-only check during these runs showed another user's CPU job on the same server using about 3.3 cores, so CPU-side timing was not isolated.

Comparisons across jobs therefore cannot decide the ranking. **This run places every candidate in the same shuffled rounds.**

## Cases

One warm-up, 12 randomized timed rounds and two instrumented rounds at 512K and 1M.

| Path | Host CPUs | GPU tiles | Cases |
|---|---|---|---:|
| Full-history GPU-only | 4, 6, 12, 24 | 16K, plus 32K at 6 and 24 | 6 |
| Full-history split | 4, 6, plus a team on CPUs 6-11 | 32K | 2 |
| Fine10 GPU-only | 1, 2, 4, 6 | 32K and 16K | 8 |
| Fine10 two-ended split | 1, 2, 4, 6, plus the team | 4K | 4 |
| Fine10 paced split | 1, 2, 4, 6, plus the team | 16K | 4 |

## Reading

Within this job, take the fastest median in each family.

1. **Exact split.** Fastest full-history split against fastest full-history GPU-only.
2. **Retrieval.** Fastest fine10 GPU-only against fastest full-history GPU-only.
3. **Combination.** Fastest fine10 split against fastest fine10 GPU-only. This decides whether the split adds speed on top of retrieval.

All comparisons use the project gates over 12 paired rounds. **These figures replace the earlier headline numbers.** Picking the fastest of several cases favors each family, so a small margin between families should be read as a tie. The prefixes are reused, so this run is not held out, and other users' CPU work cannot be excluded.

## Result

Course-queue task `a71d3a4a-150c-48f1-a224-96070c9f0df7` exited 0. All 24 cases completed 12 timed rounds at both lengths, the fetched files passed their checksums, and both summaries were reproduced from the raw logs.

### Fastest case in each family

| Family | 512K case | 512K | 1M case | 1M |
|---|---|---:|---|---:|
| Full-history GPU-only | 16K tile, 24 host | 1,927.7 ms | 32K tile, 24 host | 3,155.6 ms |
| Full-history split | 6 host | 1,847.1 ms | 6 host | 2,795.4 ms |
| Fine10 GPU-only | 16K tile, 4 host | 1,825.6 ms | 32K tile, 4 host | 2,816.9 ms |
| Fine10 two-ended split | 6 host | 1,671.3 ms | 4 host | 2,472.1 ms |
| Fine10 paced split | 4 host | 1,666.0 ms | 4 host | 2,419.2 ms |

### Pre-registered comparisons

| Comparison | 512K | 1M |
|---|---|---|
| 1. Exact split vs full-history GPU-only | -4.33%, 11/12, Unclassified | **-11.46%, 12/12, Faster** |
| 2. Fine10 GPU-only vs full-history GPU-only | -5.77%, 9/12, Unclassified | **-10.37%, 12/12, Faster** |
| 3. Fine10 paced split vs fine10 GPU-only | -8.31%, 11/12, Unclassified | **-16.51%, 12/12, Faster** |

Two further comparisons:

| Comparison | 512K | 1M |
|---|---|---|
| Fine10 paced split vs full-history GPU-only | **-13.63%, 12/12, Faster** | **-23.08%, 12/12, Faster** |
| Fine10 GPU-only vs exact split | -1.38%, 7/12, Unclassified | +0.78%, 5/12, Tie |

- **The exact split and fine10 alone are about equally fast.** The exact split does not use a retrieval approximation.
- **The split adds speed on top of fine10.** At 1M it won every round. At 512K it won 11 of 12.
- **Logits.** Against the 32K-tile GPU-only path, the exact split was 2.00% and 1.56% away at 512K and 1M, with top-1 agreement on 16 of 16 steps. The fine10 paths were 4.20% to 4.44% and 7.82% to 8.31% away, with top-1 agreement on 15 or 16 steps at 512K and 16 at 1M.

### Stability

Fine10 timing still moved between jobs. Three jobs ran fine10 GPU-only at the same 16K tile and six host CPUs. They selected the same 11,752,888 tokens at 1M, transferred the same bytes and produced the same logit hash, but took 2,874.7, 2,372.1 and 2,960.4 ms. The cause was not identified. Another user's CPU job was visible during this period, but it was not shown to be responsible.

At equal host size, the paced split beat fine10 GPU-only in all three jobs, in 12 of 12 rounds each time: by 6.37%, 12.59% and 9.05% at 512K, and by 15.38%, 14.12% and 17.78% at 1M. In the [fine10 host-size run](../kimi-fine10-hosts-20261123/README.md), fine10 GPU-only on one host CPU was unusually fast at 1M and the split did not clearly beat it. The same one-host case took 3,169.8 ms here. The best host size for fine10 is therefore not stable across jobs.
