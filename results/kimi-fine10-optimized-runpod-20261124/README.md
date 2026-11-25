# Fine10 optimizations on a rented RunPod machine

Written November 25, 2026 (UTC), **before this run has started**.

The [nebula20 run](../kimi-fine10-optimized-20261124/README.md) of the same cases, job `dc2a7a6e`, has waited in the course queue behind two jobs from another group for more than seven hours. This run measures the same case set on a rented machine the same night. Cases, rounds, timeouts, reading and pre-run prediction are those of the nebula20 README.

## Machine

| | nebula20 | This run |
|---|---|---|
| GPU | RTX PRO 6000, 96 GB | RTX PRO 6000 Blackwell Server Edition, 96 GB |
| CPU | Threadripper PRO 9945WX, 12 cores | EPYC 9554, 2 sockets, 64 cores each |
| CPU access | whole machine | container with a 27.2-CPU quota on a shared host |
| Software | torch 2.14.0+cu132, transformers 5.19.0 | the same versions, in `pip-freeze.txt` |

The model is `moonshotai/Kimi-Linear-48B-A3B-Instruct` at revision `e1df551`, the revision on nebula20. The 512K and 1M prefixes were copied from nebula20, and the job checks their SHA-256.

## One source change

The benchmark pins threads to fixed CPU numbers laid out for nebula20: host CPUs from 0 upward, the CPU team on 6 to 11. On this shared host those numbers include cores that other tenants keep busy. The probe now reads `KIMI_CPU_MAP`, a list that maps each of those 12 numbers to a machine CPU. Unset, it is the identity, so nebula20 runs are unchanged. This run maps the host CPUs to one quiet 8-core CCD and the team to another, both on NUMA node 0, which holds the GPU. The map is in `cpu-map.txt`.

## Limits

- **Other tenants share the host.** The container cannot see their processes. `load-*.txt` records host-wide busy time on the mapped CPUs and on their SMT siblings before, between and after the two lengths.
- **Different CPU.** Absolute times and CPU rates are not comparable with nebula20 tables. Each conclusion comes from comparing cases within this job.

## Result

The first start exited while loading the model: the downloaded model directory lacked nebula20's `capacity_snapshot.json`, the manifest the loader checks. It was copied from nebula20, all 28 file sizes matched it, and the job restarted at 03:38 UTC (`started.txt`). The restarted job exited 0. All 86 tests passed on CUDA, the source and both prefixes passed their SHA-256 checks, and both summaries reproduce byte for byte with `python3 -m analysis.kimi_merge_probe`. The load records show 11 or 12 of the 12 mapped CPUs at 8% busy or less at each of the three points; the 12th was at 38%, 8% and 29%. The pod was deleted at 04:13 UTC after the copy was verified.

**Each optimization against the same path without it**, 12 paired rounds.

| Change | Path | 512K | 1M |
|---|---|---|---|
| Copy team of 4 | staged fine10 GPU-only, 4 host CPUs | -25.95%, 12/12, Faster | -35.73%, 12/12, Faster |
| Copy team of 4 | streamed fine10 GPU-only, 4 host CPUs | -21.11%, 12/12, Faster | -34.22%, 12/12, Faster |
| Batched claims | paced split, 1 host CPU | -3.97%, 11/12, Unclassified | -8.20%, 12/12, Faster |
| Batched claims | paced split, 4 host CPUs | -7.67%, 12/12, Faster | -12.70%, 12/12, Faster |
| Copy team of 4 | paced split, 4 host CPUs | -21.04%, 12/12, Faster | -28.17%, 12/12, Faster |
| Both | paced split, 4 host CPUs | -22.35%, 12/12, Faster | -30.56%, 12/12, Faster |

**Fastest paths**, median of 12 rounds.

| Path | 512K | 1M |
|---|---:|---:|
| Full-history GPU-only | 2,171.8 ms | 3,358.6 ms |
| Full-history split | 2,224.1 ms | 3,208.0 ms |
| Fine10 GPU-only, unchanged, best host size (1 CPU) | 1,685.4 ms | 2,456.9 ms |
| Fine10 GPU-only with a copy team | 1,510.0 ms (2 threads) | 1,998.8 ms (4 threads) |
| Fine10 paced split with both changes | 1,578.8 ms (2 host CPUs) | 2,098.0 ms (4 host CPUs, 2,048-token CPU claims) |

**The fastest split against the fastest GPU-only fine10**: +4.40%, 0/12, Slower at 512K, and +4.62%, 0/12, Slower at 1M.

Synchronized stage profile, ms per MLA layer at 1M:

| Case | `gather` | Attention | MLA |
|---|---:|---:|---:|
| Staged fine10, 1 host CPU | 9.37 | 2.94 | 13.82 |
| Staged fine10, 4 host CPUs | 15.19 | 2.92 | 19.63 |
| Staged fine10, copy team of 4 | 5.33 | 2.99 | 9.85 |
| Full-history GPU-only | | 21.77 | 22.25 |

Median CPU rate in the paced split at 1M, tokens per ms of CPU partition: 1,540 unchanged on 4 host CPUs and 3,287 with batched claims; 1,091 and 2,388 on 1 host CPU. Full-history split on the same team: 5,855.

The copy team changes no bits: every fine10 GPU-only case is bit-equal to the unchanged staged path. The split cases differ from it by 1.27% to 1.82% relative L2 at 512K and 2.14% to 2.63% at 1M, with 15 or 16 of 16 top-1 matches, as in earlier runs.

## Reading

- **Both changes work.** The copy team is Faster at every pairing, and batched claims are Faster at both lengths on 4 host CPUs and at 1M on 1. Batched claims more than doubled the CPU's rate, so that part of the diagnosis holds.
- **The copy team removed the reason the split helped fine10.** The fastest split is about 4.5% slower than the fastest GPU-only fine10 at both lengths, in every round. The prediction of an 8% to 16% gain is refuted on this machine. With the copy at 5.3 ms per layer at 1M, the GPU side has too little left for the CPU to take.
- **The staged `gather` missed its predicted range.** It fell to 5.33 ms with four copy threads, above the predicted 2.5 to 4 ms and below the 6 ms that would refute the diagnosis. The unchanged copy was also slower here: 15.19 ms on 4 host CPUs and 9.37 ms on 1, against about 9.2 ms on 4 and 6 host CPUs on nebula20.
- **This machine favors the split less than nebula20.** The full-history split is +2.21% (4/12, Slower) at 512K and -4.51% (12/12, Faster) at 1M here, against -10.33% and -14.00% on idle nebula20. The unchanged fine10 split against unchanged staged fine10 on 4 host CPUs is a Tie at 512K and -2.59% (7/12) at 1M. Whether the optimized split loses on nebula20 too is for job `dc2a7a6e` to show.

*Update, November 25, 2026:* [job `dc2a7a6e`](../kimi-fine10-optimized-20261124/README.md) answered the last question. On idle `nebula20` the optimized split was 9.05% (12/12) and 11.01% (11/12) faster than the fastest optimized GPU-only fine10, so the loss here comes from this machine's slower CPU team.
