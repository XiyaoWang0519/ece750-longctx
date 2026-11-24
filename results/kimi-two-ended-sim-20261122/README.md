# Two-ended CPU/GPU decode simulator

Run November 22, 2026 on the local CPU. **These are predictions. The two-ended scheduler has not run on the course GPU.** The scope is Kimi Linear 48B in BF16, batch one, six CPU threads, full-history retrieval, 32,768-token GPU blocks and 16 teacher-forced decode steps after the prefix is ready.

## Update from the measured fixed-share run

The [fair-split GPU run](../kimi-fair-split-512k-r2-20261121/result/measure.jsonl) finished after this sweep and **does not support the central predictions below**. At 512K, GPU-only decode took 1,769 ms. Fixed CPU shares of 12.5%, 25% and 50% took 2,465, 3,946 and 6,919 ms, and each was slower in all six paired rounds. The 25% and 50% points predict the 12.5% point within 0.23%, so the balance law held. They imply about 4.9 CPU tokens/us and 3.7 to 4.6 ms of fixed overhead per layer, compared with the 0.52 ms assumed here. With those inputs, two-ended decode at 512K is predicted to be 17% to 22% slower than GPU-only. It needs fixed overhead below about 0.9 to 1.05 ms per layer to break even, and removing the overhead entirely would leave a 5.7% to 6.6% gain. The GPU-only anchors below also predate the double-buffered transfer path used in that run.

## How it works

The simulator replays each MLA layer in virtual time with the production `TwoEndedClaims` object. The CPU claims tiles from the front. The GPU claims tiles from the back, with at most two tiles in flight. The ends meet where

`CPU compute time = KV transfer time + GPU compute time`.

| Input | Source | Status |
|---|---|---|
| GPU-only decode time at six lengths | Archived `absorbed-full` runs | Measured. The repaired 0% path matched this path bit for bit |
| Fixed model time, 564 ms per 16 steps | Linear fit to those runs | Fitted |
| CPU rate, 4.9 to 5.9 tokens/us | Rising branch of archived fixed-share curves | Measured on the older CPU kernel |
| Fixed overhead, 0.52 ms per layer | Median query transfer and merge spans at 128K | Measured on the older path with four threads |

The archived curves follow `T(s) = A + max(Bg(1-s), Bc s)`. Leaving out one CPU share at a time, the fit predicted 214 held-out paths with a median error of 0.99% and a 95th-percentile error of 4.24%. Nine paths exceeded 5%, and the largest errors (19% to 29%) were at 64K and 128K with two or four threads. This supports the shape of the balance law on the older code. It does not validate the two-ended runtime.

## Predictions

| Context | Balance share | Time vs GPU-only |
|---|---:|---:|
| 32K | 0.0% | +8.8% |
| 64K | 0.0% | +7.5% |
| 128K | 7.8% | +2.8% |
| 256K | 12.1% | -2.9% |
| 512K | 12.5% | -6.5% |
| 1M | 13.1% | -9.6% |

With the central inputs, two-ended decode becomes faster from about 197K tokens. At the shortest lengths the first two GPU tiles cover the whole history, so the CPU receives no work and the fixed overhead is pure cost. [Figure by length](by-length.pdf) · [Table](run/by-length.csv)

The new CPU kernel and overhead are unmeasured, so the sweep varies CPU speed from 0.5x to 2x and overhead from 0.25 to 4 ms per layer. The two-ended path is faster in 16 of 25 scenarios at 512K and 22 of 25 at 1M. These counts describe a grid and are not probabilities. The break-even length moves from about 82K to beyond the tested range across those scenarios. [Sensitivity figure](sensitivity.pdf) · [Table](run/sensitivity.csv) · [Break-even lengths](run/break-even.csv)

## Limits

- Fine10 is out of scope because the archive does not separate block selection from selected-block transfer and compute.
- Every MLA layer is assumed to have the same rates.
- Memory-bandwidth contention, synchronization cost and CPU cache effects are only represented through the scenario ranges. [CPU tile results](run/cpu-tile-granularity.csv) isolate claim granularity at one fixed rate.
- Rates describe the original RTX PRO 6000 and Threadripper PRO 9945WX workstation. A different server needs new inputs.
- The GPU run in the [protocol](../kimi-two-ended-512k-20261122/PROTOCOL.md) is required before reporting a measured speedup.

## Reproduction

From the repository root, with Python 3.11 or newer, NumPy and Matplotlib:

```sh
python3 -m analysis.kimi_two_ended_simulator calibrate \
  --paths results/kimi-config-sweep-20261118/run/paths.csv \
  --trace results/kimi-concurrent-20261104/calibration-r1/calibrate.jsonl \
  --output /tmp/two-ended-model.json
python3 -m analysis.kimi_two_ended_simulator sweep \
  --model /tmp/two-ended-model.json --output /tmp/two-ended-run
python3 -m analysis.kimi_two_ended_simulator predict \
  --model results/kimi-two-ended-sim-20261122/model.json \
  --context 524288 --cpu-speed 1 --overhead-ms 0.52
```
