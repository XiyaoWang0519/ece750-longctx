# Kimi full-history CPU/GPU preparation repair

Full history is represented by two contiguous ranges. The 0% CPU path calls the existing GPU attention code with the requested block size. The mixed path uses the same per-block attention computation while reading its ranges directly. The sparse path retains validation of the selected position list and performs one partition check. Prefetch supplies cached slices to both GPU paths. See the [benchmark protocol](PROTOCOL.md).

## Local evidence

- 163 tests passed and five CUDA tests were skipped in the local full suite. The new regression test verifies that position lists are skipped and that the outputs, trace callbacks and token counts still agree. [Test log](local-tests.txt) · [Validation snapshot](local-validation.json)
- A single-thread preparation probe reproduced the original and repaired ranges for every step from 524,289 through 524,304 tokens. At 0% CPU, median preparation time moved from 22.07 ms to 0.0029 ms per layer on the local Mac. The measured region is limited to generating and organizing positions. [Figure](local-preparation.pdf) · [Raw repeats and environment](local-prep.json) · [Reproduction script](local-prep.py)
- The original simulator still replays its sealed example. Its model costs were fitted to the released implementation and do not estimate the repaired runtime. [Original configuration sweep](../kimi-config-sweep-20261118/README.md)

## Course GPU evidence

The submitted comparison reuses the byte-identical 512K prefix and alternates nine configurations on one GPU. Preparation, per-block arithmetic, block size and CPU share have separate paired contrasts. The source manifest includes the original split file under `legacy_split.py`, recoverable with `git show ac0eeaf:kvoffload/kimi_split.py`. The [runner](run-course.sh), [benchmark source](../../bench/kimi_full_range_compare.py) and [submission receipt](submission.txt) document the setup.

The original task completed successfully at 23:59 Toronto time on November 18. All 25 CUDA tests passed. The benchmark produced 9 configurations × 6 measured rounds × 16 steps, or 864 measured steps, plus one warm-up round. The scope is teacher-forced decode after the prefix is ready. Transfer and calculation are included. Prefill and prefix restoration are outside the timer. [Scheduler receipt](evidence/scheduler.json) · [Live monitor record](monitor.jsonl) · [CUDA tests](evidence/cuda-tests.txt)

### Measured time

| Setup | Block size, tokens | CPU share | Median, seconds per 16 steps |
|---|---:|---:|---:|
| Old code | 4,096 | 0% | 10.03 |
| Use ranges and keep the old GPU calculation | 4,096 | 0% | 6.22 |
| Repaired code | 4,096 | 0% | 3.23 |
| Old code | 4,096 | 25% | 9.48 |
| Repaired code | 4,096 | 25% | 5.59 |
| Repaired code | 32,768 | 0% | 2.13 |
| Repaired code | 32,768 | 25% | 8.15 |

At matched block size and GPU arithmetic, using ranges lowered latency by 38.0% across paired rounds. With the existing GPU calculation restored at 0% CPU, the full repair reduced 0%-share latency by 67.8% at 4,096 tokens per block. The 25%-share repair reduced latency by 41.0% at that same block size. At the larger block size the repaired 0%-share route took 2.13 seconds, close to the existing GPU path at 2.13 seconds in this run. [Chart](latency-comparison.pdf) · [All setup medians and per-round totals](summary.json) · [Paired changes and ranges](paired-contrasts.csv)

At 4,096 tokens per block, the repaired 25%-share route used 73.2% more time than the repaired 0%-share route. At 32,768 tokens per block it used 3.82× as much time. Both directions held in every repeat. The CPU share still reduced the logical KV payload moved from host to device from 3.94 to 2.95 GiB per token. With both routes forced to use the older per-block attention calculation at 4,096 tokens, the repaired 25%-share route was 10.3% faster than the repaired range-only 0%-share route. Its best time still trailed the fastest repaired GPU-only route in this 512K case. These measurements support 0% CPU for lowest latency in this tested setup. [Paired changes](paired-contrasts.csv)

The exact controls matched logits bit for bit in all six measured rounds. Across CPU shares the highest-scoring next token agreed at every measured position, and the logits differed numerically. The benchmark isolates decode timing on one prefix and does not measure generated answer quality. [Numerical checks and interval timing](evidence/measure.jsonl)

### Archive and reproduction

- [Original GPU step records, numeric checks and order](evidence/measure.jsonl) · [Checksummed GPU evidence archive](evidence.tgz) · [Exact benchmark source archive](benchmark-source.tgz) · [Local file checksums](SHA256SUMS)
- The first collector's timeout and the later queue-to-start transition are recorded independently of decode time. [Earlier queue snapshot](queue-state.json) · [Monitor history](monitor.jsonl)
- Regenerate the summary and chart with `python results/kimi-full-history-range-20261118/summarize.py results/kimi-full-history-range-20261118/evidence/measure.jsonl --output /tmp/kimi-range-review --plot`. Matplotlib and NumPy are required for the chart. Supply `--chart-font` with a Chinese-capable font to reproduce the Chinese labels.
