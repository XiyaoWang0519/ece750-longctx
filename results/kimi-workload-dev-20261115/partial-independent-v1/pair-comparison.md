# Independent paired comparisons of small predicted speedups

This interim analysis used 548 available independent decode paths. The frozen model, thresholds and server jobs stayed fixed. The earlier 4.22% figure was the 95th percentile of errors in predicting total runtime for individual configurations. The two errors in a paired comparison can cancel or accumulate. That percentile is neither a bound on the difference nor a significance threshold.

Pairs matched workload, thread count, backend, selection fraction and tile size. Only prefetch, execution mode or CPU share varied. Each prediction covered the original 32 steps. Each measured total was the median of six runs. Speedup here means fractional runtime reduction, calculated as `1 − candidate time / baseline time`.

| Change | Comparable pairs | Pairs with predicted reductions of 0–4.22% | Of these, pairs with increased measured median time |
|---|---:|---:|---:|
| Prefetch off to on | 166 | 57 | 36 |
| Serial to concurrent | 214 | 52 | 12 |
| Lower to higher CPU share | 1240 | 69 | 9 |

The pairs overlap. Counts describe the signs of the measured medians and cannot be interpreted as independent trials, statistical significance or future win rates. The 4.22% cutoff defines the interval examined here only.

## Two counterexamples verified against the six repeats and source hashes

- At 49,152 tokens with one thread, fine10 selection, concurrent execution and prefetch off, raising CPU share from 37.5% to 100% changed predicted runtime from 2786.71 to 2716.40 ms (2.52% faster). Measured time rose from 2677.71 to 2765.05 ms (3.26% slower).
- At 49,152 tokens with eight threads, full selection, 100% CPU share and serial execution, enabling prefetch changed the prediction from 6240.89 to 6156.57 ms (1.35% faster). Measured time rose from 6185.97 to 6341.37 ms (2.51% slower).

## Implications

All 548 available paths passed the original individual-path criteria at this checkpoint. The four complete candidate groups also had low selection regret. Those observations still leave the ranking of close pairs uncertain.

The simulator can screen candidates. A predicted gain of a few percent needs a matched hardware comparison before it supports a performance claim. Alternate baseline and candidate on identical inputs and settings, estimate the gain and confidence interval across independent runs, and report the effect as unresolved if the interval crosses zero. This analysis preserved all counterexamples and used no independent data for tuning. The complete pair table, input-report SHA, formula checks and raw repeats for the two examples are in [the comparison data](pair-comparison.json).
