# train-32768 training-trace comparison of CPU/GPU partitioning and prefetch

The split backend used full block selection, 4 threads, 16 steps, batch size 1 and a prepared prefix.
Each configuration started separately from the same state, eliminating queue order from the comparison.

**Each cell gives predicted total time / median measured training time in milliseconds. Lower is faster.**

| CPU attention share | Serial, prefetch off | Serial, prefetch on | Concurrent, prefetch off | Concurrent, prefetch on |
|---|---:|---:|---:|---:|
| 0% | 1261.8 / 1280.6 | 1273.3 / 1274.1 | 1273.8 / 1276.6 | 1271.0 / 1272.2 |
| 25% | 1567.4 / 1596.7 | 1583.0 / 1589.6 | 1312.5 / 1308.9 | 1320.3 / 1318.8 |
| 50% | 1739.6 / 1770.5 | 1777.1 / 1773.3 | 1620.2 / 1615.1 | 1629.7 / 1629.5 |
| 75% | 1912.2 / 1928.3 | 1938.5 / 1937.8 | 1874.7 / 1875.9 | 1891.3 / 1890.5 |
| 100% | 2032.7 / 2036.3 | 2014.0 / 2021.1 | 2134.7 / 2135.2 | 2138.8 / 2142.0 |

Predicted fastest configuration: `split-f1.0-s0.0-serial-p0`. Fastest measured training configuration: `split-f1.0-s0.0-concurrent-p1`.
Runtime penalty of the predicted choice against the fastest measured training configuration: 0.66%.
Largest total-time error among the 20 training configurations: 1.84%.

These traces participated in fitting. The errors and rankings describe training performance only. This comparison does not change parameters or enable automatic recommendations.
CPU share refers to attention over selected KV positions. Weights and KDA remain on the GPU. At 0% CPU share the split backend still streams KV from host memory.
Prefetch moves KV across layers. At 100% CPU share the GPU attention partition is empty, so there is normally no KV work to overlap.
Timings exclude prefill, index upload, model loading and prefix restoration. The comparison reuses existing server measurements.
