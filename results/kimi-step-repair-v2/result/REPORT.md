# Fresh whole-model evaluation

The targeted evaluation **passed**.

| Threads / configuration | Steps within 15% | All path gates | Predicted step-30 increase (ms) | Measured increase (ms) |
|---|---:|---|---:|---:|
| 1/split-f1.0-s0.0-serial-p0 | 32/32 | True | 579.2 | 520.2 |
| 1/split-f1.0-s0.0-concurrent-p0 | 32/32 | True | 468.5 | 427.7 |
| 1/split-f1.0-s0.0-serial-p1 | 32/32 | True | 562.3 | 524.3 |
| 1/split-f1.0-s0.0-concurrent-p1 | 31/32 | True | 288.6 | 227.4 |
| 1/split-f1.0-s0.125-concurrent-p0 | 32/32 | True | 420.5 | 448.9 |
| 1/split-f1.0-s0.125-serial-p0 | 32/32 | True | 854.6 | 678.0 |
| 1/split-f1.0-s0.125-concurrent-p1 | 32/32 | True | 718.8 | 475.1 |
| 2/split-f1.0-s0.0-serial-p0 | 32/32 | True | 247.8 | 279.0 |

The fresh prompt covered eight configurations at a 1,048,544-token prefix. Ranking applies within the tested subset. The original v5 evaluation retains its separate scope.
