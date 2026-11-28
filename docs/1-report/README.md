# 1-report: IN REPORT

**These pages are the main line. Write the final report from them.**

The report covers decode acceleration for context that accumulates incrementally: the two-ended CPU/GPU split on Kimi Linear 48B-A3B, with and without fine10 retrieval, at 512K and 1M.

| Read in this order | Use it to |
|---|---|
| 1. [Results-to-evidence map](evidence-map.md) | Copy every number from here, with its source and safe wording. It also lists superseded numbers not to cite. |
| 2. [Two-ended CPU/GPU decode](kimi-two-ended-cpu-gpu-20261123.md) | Authoritative final record: method, the 18 `nebula20` runs and how to run the paths |
| 3. [Quality status](quality-status.md) | Answer-quality tables at 512K and 1M, with their limits |
| 4. [Glossary](glossary.md) | Define terms the report uses |
| 5. [simulator/](simulator/) | Methodology: the simulator, what it found and how it shaped the final method |
| 6. [1m-quality-diagnosis/](1m-quality-diagnosis/) | Limitations: the 1M two-hop misses, and why the faster paths do not cause them |
| [figures/](figures/) | `final-matrix.png` and `decode-methods.png` (English, plus `-zh` versions), drawn by `make_figures.py` |

Anything not in this folder is Context, Out of scope or Archive. See the [documentation map](../README.md).
