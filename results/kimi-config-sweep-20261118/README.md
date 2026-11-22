# Kimi split decode sweep on archived training traces

Run November 18, 2026 on the local CPU using the released predictor. The traces came from Kimi Linear 48B in BF16 on the RTX PRO 6000 Blackwell Max-Q and Threadripper PRO 9945WX workstation. Each configuration spans 16 teacher-forced decode steps from a prepared prefix, with six archived hardware repeats. Predicted totals sum step p50s. Observed totals take the median of the six per-trajectory step sums. These are decode times conditional on a ready prefix and exclude prefill and index setup. See [protocol](PROTOCOL.md) and [input manifest](run/manifest.json).

## Results

- The scan covered 52 sealed trace files, 1,602 trace–configuration pairs, 9,612 timed repeats and 132 within-trace split decisions. Of the 1,602 paths, 1,473 used `split` and 129 were reference backends. The primary grid has 84 cells covering seven context lengths, six thread counts and both retrieval budgets. Five paths used the released targeted repair table for all 16 steps. [Path table](run/paths.csv) · [All decisions](run/all-decisions.csv) · [Primary grid](run/primary-grid.csv)
- For `full`, 37 of 42 primary cells selected 0% CPU. The other five selected 25% CPU with concurrent execution and prefetch disabled. Those five showed 2.91%–6.41% predicted savings over the faster split endpoint. Archived timing saved 3.27%–6.16% relative to the same endpoint configurations. For `fine10`, 31 cells selected 100% CPU and 11 selected 0%. Every `fine10` winner was a split endpoint. [CPU-share map](figures/winning-cpu-share.pdf) · [Endpoint comparison](figures/endpoint-latency-reduction.pdf)
- The reference backends were faster in all 84 primary cells, both in predictions and in archived timing. Against same-budget `absorbed` and `selected` references, the simulator-selected `split` took 1.12×–8.15× as long in archived measurements. The fastest measured split in each cell also trailed its reference. At 512K / six threads / full history, the 25% CPU split took 9,854 ms, the chosen 0% split endpoint took 10,471 ms, and `absorbed-full` took 2,160 ms. Share tuning recovered about 5.9% within split in that cell. [Backend comparison](figures/split-vs-existing-backend.pdf)
- CPU-share selections agreed with archived training measurement in 81 of 84 cells. Exact configuration choices agreed in 63 of 84 cells. The largest training decision penalty was 6.09% at approximately 1M / four threads / full history, where the simulator chose 0% CPU and the archived measured winner used 25% CPU. These descriptive scores reuse measurements from predictor development. [Primary grid with configuration names and regret](run/primary-grid.csv)
- The previously published broad v5 independent study chose the `absorbed-full` or `selected-fine10` backend in all eight context/budget decision groups. The fastest measured backend agreed in those groups, with a maximum 1.08% latency penalty from configuration and thread selection. The original eight step-level failures remain in the v5 scores. The separate targeted repair evaluation passed all eight paths. [Archived independent v5 decisions](run/independent-v5-decisions.csv) · [Original v5 evidence](../kimi-expanded-20261104/final-independent-v5-20261117/REPORT.md) · [Targeted repair evidence](../kimi-step-repair-v2/REPORT.md)

The backend comparison supports investigating the cost of the existing `split` execution path before integrating a policy that chooses among CPU shares. The 512K / six-thread full-history cell gives a same-workload comparison among the reference backend, the 0% split endpoint and the best mixed split. The archived sweep does not attribute their total-time gap to individual stages. The 1M replay identified position enumeration and partition checking as major parts of the step-30 increase in one split configuration. [Prior hardware diagnosis](../../docs/kimi-simulator-experiment-20261117.md#where-the-extra-time-went-on-the-original-gpu-server)

## Evidence and reproduction

- [Per-step data](run/steps.jsonl.gz) contains every evaluated p50/p95 prediction, original repeat number and measured step latency used here. The frozen trace paths and SHA-256 hashes in [manifest](run/manifest.json) locate the original timing, selection, environment and numerical evidence. Restoring the 52 registered trace files from the project archive is required for a rerun from a clean checkout. [Archive policy](../../docs/repository-archive.md)
- [Independent v5 scores](run/independent-v5-scores.json) and [targeted repair scores](run/independent-repair-scores.json) preserve the scored paths including failures. The [v5 archive report](../kimi-expanded-20261104/final-independent-v5-20261117/REPORT.md) and [repair receipts](../kimi-step-repair-v2/evidence.sha256) locate the original test runs.
- [Validation record](validation.json), [regression test output](regression-tests.txt), [scanner log](scan.txt) and [checksums](SHA256SUMS) cover the local execution and reproducibility checks. The study ran no new GPU or answer-quality jobs.

From the repository root, use Python 3.11 or newer with NumPy. Matplotlib is required for the figure generator. Supply new output directories.

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 scripts/sweep_kimi_decode_configs.py \
  --output /private/tmp/kimi-config-reproduction
python3 scripts/plot_kimi_decode_sweep.py \
  --grid /private/tmp/kimi-config-reproduction/primary-grid.csv \
  --output /private/tmp/kimi-config-reproduction-figures
(cd results/kimi-config-sweep-20261118 && shasum -a 256 -c SHA256SUMS)
```
