# Protocol for expanding simulator coverage

> **Label: IN REPORT (methodology).** Simulator work (phase 9). Report what it found and how it shaped the method, not its speed predictions. Quote only the numbers listed in the [evidence map](../evidence-map.md#simulator-methodology). See the [documentation map](../../README.md) for labels.

Status: On-device measurement is in progress. The official trajectory of 384 segments in 4K/32K and 4-thread with bit-by-bit numerical reference of 40 groups has been completed; the real model pre-trace has been completed; 1M real state is being captured. Long configurations and independent acceptance are still incomplete.

The user explicitly authorized the supplementary testing of 1M, other thread configurations, the existing kernel in the repository, and cross-layer pre-fetching candidates during this round. This authorization replaces the historical restriction of "not automatically restarting 1M" on performance profiling during this round; it does not change the default, does not rerun canceled quality issues, and does not notify others.

## Target configurations

- Same Kimi checkpoint, Nebula20, BF16/batch1; performance simulation does not predict the answer quality.
- Currently expanded/absorbed/selected, split serial/concurrent; prefill reference/flash_tiled are measured separately under a fixed 4-thread configuration, including incremental CPU index construction; GPU index upload is tested separately and independently verified. Do not mix the prefill and decode costs.
- The length is expanded to a total token budget of 1M, and the maximum prefix during 32-step decoding is 1,048,544. It cannot be used to add 32 steps after using 1,048,576 prefix.
- CPU team 1/2/4/6 threads; serial path tested 8/12 threads separately, to avoid mistakenly considering the endpoint of 4 threads as the maximum limit of the entire CPU. Concurrent use of physical cores from two teams without overlapping, clear total core budget; thread counts stay within that budget so comparisons are fair.
- decode retains the fine index and incremental maintenance uniformly to support backend switching in the same state; does not consider the total time spent as the bare kernel time after the index is closed. expanded is used as the baseline test for the original complete expansion of the warehouse.
- Fixed global share; select the proportion when loading, and do not expand into multi-user serving or arbitrary DAG.

## Data dependencies for prefetch

Full historical positions are known in advance, and the historical tiles of the next MLA layer can be moved during the preceding KDA layer period. The current token KV must be added after the next layer's calculation, and cannot be fabricated in advance. There must be an independent CUDA stream, event dependencies, bounded double buffering, and exception-based eviction.

Fine10 selection blocks depend on the next MLA layer query and cannot use the newly generated real selection blocks for oracle prefetching. First verify the full prefetch; if Fine10 uses the same selection block from the previous step, it is only used as an explicit predictive prefetch: record hits, wasted bytes, miss fetches and waits, and ultimately attention still consumes the current real selection block. If the physical memory capacity is insufficient, the record cannot be configured, and after implicitly shrinking the working set, it cannot continue to claim that the same path passes.

## Data collection and acceptance

The old v3 and original evidence remain unchanged. Long context training uses 256K/512K and boundary length, and independent new content 384K/768K; the 1M boundary also requires independent new input re‑testing. Each new implementation/thread family first sets the numerical and capacity thresholds, then measures the time. The specific training and holdout list, seed, and source code are frozen before measurement; a blind test requires a holdout unseen during tuning.

Each independent path requires a p50 error ≤ 10%, an experience p95 ≤ 20%, a total trajectory time ≤ 10%, and at least 90% stepwise median error ≤ 15%; decision loss ≤ 5%. The backend/thread/partitioning/prefetch selection must be verified simultaneously, and only the fixed backend internal share ranking cannot be verified. If failure occurs, it remains unauthenticated; after identifying the positioning gap, verify with a new holdout.

The performance process does not enable the profiler throughout the process, and trace uses an independent process; the course gpu-submit runs in exclusive order, and the measurement of CPU/memory contention is clearly isolated. First verify the snapshot required for 1M, double buffering, GPU peak capacity and running time, then submit long tasks; do not use the old 5000 seconds timeout, which leads to the long prefill being mistakenly killed.

The acceptance object of "full coverage" is the above-defined implementation and experimental parameters, which can still not be certified for future arbitrary kernel, other hardware, precision, batch, infinite generation length or answer quality.

## Capacity measurements at 1M

The original FP32 index configuration is always OOM before the official 1M decode timing, with evidence calibration-1m-t4-r1 retained; the model itself is approximately 91.5 GB, and after adding about 2 GB for indexing and CUDA overhead it is insufficient. A new opt‑in CompactCapacityMicroBoundSelector is added: the coordinate boundaries generated by BF16 KV are saved in BF16 after precise back‑and‑forth verification, and the current layer scoring still uses the original FP32 arithmetic. The default production class remains unchanged. It must be compared bit‑by‑bit with the GPU 1M shape score/selection and the real whole‑model logits, then re‑calibrate all lengths; the old FP32 timing cannot be mixed into the compact model, and the original OOM path cannot be rewritten as successful.
