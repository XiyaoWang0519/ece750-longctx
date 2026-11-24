> **Archive.** Archived from the root `README.md` on November 23, 2026. It keeps the dated status history and the Qwen implementation notes. For the current project, read the [new README](../../README.md).

# ECE 750 Group 1 | Full-attention KV offload for Kimi Linear

> **Label: ARCHIVE, history only.** Original working log, preserved as written. Numbers here may be superseded. Check the [evidence map](../1-report/evidence-map.md) before citing anything. See the [documentation map](../README.md) for labels.

**Latest result, November 23, 2026.** In one job that timed every candidate in the same shuffled rounds, [two-ended CPU/GPU decode](../1-report/kimi-two-ended-cpu-gpu-20261123.md) on the full history, with no retrieval approximation, was 4.33% faster than the fastest GPU-only path at 512K (1,847 ms against 1,928 ms, 11 of 12 rounds) and 11.46% faster at 1M (2,795 ms against 3,156 ms, 12 of 12). Fine10 retrieval alone was 5.77% and 10.37% faster. Fine10 with the paced split was 13.63% faster at 512K (1,666 ms) and 23.08% faster at 1M (2,419 ms), in 12 of 12 rounds. The CPU and GPU claim history from opposite ends, so the balance point is found at run time, and a native AVX-512 kernel runs the CPU side 2.85 times as fast as PyTorch in the same run.

Full-history split logits differ from GPU-only by 1.6% to 2.0%, against 1.3% to 1.7% from regrouping the same GPU-only sum, with top-1 agreement on all 16 teacher-forced steps. Fine10 logits differ by 4.2% to 8.3%. All four paths answered 24 of 24 synthetic questions correctly at 128K. Quality at 512K and 1M is untested. Fine10 timing moved by up to about 20% between jobs for identical work, and the cause was not identified. Equivalence remains open, the configurations were not held out, and the proposal's hybrid-versus-standard sparsity comparison remains future work. The new paths are opt-in.

The [November 17, 2026 experiment report and diagnosis of steps 23 and 30](../3-out-of-scope/simulator/kimi-simulator-experiment-20261117.md) records the completed frozen independent validation. Of the 792 decode configurations, 784 passed. All prefill and upload configurations passed.

The local simulator now defaults to the November 18 model. On a fresh independent prompt, all eight previously failing decode configurations passed their path criteria. For the original single-thread serial case, the predicted step-30 increase was 579.2 ms and the measured increase was 520.2 ms. Run `make simulator` to build the portable distribution. [Simulator guide](../3-out-of-scope/simulator/kimi-workload-simulator.md) · [Targeted evaluation](../../results/kimi-step-repair-v2/result/REPORT.md)

The November 15, 2026 [relative latency predictor experiment](../3-out-of-scope/simulator/kimi-delta-simulator.md) examined whether predictions could distinguish gains of 2%–3%. Grouped nested validation used only training data. Its resolution of gains this small remains unvalidated. The frozen model remained in use for server validation.

The November 4 [whole-model concurrency and independent partitioning validation](../3-out-of-scope/simulator/kimi-concurrent-20261104.md) integrated a persistent CPU worker into the real 48B model. The frozen predictor passed all 72 held-out paths at 24K and 96K, with maximum errors of 7.20% for p50, 6.54% for p95, and 6.93% for total time over 32 steps. Maximum regret across 12 decision groups was 1.54%. Joint serial/concurrent selection incurred at most 0.0501% regret. Logits matched bit for bit in 36 independent serial/concurrent comparisons. A fix prevented the profiler from affecting later timings, and final calibration and validation ran separately from profiling. The [simulator inputs](../../results/kimi-concurrent-20261104/simulator-inputs.json) cover 4K–128K, full/fine10, BF16 batch 1, fixed global CPU shares, and the measured split paths. The scope and existing defaults apply to the historical result.

The November 4 [profiling sufficiency and independent validation](../3-out-of-scope/simulator/kimi-simulator-proof-20261103.md) froze real Q, KV, and full decode state, calibrated over 4K–128K, and blind-tested at 64K. The joint model had maximum errors of 5.51% for p50 and 4.87% for p95 and ranked the partitions correctly. All 42 cross-process diagnostics agreed. Controls for wait policy, execution order, and internal thread pinning helped explain variation in concurrency. The archive contains 115,416 formal samples and about 6 GB of tensors. Start with the [simulator inputs](../../results/kimi-simulator-proof-20261103/simulator-inputs.json). Two single-layer variants still failed the gate. Hardware equivalence for arbitrary concurrent paths remains unverified. The defaults stayed in use, and this validation excluded 1M.

The [simulator profiling dataset](../3-out-of-scope/simulator/kimi-simulator-profile-20261103.md) covers components up to 128K and the real model at 8K. It contains 61,950 timing samples, 90 stage timelines, and 10 traces, including independent process reruns, resident weights, actual selector layouts, and raw logits. Coverage and data validation completed. Some components and concurrent paths had insufficient run-to-run stability to establish hardware equivalence. This work used the existing defaults and kernels and excluded 1M.

The [CPU MLA split and isolated profiling study](../2-context/cpu-split-first-attempt/kimi-cpu-split-20261103.md) implemented explicit CPU/GPU partitioning and LSE merging. It completed 86 server tests, 12 CUDA component-oracle checks, and a 512+4 teacher-forced check on the real 48B model. The maximum held-out prediction error for the actual serial adapter was 8.49%. Instability in packed concurrency caused the overall cost model to fail its gate, leaving automatic partition selection and the defaults as they were. This study did not measure whole-model speedup or answer quality and did not restart 1M.

The [128K combined validation](../3-out-of-scope/flash-prefill/kimi-prefill-fine10-combo-20261103.md) passed. Reference/full and Flash/fine10 both answered 12/12 correctly and stopped normally with a 512-token output cap. The median paired total-time speedup was 2.260×, including prefill, index upload, and generation. Peak allocated memory was about 92.50 and 92.49 GiB, respectively. The result covers this set of synthetic questions. The 1M job remained stopped and the existing defaults stayed in use.

In the [512-token single-question recheck](../3-out-of-scope/flash-prefill/kimi-prefill-stop512-20261103.md), the reference answered the original 128K question in 367 tokens, and Flash again answered in 245. Both were correct, ended with EOS, and matched the previous logits and generation prefixes. The original 256-token cap caused the truncation. The earlier matrix retains its STOPPED_GATE record, and 1M remained stopped.

In the [32K/128K multi-question quality evaluation](../3-out-of-scope/flash-prefill/kimi-prefill-quality-20261103.md), both backends scored 12/12 at each length. The 32K configuration passed. At 128K, one reference run hit the 256-token cap and triggered STOPPED_GATE, while all Flash runs stopped normally. Flash answer scores showed no regression. Median paired prefill speedups were about 1.415× at 32K and 2.366× at 128K. Reference stayed the default and 1M remained stopped.

The course requires private code hosting. Keep this repository **private**, on GitHub or git.uwaterloo.ca.

## Execution plan as of November 3, 2026

The main experiment moved to **Kimi Linear 48B-A3B, BF16, batch 1, on one RTX PRO 6000 96 GB**. See the [execution plan](plan-history-20261123.md) for scope, completed evidence, and follow-up. Qwen remains a historical baseline.

In the latest paired real 1M comparison, the full absorbed baseline ran at 4.32 tokens/s and fine10 ran at 7.89 tokens/s, a decode speedup of about 1.83×. Application-layer KV transfer volume fell by about 90%. Both methods answered 3/4 on four synthetic questions at nearly 1M context. **The quality gate failed.** The answer comparison covers those four questions. The decode speedup excludes about 110 minutes of shared prefill, reset, and index-upload work.

CPU KV transfers and compressed-latent CPU attention are implemented in Kimi. Set `decode_backend="split"` and a fixed `split_cpu_share` to partition the full or fine10 selected set while keeping weights and KDA on the GPU. Short-context partitioning and merging were verified at this stage, when whole-model execution was still serial and automatic load-time calibration and whole-model concurrency gains were pending. The design calls for load-time calibration. Fine10 still selects blocks based on the query at a fixed budget of about 10%.

On November 3, 2026, the [input reconstruction and short-context diagnosis](../2-context/1m-quality-diagnosis/kimi-twohop-diagnostic-20261103.md) matched all four original 1M prompt hashes. The two two-hop questions each appeared in both fact orders. The real checkpoint scored 4/4 on the resulting four short prompts with both native and absorbed backends. Long-range retrieval, composition, and the shared inference path were still possible causes of the 1M failure. The next proposed experiment paired the original passage’s two-hop cases with single-hop controls. The original 1M quality gate remained failed.

Later that day the user authorized cancellation of the [single-hop control on the original 1M passage](../2-context/1m-quality-diagnosis/kimi-singlehop-1m-20261103.md). It last reported prefill at 307200 tokens and produced 0 quality results, leaving attribution open. The [Flash prefill candidate](../3-out-of-scope/flash-prefill/kimi-prefill-flash-20261103.md) passed an on-GPU component probe with median paired MLA speedups of 1.30× at 8K and 2.74× at 32K history. Whole-model and real 1M prefill speed, model quality, and peak memory still needed verification. The reference path stayed the default.

The [initial whole-model validation](../3-out-of-scope/flash-prefill/kimi-prefill-model-20261103.md) used a 16K-budget question with 15011 prompt tokens. Both prefill backends answered correctly and ran without OOM. Prefill took 5.212 seconds for reference and 3.877 seconds for the candidate. Maximum per-position logits error reached 5.612%, triggering the predefined 5% gate before the 32K and 128K runs. Reference stayed the default.

The subsequent [same-input drift study](../3-out-of-scope/flash-prefill/kimi-prefill-drift-20261103.md) completed six matched GPU configurations. Repeated reference logits were identical. The candidate FP32 blockwise/merge path without Flash still reached 5.455% difference, and retaining the original short-prefix path reached 5.129%. All six answers and top-1 predictions at all nine sampled positions agreed, while the probability distributions differed. The 5% gate and reference default were retained, and the 1M run remained stopped.

The [boundary and merge ablation](../3-out-of-scope/flash-prefill/kimi-prefill-factorial-20261103.md) tested 35 fixed Q/K/V probes and six whole-model runs. Boundary normalization and merging each independently changed BF16 rounding and final logits. Short-prefix substitution also contributed. Answers and top-1 predictions agreed across all six runs. Some alternatives with lower raw L2 had larger probability differences. Reference stayed the default.

Follow-up at this stage called for freezing supplementary paired evaluations and archiving reproducible versions and results. Team responsibilities and experiment size were pending. Source, tests, and auditable experiment records have since been archived in batches. The submitted proposal records the original scope. The sections below document the historical implementation and environment. See the [archive notes](repository-archive.md).

## Historical model selection and implementation

## Main experiment model selected October 20, 2026

**moonshotai/Kimi-Linear-48B-A3B-Instruct, BF16, batch 1, on a single RTX PRO 6000 96 GB.** The fixed revision is `e1df551a447157d4658b573f9a695d57658590e9`. Matrix weights and compressed MLA KV use BF16. The original decay parameters and KDA state use FP32. The experiment studies offloading full-attention KV in the hybrid KDA and global MLA model, with weights resident on the GPU.

The real model completed capacity and numerical stability checks at 1,048,576 total tokens. Separate generation tests measured 16.95 tokens/s at 32K, 6.90 at 128K, 2.00 at 512K, and 1.03 at 1M. Peak PyTorch allocated memory was 92.50 GiB. The figures come from the exact, full-history CPU KV offload reference. Native serving throughput, long-context task accuracy, and optimization gains require separate tests. See `results/kimi-capacity-preparation-20261019/decode-tps/summary.json`.

The next step at this stage was to measure 1M prefill and decode costs for KV transfers, MLA latent expansion, attention, KDA, MLP/MoE, and host scheduling before choosing an optimization. Kimi MLA requires its own implementation because Qwen clustering and retrieval were built for GQA. The selection and preparation notes below are historical.

## Historical model screening and capacity probe preparation on October 19, 2026

**The authorized next step at this stage was a single-GPU Kimi Linear BF16 capacity check.** The main model had yet to be selected. The probe fixed official revision `e1df551a447157d4658b573f9a695d57658590e9`. Matrix weights and MLA cache used BF16, with checkpoint decay parameters and KDA state preserved in FP32. The GPU held all weights and KDA state. The CPU held the compressed MLA cache, which the probe expanded in chunks for exact attention over all causally visible tokens. The plan called for SM120/FLA kernel preflight and a comparison with short-context dense outputs, followed by a growing-cache run to 1,048,576 total tokens, including generated tokens. The probe measures capacity and numerical stability. Long-context accuracy and speedup require separate evaluation.

The entry points were `kvoffload/kimi_capacity.py`, `bench/kimi_capacity_probe.py`, and `scripts/kimi_capacity_job.sh`. CUDA jobs use the course `gpu-submit` queue. Check the shared directory and quota before downloading about 98 GB of weights. `scripts/prepare_kimi_checkpoint.py` checks available quota and disk space first and saves weights directly to the destination to avoid a duplicate cache. `tests/test_kimi_capacity.py` and `--cpu-smoke` exercise a scaled-down random CPU model. The runner writes separate JSONL records and emits `real_checkpoint_1M_pass=true` only if the actual CUDA checkpoint completes 1M. `scripts/kimi_capacity_sequence.py` orchestrates the runs once the download finishes. It submits the 4K job first and advances to long context only on success. A failure stops the sequence. Preparation status and hardware preflight evidence are under `results/kimi-capacity-preparation-20261019/`. The real BF16 4K run with 32 decode steps had already passed. The long-run log was the source for the 1M outcome.

The numerical comparison uses `--sdpa-math` to compare native and offloaded whole-model outputs with identical chunking and separately force cross-KV-tile checks on all 7 real MLA layers. A single bounded KV tile reuses native SDPA. The native BF16 model itself differs between unchunked and chunked execution. Match prefill chunking to isolate offload error.

Measure generation separately with `--measure-decode --decode-steps 80 --decode-warmup 16`. This excludes prefill, warm-up, logging, and per-token memory queries. CUDA-synchronized wall time includes sampling, the forward pass, and CPU KV transfers. The runner reports TPS, raw latencies, and p50/p95 for 64 decode steps. At a total length of 1M, it times the final 64 positions within the official window. Timing was left out of the already-running process. A separate frozen copy of `scripts/kimi_decode_tps_job.sh` was queued to follow it and would exit before loading the model if the 1M probe failed. See `results/kimi-capacity-preparation-20261019/decode-tps/plan.json` for the plan and queue IDs.

The integration candidate at that stage was **Qwen/Qwen3.8-27B, BF16, text only, single GPU, batch 1**, targeting the course’s RTX PRO 6000 Blackwell 96 GB. Model and workload screening covered GLM, DeepSeek, Llama, and Mistral as well as Qwen. Qwen3.5-2B remained useful for debugging, and Qwen3.5-9B for key controls and historical results. Qwen3.5-27B was outside the required matrix.

**Capacity rationale.** The main workload was still open. For one 256K request on the 27B BF16 model, the resident footprint is about 66.24 GiB and would likely fit on the 96 GB card. A larger MoE may have a smaller KV cache. At 256K, Qwen3.5-35B-A3B requires 5 GiB of KV and 122B-A10B requires 6 GiB. The 122B model’s BF16 weights alone use about 227.45 GiB, beyond what KV-only offload can address. Candidate workloads were longer contexts for the 27B model, which require positional encoding and accuracy validation beyond native 256K, or several native 256K sessions, which require extending the batch-one implementation. Both were exploratory, with formal experiments pending.

**Screening criteria.** Candidates needed DeltaNet, global attention without native sparsity, and KV capacity pressure on one 96 GB card within the officially supported context window. The Qwen 1M extension was outside the default assumptions. DeepSeek-R1-Distill-Llama-70B fell out of the main candidate set because it lacks DeltaNet. The earlier calculations remain in `results/open-model-screen-20261019/screen.json`.

**DeltaNet-family candidates.** GLM-5.3-Flash combines 34 KDA layers with 11 native DSA layers, which failed the attention criterion. Kimi-Linear-48B-A3B-Instruct uses 20 KDA layers and 7 global, non-sparse MLA layers with official support for 1,048,576 tokens. KDA is a Gated DeltaNet variant that differs from Qwen GDN. The official BF16 tensor payload is about 91.50 GiB. Compressed MLA KV at 1M adds 7.875 GiB, bringing the total with fixed state to about 99.41 GiB before workspace. That made Kimi a probe candidate if KDA was allowed. At an estimated capacity of 96 GiB, offloading KV would leave only about 4.46 GiB of workspace, and the card reported only about 94.97 GiB. FP8 weights could remove the capacity pressure and needed to be considered as an alternative. Kimi requires adapting Qwen layer detection, cache, hooks, and latent-space retrieval. See `results/deltanet-model-screen-20261019/screen.json` for the metadata, constraints, and calculations, and run `python3 analysis/screen_deltanet_capacity.py` to recalculate them. That record covers metadata screening. The subsequent weight download and CUDA probe determine whether to switch models.

Qwen3.8-27B retains 48 GDN layers and 16 full-attention layers. Flash-Next is the variant that uses native QSA. The research question for the updated checkpoint was to measure latency, accuracy, GPU memory, and PCIe traffic under full GPU residency and different KV residency or retrieval budgets, and to evaluate cluster layout, GPU caching, and CPU/GPU attention partitioning. The fully resident dense baseline was the primary control. The benchmark would determine whether offloading improved performance.

Configuration and source inspection and full-budget numerical checks on a scaled-down random CPU model passed. The real 27B weights, BF16 CUDA execution, and 256K remained untested. Two-byte text-only weights occupy about 50.10 GiB, and 256K KV adds 16 GiB. With fixed GDN state, the footprint is about 66.24 GiB before temporary workspace and allocator overhead. The native context supports up to 262,144 prompt and generated tokens combined.

Work planned before the formal experiments:

- [ ] Support explicit BF16 in the loader and record the actual dtype and model revision.
- [ ] Parameterize the runners and data paths fixed at 2B/32K and use the course `gpu-submit` queue.
- [ ] Verify PyTorch, FLA, causal-conv1d, and the actual attention backend on SM120.
- [ ] Validate dense, B2/B3, retrieval, and cache paths on real weights at short context before scaling up to 256K.
- [ ] Measure peak memory and time for 256K prefill and cluster initialization before defining the full matrix.

The 2080 Ti environment, measurement protocol, and 2B/32K scripts below describe the historical implementation before that migration.

## Directory layout

```
bench/
  common.py          Appends one JSON line per run to results/results.jsonl with machine, version, and Git commit
  check_pcie.py      Checks PCIe bandwidth (GB/s and GiB/s) and negotiated link width under load
  check_gdn.py       Tests fused GDN kernels (flash-linear-attention / causal-conv1d) on the GPU
  cpu_attn_micro.py  Benchmarks CPU decode attention with FP32 or FP16 storage, at 1%/5% budget or full context
  run_decode.py      Runs chunked prefill and N decode steps with staged timings and --method b1/b2/b3
kvoffload/
  cpu_attention.py   Computes single-query GQA on CPU, returns LSE, and provides merge_partial for Stage 3
  baselines.py       Hooks B2 (full copy to GPU each step) and B3 (FP32 CPU attention) into transformers cache and sdpa
accuracy/ruler_lite.py   RULER subset (multi-key needle, variable tracking, QA). gen creates samples and eval measures dense accuracy.
analysis/kmeans_coverage.py  Dumps KV and decode queries and compares offline top-cluster attention-mass coverage with an oracle
tests/test_baselines.py  Checks whether B2/B3 decode outputs match B1 on a small random Qwen3.5 model using CPU
scripts/round1.sh    Server round 1 sets up the environment and runs GDN, PCIe, CPU attention, and B1/B2/B3
scripts/round2.sh    Server round 2 runs 9B NF4, RULER (1.7B and 2B, 8K–32K), and k-means coverage
scripts/round3.sh    Server round 3 runs 9B B2/B3 with --offload-prefill (KV on CPU during prefill) and reruns variable tracking
scripts/summarize.py Prints results.jsonl as a Markdown table
data/get_text.sh     Downloads War and Peace
```

## Environment

The released transformers 5.19.0 supports Qwen3.5. `scripts/round1.sh` creates a virtual environment in `~/ece750-venv` with the torch cu126 wheel, which supports the 2080 Ti. If an existing environment can run 2B at 128K, set `ECE750_ENV` to its path.

## Measurement protocol

Use eceubuntu2 (2080 Ti), War and Peace, batch 1, FP16, 2048-token prefill chunks, seed 0, and 32 decode steps. Drop the first 2 steps when computing the mean. The script prints `nvidia-smi` at startup. Wait for the shared GPU to be free before running. Each step has a timeout.

```bash
bash scripts/round1.sh                     # Run all steps
STEPS="pcie cpu" bash scripts/round1.sh    # Run selected steps
python accuracy/ruler_lite.py              # RULER subset. gen creates samples and eval measures dense accuracy.
python analysis/kmeans_coverage.py         # Compare offline top-cluster attention-mass coverage with the oracle
python tests/test_baselines.py              # Run after editing kvoffload/
```

Git ignores `results/results.jsonl`. After the run, share the output of `python scripts/summarize.py`.

## How B2 and B3 integrate with the model

Prefill runs on the GPU using the same path as B1. Then `offload_full_attention(model, cache, mode)` moves KV for the 6 full-attention layers to the CPU. In 2B those are layers 3, 7, 11, 15, 19, and 23. The GDN layers stay on the GPU.

- The cache uses `OffloadLayer` in place of `DynamicLayer` for those layers. B2 stores pinned FP16 KV and copies the entire cache to the GPU each step, timed in `transfer_ms`. B3 stores FP32 KV.
- An `sdpa` wrapper dispatches B3 layers marked `_cpu_attn` to CPU attention. The `cpu_attn_ms` field includes transferring the query and returning the output. Other layers use their existing path.
- Appending new token K/V to the CPU cache is timed in `kv_append_ms`. B2 GPU memory measurements include the full cache copied back during each step.

## Stage 2 cluster retrieval and centroid compensation

`kvoffload/retrieval.py` provides two single-token decode methods for batch 1, initially for 2B at 32K.

- `cluster` stores prompt KV in pinned CPU memory and builds an L2 k-means index for each full-attention layer and KV head. Each GQA group shares a retrieved set. The GPU computes exact attention over the retrieved KV.
- `cluster_centroid` also estimates the remaining attention from mean K and mean V for each unretrieved cluster. It adds `log(count)` to the cluster logit and excludes retrieved clusters from compensation to avoid double-counting. Measure accuracy to evaluate the approximation.

Clusters are ranked by estimated total attention mass from the group’s queries against each centroid, incorporating cluster size. Defaults are cluster size 16, 10 iterations, seed 0, 4 sink tokens, and 64 recent tokens. Fixed tokens are excluded from clustering. The final 64 prompt tokens and every generated token are retained exactly. This stage uses a fixed index and excludes GPU cluster caching and adaptive CPU/GPU partitioning.

The budget is based on the **current total KV count** per KV head, including fixed tokens. Whole clusters can overshoot the budget, and fixed tokens alone can exceed a small budget. Use `selected_keys_pct` for the actual fraction. The early offline script selected clusters per query head. Coverage there is measured differently from the shared GQA selection.

```bash
python tests/test_retrieval.py
python bench/run_decode.py --model Qwen/Qwen3.5-2B --context 32768 --method cluster_centroid --budget 0.05
python accuracy/ruler_lite.py eval --model Qwen/Qwen3.5-2B --lengths 32768 --tasks niah_multikey qa --method cluster_centroid --budget 0.05
bash scripts/stage2.sh
# Smaller first run with one speed measurement, the first 5 examples of each task, and a 5% budget
N=5 REPEATS=1 BUDGETS="0.05" bash scripts/stage2.sh
```

The full script measures dense, B2, B3, and both retrieval methods at 1%, 5%, and 10%, with three speed repeats by default. It generates QA and needle data once and reuses existing files. Prediction filenames encode the full retrieval configuration to avoid collisions. `N` caps the number of examples, and the report uses the actual count if fewer are available. The 25-example setting is for initial screening.

`ttft_ms` records prefill time. `decode_setup_ms` records offload and index construction. `prefill_plus_setup_ms` includes both. `ms_per_token` excludes the first two decode steps. Timings break out retrieval, CPU gather, H2D transfer, attention, and KV append. `transfer_bytes` counts only H2D payload for retrieved KV, excluding index and control data. Key counts are summed over all layers and KV heads. Peak GPU memory is reported separately for prefill, setup, and decode.

The implementation prioritizes correctness and measurement. It includes synchronization, Python loops over heads, and CPU assignment scans. Use end-to-end CUDA measurements to establish speedup. Lower transfer volume measures only one part of the cost.

On October 18, 2026, five Stage 2 tests passed locally on macOS CPU with torch 2.14.1 and transformers 5.19.0. They covered full-budget GQA and cache growth, centroid multiplicity, the retrieved/unretrieved partition, fixed-set boundaries, small-model logits, successive accuracy evaluations and exception cleanup, and performance result fields. B2/B3 and blockwise prefill regression checks also passed. The performance-field test mocked CUDA accounting. Pinned H2D retrieval and the 2B/32K CUDA speed and QA/needle runs remained pending at that stage. See the [later Stage 2 acceptance report](../../results/stage2-20261018-0950Z/acceptance-report.txt) for measured results.

## Stage 2 addition for packed clusters and a GPU cluster cache

`--storage packed` sorts prompt KV by cluster within each layer and KV head and stores each cluster’s K/V contiguously in pinned CPU memory. Decode reads cluster offsets without scanning assignments for the full prompt. Fixed sink and recent tokens and generated KV use a separate exact buffer. The original token-order prompt copy is freed.

`--storage packed --cache-tokens 2048` enables a GPU LRU cluster cache with a limit of 2048 tokens per layer and KV head. The cache holds immutable prompt clusters. Hits skip H2D transfer. Oversized clusters bypass the cache, and other clusters are evicted in LRU order. Each entry owns its tensor so a slice does not keep an entire miss batch alive. Peak GPU memory also includes exact attention, miss staging, and output concatenation for the current step.

Both layouts and the cache use the same cluster scores, budget, fixed tokens, and centroid compensation. Results record requested and hit tokens, cluster count, evictions, resident bytes, actual H2D bytes, and time to update the cache. `cache_hit_tokens_pct` is the token hit rate for requested prompt clusters, excluding the fixed and generated buffers.

```bash
python tests/test_packed_retrieval.py
python tests/test_retrieval_cuda.py  # Run on an idle CUDA GPU
python bench/run_decode.py --context 32768 --method cluster_centroid --budget .01 --storage packed --cache-tokens 2048
```

`scripts/stage2_cache_background.sh` is the full comparison entry point. It checks that the GPU is idle before launching `stage2_cache_compare.py`. The matrix includes B1/B2/B3 plus centroid compensation with indexed, packed, and packed plus a 2048-token cache, each at 1%, 5%, and 10%, for 12 configurations. Each speed test runs 3 times for 36 measurements. QA and needle use 25 examples each for 24 scores and 600 generations. All configurations reuse the same dataset.

Preflight covers CPU regressions, fused GDN, CUDA cache hits and evictions, retrieval alignment, and actual 2B/32K speed and single-sample QA/needle paths for all three layouts. It writes `results/preflight.passed` only when all checks pass and stores preflight records separately. Successful formal entries leave a marker in `results/completed/` so resumed runs skip them. Final acceptance reads `results/accepted-results.jsonl`. `results/results.jsonl` retains the audit log, including failed attempts. A passed single-sample check verifies the path. Accuracy preservation requires the full evaluation.
