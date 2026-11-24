# Repository archive and reproduction

Write all project reports in English, including generated Markdown reports, interim comparisons and final evaluations.

## November 23, 2026 archive update

The repository now holds the [two-ended CPU/GPU phase](kimi-two-ended-cpu-gpu-20261123.md): source, tests, READMEs, job scripts, receipts, frozen `benchmark-source.tgz` files, raw `measure*.jsonl` logs, summaries and hardware records. This includes the fine10 split, host-core baseline, fine10 host-size, answer-quality and final same-job matrix runs. Per-job source copies, compiled kernels and console logs under each `result/` folder stay local through `.gitignore`, and each job's source remains in its `benchmark-source.tgz`. Their entries in `result.sha256` therefore need the filter shown in the record when checking a fresh clone.

## November 17, 2026 archive update

The private repository contains the November 3–17 experiment entry points, candidate models, frozen predictors, example traces and audited summaries. Per-allocation source copies, large raw archives, model weights and prefix tensors are stored locally. Verify the original archive SHA before reproducing an evaluation. For the latest findings and the submitted diagnostic, see the [experiment report](kimi-simulator-experiment-20261117.md).

Git commit `1ee6129a1a44340691f076841ccb5482646c6af7` preserves the reports as published before translation. Historical evidence manifests refer to the files in their corresponding run archives. The [English Stage 2 acceptance report](../results/stage2-20261018-0950Z/acceptance-report.txt) is listed in the checkout checksum manifest. Commit `61f73893cdd514615a98f9d8d937ed4e47d5c01c` preserves the original report and its checksum.

## November 1, 2026 archive record

Update date: 2026-11-01. Only consolidated existing local work, with no new GPU tasks started. Course code is stored in a private repository as required by the README.

## What the repository contains

| Content | Processing and reasons |
|---|---|
| Qwen clustering search, centroid compensation, packed CPU layout and GPU LRU cache | Submit implementation, runner, test and historical acceptance records; do not use historical Qwen performance as a benchmark for Kimi. |
| Kimi capacity, profiling, absorbed MLA, selective and microbound | Submit in batches in order of dependencies to realize, experiment entry, summarizer and test |
| Model selection metadata | Preserves configuration, model tensor index, source and calculation results, convenient for offline recalculation; does not include weights |
| Original experimental events and summary | Explicit tracking of frozen events.jsonl, Qwen Stage 2 results and predictions, environment, status, source code hashes; retaining failures and intermediate diagnostics |
| Frozen source code | Preserve existing snapshot/; only exists in different source versions of the old compressed package expanded to frozen-sources/. Mapping and original compressed package hashes see results/FROZEN_SOURCES.json |
| History round*.out | Retain existing early running records; these are not performance benchmarks against the latest Kimi wheel. |
| Download corpus, tokenizer, tensor dump, model weights | Leave it local and ignore. The dataset is used from data/get_text.sh; the fixed model revision is in PLAN.md, and the model preparation entry point is scripts/prepare_kimi_checkpoint.py. |
| Repeat console/GPU job logs, compressed packages, large profiler trace | Leave local and ignore. Structured events are retained; without the original trace, the complete profiler summary of the dependent trace cannot be rerun. |
| monitor-state, live/, PID, lock, workstation SSH configuration script | Leave it local and ignore it. scripts/setup_course_group_key.py is an auxiliary configuration for personal accounts, not an experimental dependency. |

Some files in results/**/state.json are index of experimental conclusions and evidence, which are still retained; the path and queue state only describe historical moments. Do not interpret them as current running state.

New experiments' JSONL are still ignored by default; after review, use git add -f with the specific path to avoid receiving the new run by mistake. Do not force add the entire results/execution. All unsubmitted assets are retained on disk without being deleted.

## Local verification

This time, it is completed in the temporary environment outside the repository under macOS CPU, Python 3.11, torch 2.15.0, transformers 5.19.0:

```bash
python -m venv /tmp/ece750-check
/tmp/ece750-check/bin/python -m pip install -r requirements.txt torch
PYTHONPATH=.:tests OMP_NUM_THREADS=2 /tmp/ece750-check/bin/python -m unittest discover -s tests -p 'test_*.py'
```

54 unittest tests passed; the original B2/B3 and blockwise prefill assertions executed during import also passed. The GPU test module is only imported during discovery and its main() function is not executed. Real pinned-memory H2D/cache tests must be executed separately on a free CUDA GPU `python tests/test_retrieval_cuda.py`. This time, no real 48B weights were reloaded or CUDA was run; historical GPU results are based on archival evidence.

Archive check parsed 82 JSON and 25,574 JSONL records, verified 137 source code hashes in the full expanded snapshot, and checked Python syntax and common evidence formats. The trailing blank in the original evidence remained unchanged to preserve the original hashes. The verification list covers 361 evidence files at the time of archiving, excluding the list itself from this article:

```bash
# Run at the repository root. On Linux, sha256sum -c also works.
shasum -a 256 -c results/ARCHIVE_SHA256SUMS
```

The latest 1M calculation summary can be reconstructed offline from the original events, without the need for a GPU:

```bash
python analysis/summarize_kimi_microbound_1m.py \
  --run results/kimi-microbound-1m-20261023/evidence/20261023T075803Z-108173 \
  --output /tmp/kimi-1m-summary.json
```

All fields recalculated this time are consistent with the archived summary.json. summary.json also contains existing supplementary audit fields (such as source_hash_verified, derived, conclusion), and the summarizer will not automatically generate these fields.

## Reproducing historical runs

The entry point is PLAN.md and the --help flag for each runner. The Kimi job script is used for the Linux CUDA environment of the course, relying on gpu-submit, prepared fixed checkpoint, KIMI_PYTHON, KIMI_MODEL_DIR, KIMI_TEXT, and snapshot.sha256 generated or carried from frozen source code. Run `sha256sum -c snapshot.sha256` in the selected snapshot directory; the old version corresponding to the root directory history list can be found via FROZEN_SOURCES.json, and cannot be mistaken for the original experimental source code from the current development source code.

Some failure diagnosis entry points only exist in frozen snapshots. The current development code and historical snapshot versions may differ; to reproduce the historical results, you should use the matching frozen version, environment, and data generation configuration. Archiving is not proof that all historical tasks have been re‑run, nor does it include the models and tokenizers for offline loading.

The currently supported conclusion remains: real 1M round-robin greedy decoding has increased from approximately 4.32 to 7.89 tokens/s, about 1.83 times; the application layer KV payload has reduced by approximately 90%. Four shared passage composite questions, both methods are 3/4, and the predefined quality threshold failed. The decode data does not include approximately 110 minutes of common prefill, reset, and indexing upload; it cannot be claimed that end-to-end acceleration or universal losslessness.
