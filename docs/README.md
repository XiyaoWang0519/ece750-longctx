# Documentation map

Start with the [project README](../README.md). If you are co-writing the final report, read the guide pages in the order below.

## Guide

| Page | Use it to |
|---|---|
| [Timeline](guide/timeline.md) | Follow each phase, why the direction changed and what failed |
| [Experiment index](guide/experiments.md) | Find any experiment, its outcome and its status |
| [Results-to-evidence map](guide/evidence-map.md) | Copy a headline number with its source and safe wording |
| [Glossary](guide/glossary.md) | Look up project terms and gate labels |
| [Quality status](guide/quality-status.md) | Find the full answer-quality tables at 512K and 1M |

## Current records

These files stay directly under `docs/` because code, frozen results or the `Makefile` cite these exact paths. **Do not move or rename them.**

| Record | Topic | Cited by |
|---|---|---|
| [kimi-two-ended-cpu-gpu-20261123.md](kimi-two-ended-cpu-gpu-20261123.md) | **Authoritative final record** | Two run READMEs |
| [kimi-simulator-experiment-20261117.md](kimi-simulator-experiment-20261117.md) | Simulator v5 evaluation and the step 23/30 diagnosis | Two run reports |
| [kimi-workload-simulator.md](kimi-workload-simulator.md) | Simulator user guide | `Makefile` |
| [kimi-delta-simulator.md](kimi-delta-simulator.md) | Relative-runtime predictor study | One run report |
| [kimi-simulator-proof-protocol-20261103.md](kimi-simulator-proof-protocol-20261103.md) | Protocol for the first simulator validation | Export script and frozen JSON |
| [kimi-concurrent-protocol-20261104.md](kimi-concurrent-protocol-20261104.md) | Protocol for the concurrency validation | Export script and frozen JSON |
| [repository-archive.md](repository-archive.md) | What is archived and how to reproduce it | One run README |

## Dated records by topic

| Folder | Contents |
|---|---|
| [records/background/](records/background/) | Related-paper review |
| [records/1m-quality-diagnosis/](records/1m-quality-diagnosis/) | Diagnosis of the failed 1M two-hop question |
| [records/prefill/](records/prefill/) | Flash prefill work, now outside the report's scope |
| [records/cpu-split/](records/cpu-split/) | First CPU attention and split implementation |
| [records/simulator/](records/simulator/) | Profiling, simulator validation and concurrency |
| [records/operations/](records/operations/) | GPU queue incident record, in Chinese with an English translation |

## Archive

These files are the original working logs. Their content is preserved, and only their links were updated. Use them for history. For current claims, use the guide and the final record.

| File | Was |
|---|---|
| [archive/readme-history-20261123.md](archive/readme-history-20261123.md) | Root `README.md`, including the Qwen implementation notes |
| [archive/plan-history-20261123.md](archive/plan-history-20261123.md) | Root `PLAN.md` |
| [archive/handoff-log-20261123.md](archive/handoff-log-20261123.md) | Root `HANDOFF.md`, the full agent log |

## Naming rules

- **Guide pages** use a short lowercase name with no date, because they are kept up to date.
- **Dated records** use `<topic>-<YYYYMMDD>.md`, with the date the work ran. They live in `records/<topic>/`. Records describe what was true at that date, so correct them only by adding a dated note.
- **Protocols** end in `-protocol-<YYYYMMDD>.md` and are written before the run they describe.
- **Archive files** end in `-history-<YYYYMMDD>.md` or `-log-<YYYYMMDD>.md`, with the date they were retired.
- **Run folders** under `results/` keep their original names. Index them in the [experiment index](guide/experiments.md) and never rename them.
