# Documentation map

Start with the [project README](../README.md). The folders are numbered in reading order, and every page opens with a **Label** line that says whether it belongs in the final report.

The report covers **decode acceleration for context that accumulates incrementally**, using the two-ended CPU/GPU split on Kimi Linear. Anything outside that line is labeled Context, Out of scope or Archive.

## Labels

| Label | Folder | Meaning |
|---|---|---|
| **IN REPORT** | [1-report/](1-report/) | The main line. Write the report from these pages and cite numbers only through the [evidence map](1-report/evidence-map.md). |
| **CONTEXT** | [2-context/](2-context/) | Project history and background. Use it for motivation, related work or limitations, not as a reported result. |
| **OUT OF SCOPE** | [3-out-of-scope/](3-out-of-scope/) | Side tracks. **Do not put them in the report.** Kept for history. |
| **ARCHIVE** | [4-archive/](4-archive/) | Original working logs, preserved as written. Numbers may be superseded. |

The experiment index also gives each run a **status** (current, superseded, failed or cancelled). Status says whether a result still stands. The label says whether it belongs in the report. A current result can still be out of scope, as the flash prefill runs are.

## 1-report: IN REPORT

| Page | Use it to |
|---|---|
| [Two-ended CPU/GPU decode](1-report/kimi-two-ended-cpu-gpu-20261123.md) | **Authoritative final record**: method, all 14 runs, configuration |
| [Results-to-evidence map](1-report/evidence-map.md) | Copy a headline number with its source and safe wording |
| [Quality status](1-report/quality-status.md) | Answer-quality tables at 512K and 1M |
| [Glossary](1-report/glossary.md) | Define project terms and gate labels |
| [figures/](1-report/figures/) | README and report figures, with the script that draws them |

## 2-context: CONTEXT

| Page | Use it to |
|---|---|
| [Timeline](2-context/timeline.md) | Follow each phase and why the direction changed. Each phase has a **Report use** column |
| [Experiment index](2-context/experiments.md) | Find any run under `results/`, with its status and report use |
| [related-papers/](2-context/related-papers/) | CS 854 reading review, for the related-work section |
| [cpu-split-first-attempt/](2-context/cpu-split-first-attempt/) | First CPU attention and fixed split (phase 8), the precursor of the final method |
| [1m-quality-diagnosis/](2-context/1m-quality-diagnosis/) | Diagnosis of the failed 1M two-hop question (phase 6), for the limitations section |

## 3-out-of-scope: OUT OF SCOPE

| Folder | Why it is out |
|---|---|
| [flash-prefill/](3-out-of-scope/flash-prefill/) | FlashAttention **prefill** (phase 7). The report covers decode only. |
| [simulator/](3-out-of-scope/simulator/) | Profiling and runtime simulator (phase 9). A planning tool whose speed predictions were replaced by direct same-job measurement. The `make simulator` guide also lives here. |
| [operations/](3-out-of-scope/operations/) | GPU queue incident on `nebula20`, in Chinese with an English translation. Operational, not research. |

## 4-archive: ARCHIVE

| File | Was |
|---|---|
| [readme-history-20261123.md](4-archive/readme-history-20261123.md) | Old root `README.md`, including the Qwen implementation notes |
| [plan-history-20261123.md](4-archive/plan-history-20261123.md) | Old root `PLAN.md` |
| [handoff-log-20261123.md](4-archive/handoff-log-20261123.md) | Old root `HANDOFF.md`, the full agent log |
| [repository-archive.md](4-archive/repository-archive.md) | What the repository archives and how to reproduce older runs |

## Redirect stubs at the top of `docs/`

The six `kimi-*.md` and `repository-archive.md` files directly under `docs/` are **one-line redirects**, not documents. They stay because frozen files under `results/` cite those exact paths. Do not edit them or link to them; follow the link inside to the real page.

## Rules for new pages

- **Put each new page in the folder that matches its label**, and start it with the same `> **Label: ...**` line as its neighbors.
- **Guide pages** (timeline, index, evidence map, glossary, quality status) have short lowercase names with no date, because they are kept up to date.
- **Dated records** use `<topic>-<YYYYMMDD>.md`, with the date the work ran. They describe what was true at that date, so correct them only by adding a dated note.
- **Protocols** end in `-protocol-<YYYYMMDD>.md` and are written before the run they describe.
- **Run folders** under `results/` keep their original names. Index them in the [experiment index](2-context/experiments.md) and never rename or edit them.
