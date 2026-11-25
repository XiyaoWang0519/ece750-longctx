# Faster long-context decoding for Kimi Linear

ECE 750 Group 1 course project. The team presents on December 1, 2026. Keep this repository **private**, as the course requires.

## What this project does

A language model answering over a very long context has to look back at its whole history for every new token. That history, the KV cache, grows with the context. Our model, [Kimi Linear 48B-A3B](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct), nearly fills a 96 GB GPU with its weights alone, so the history has to live in CPU memory.

The usual approach copies the history to the GPU at every step. **We let the CPU and GPU share the work.** The CPU computes attention on the part of the history it already holds, the GPU computes the rest, and the two partial answers are merged.

The report covers **decode acceleration for context that accumulates incrementally**. Prefill is out of scope.

## Main result

![Decode time of the four paths at 512K and 1M context](docs/1-report/figures/final-matrix.png)

Median time for 16 decode steps, from one job (`82f62bc9`) on an idle server that timed every path in the same 12 shuffled rounds on one RTX PRO 6000 96 GB:

| Path | 512K | vs fastest GPU-only | 1M | vs fastest GPU-only |
|---|---:|---:|---:|---:|
| Fastest GPU-only | 1,737.1 ms | | 2,910.0 ms | |
| Fine10 retrieval alone | 1,169.5 ms | -32.67%, 12/12 | 1,783.7 ms | -38.71%, 12/12 |
| **CPU/GPU split, full history** | **1,559.8 ms** | **-10.33%, 12/12** | **2,503.6 ms** | **-14.00%, 12/12** |
| **Fine10 + paced split** | **1,075.4 ms** | **-38.07%, 12/12** | **1,582.6 ms** | **-45.64%, 12/12** |

`12/12` means the path was faster in 12 of 12 paired rounds. Each percentage is the median of the per-round changes, so it differs slightly from the ratio of the two medians shown. Before quoting a number, check the [results-to-evidence map](docs/1-report/evidence-map.md).

- **Full-history split.** Uses no retrieval approximation. Its logits differ from GPU-only by 1.6% to 2.0%, against 1.3% to 1.7% from regrouping the same GPU-only sum.
- **Fine10 + paced split.** The fastest path. It attends to about 10% of the history, and its logits differ from GPU-only by 4.2% to 8.3%. Most of its gain is retrieval: over fine10 alone, the split adds 7.98% at 512K and 11.29% at 1M, where it won 11 of 12 rounds.
- **Two optimizations on fine10.** In the table above, fine10 packs its selected blocks on one host thread, and the split's CPU side calls its kernel once per selected block. Spreading the copy over four threads and passing each CPU claim to the kernel in one call were both Faster in every pairing. With both, in a later job on the same idle server, fine10 with the paced split took 935.6 ms at 512K and 1,279.0 ms at 1M: 45.91% and 56.07% faster than full-history GPU-only, and 9.05% (12/12) and 11.01% (11/12) faster than optimized fine10 GPU-only. On a rented machine with a much slower CPU team, the split was 4.4% to 4.6% slower than optimized fine10 GPU-only. See [section 15](docs/1-report/kimi-two-ended-cpu-gpu-20261123.md#15-parallel-copy-and-batched-cpu-claims).
- **Earlier figures.** A November 23 run of the same matrix reported 4.33% and 11.46% for the split, 5.77% and 10.37% for fine10 and 13.63% and 23.08% for the combination. It ran while another user's CPU job was visible on the server, and fine10 spends most of its time in a host copy. Those figures are superseded.
- **Answer quality.** All four tested paths answered 24 of 24 synthetic questions correctly at 128K. At 512K and 1M, none of the faster paths answered fewer questions than GPU-only decode on 24 synthetic questions per length, and the exact split matched GPU-only on every question. At 512K every path scored 23/24. At 1M, GPU-only and the exact split scored 15/24 and both fine10 paths 16/24. The low 1M score comes from two-hop questions, where GPU-only itself answered 3 of 12.
- **Quality limits.** Each length uses one passage, the 1M passage repeats part of the corpus, and 24 questions cannot rule out a small loss. Full tables are on the [quality status page](docs/1-report/quality-status.md).

## How the system works

![Which part of the history the GPU and the CPU compute in each of the four paths](docs/1-report/figures/decode-methods.png)

Each row is one decode path, and each bar is the history from the oldest token to the newest. The figure is a schematic: the fine10 block positions are illustrative.

1. **Placement.** Model weights and the fixed-size state of the 20 KDA linear layers stay on the GPU. Only the compressed history of the 7 MLA full-attention layers lives on the CPU.
2. **Two-ended claiming.** In each MLA layer, the CPU works through the history from the front and the GPU from the back until they meet. No CPU share is configured, so the balance point is found at run time.
3. **Asynchronous merge.** The CPU's partial result reaches the GPU through a non-blocking copy, so the host does not wait for queued GPU work.
4. **Native CPU kernel.** A C and AVX-512 kernel runs the CPU side 2.85 times as fast as PyTorch at six threads in the same run.
5. **Optional retrieval.** Fine10 picks about 10% of the history for each query. The split can run on that selected set too.

The best use of the server's 12 cores is six for CPU attention and six for the host threads that drive the GPU. New terms are defined in the [glossary](docs/1-report/glossary.md).

## Where to read next

The documentation is split by whether it belongs in the final report. Every page opens with its label.

| Folder | Label | Contents |
|---|---|---|
| [docs/1-report/](docs/1-report/) | **In report** | Final record, evidence map, quality status, glossary, simulator methodology, 1M two-hop diagnosis, figures |
| [docs/2-context/](docs/2-context/) | Context | Timeline, experiment index, related papers, first CPU split |
| [docs/3-out-of-scope/](docs/3-out-of-scope/) | **Out of scope, not in the report** | Flash prefill, queue incident |
| [docs/4-archive/](docs/4-archive/) | Archive | Original working logs |

| If you want to | Read |
|---|---|
| Find any document | [Documentation map](docs/README.md) |
| Write a number into the report | [Results-to-evidence map](docs/1-report/evidence-map.md) |
| Read the full final record | [Two-ended CPU/GPU decode](docs/1-report/kimi-two-ended-cpu-gpu-20261123.md) |
| Check answer quality at 512K and 1M | [Quality status](docs/1-report/quality-status.md) |
| Look up a term | [Glossary](docs/1-report/glossary.md) |
| Understand how the project got here | [Project timeline](docs/2-context/timeline.md) |
| Look up one experiment | [Experiment index](docs/2-context/experiments.md) |

## Reproduce

Run these from the repository root. The first two need Python with NumPy and no GPU.

Recompute the final summaries from the raw logs:

```bash
python -m analysis.kimi_merge_probe results/kimi-final-matrix-r2-20261124/result/measure-512k.jsonl --output /tmp/summary-512k.json
```

```bash
python -m analysis.kimi_merge_probe results/kimi-final-matrix-r2-20261124/result/measure-1m.jsonl --output /tmp/summary-1m.json
```

Build the portable workload simulator from a committed checkout ([guide](docs/1-report/simulator/kimi-workload-simulator.md)):

```bash
make simulator
```

Run the test suite, which also needs PyTorch and the packages in `requirements.txt`:

```bash
PYTHONPATH=.:tests python -m unittest discover -s tests -p 'test_*.py'
```

A new GPU measurement needs the course server, the `gpu-submit` queue, the model weights and the prefix tensors, which are not in this repository. The configuration is in [Using the new paths](docs/1-report/kimi-two-ended-cpu-gpu-20261123.md#using-the-new-paths), and the archive rules are in [Repository archive](docs/4-archive/repository-archive.md).

## Repository layout

| Folder | Contents |
|---|---|
| `kvoffload/` | Offload, retrieval, split and native CPU kernel code |
| `bench/` | Experiment runners |
| `analysis/` | Summaries, simulators and paired statistics |
| `accuracy/` | Question generation and answer scoring |
| `tests/` | Unit and GPU tests |
| `scripts/` | Job scripts and helpers |
| `examples/` | Simulator example inputs |
| `results/` | Frozen run evidence. **Do not rename or edit.** |
| `docs/` | Project documentation, grouped by report label. Start at [docs/README.md](docs/README.md) |
