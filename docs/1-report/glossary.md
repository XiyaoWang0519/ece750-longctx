# Glossary

> **Label: IN REPORT.** Main-line document for the final report. Cite numbers from here, checked against the [evidence map](evidence-map.md). See the [documentation map](../README.md) for labels.

## Model and memory

| Term | Meaning |
|---|---|
| **Kimi Linear 48B-A3B** | The project's model. It has 20 KDA linear layers and 7 MLA full-attention layers, and supports a 1,048,576-token context. |
| **Qwen3.5** | The model in the submitted proposal. It is now a historical baseline. |
| **Hybrid model** | A model that mixes linear-attention layers with a few full-attention layers. |
| **KV cache** | The stored keys and values of past tokens. Full-attention layers read it at every step, and it grows with context. |
| **KDA** | Kimi Delta Attention, Kimi's linear-attention layer and a Gated DeltaNet variant. Its state has a fixed size, so it stays on the GPU. |
| **GDN** | Gated DeltaNet, the linear-attention layer in Qwen3.5. |
| **MLA** | Multi-head Latent Attention, Kimi's full-attention layer. It stores history in a compressed latent form. |
| **Compressed KV** | MLA's stored form of the history: a 512-dimensional latent and a 64-dimensional shared key per token. |
| **Absorbed** | An MLA computation that merges the key projection into the query, so attention runs on the compressed history without expanding it. This is the fast GPU-only baseline. |
| **Expanded** | The slower reference path that first rebuilds full keys and values from the compressed history. |
| **BF16 / FP32** | 16-bit and 32-bit floating point. Weights and stored KV are BF16. Attention is computed in FP32 and rounded back to BF16. |
| **Rounding drift** | Logit changes caused only by doing the same sum in a different grouping, then rounding to BF16. |
| **H2D / D2H** | Host-to-device and device-to-host copies, meaning CPU to GPU and GPU to CPU over PCIe. |

## Workload

| Term | Meaning |
|---|---|
| **Prefill** | Processing the prompt before the first new token. Outside the final report's scope. |
| **Decode** | Producing one new token at a time. This is what the project speeds up. |
| **32K, 128K, 512K, 1M** | Context lengths in binary thousands. 512K is 524,288 tokens, and 1M is 1,048,576. The 1M timing prefix has 1,048,544 tokens, which leaves room for the decode steps. |
| **Teacher-forced** | Each step receives a fixed next token, so every path does the same work. Used for timing. |
| **Free-running** | The model's own output feeds the next step. Used for answer quality. |
| **Needle question** | A synthetic question asking for one fact planted in the context. |
| **Two-hop question** | A synthetic question that needs two facts in sequence, such as a person and then their access code. |
| **EOS** | The end-of-sequence token, where generation stops normally. |

## Retrieval

| Term | Meaning |
|---|---|
| **Full history** | Attention covers every past token, with no retrieval approximation. |
| **Block** | A fixed-size group of consecutive history tokens that retrieval selects as a unit. |
| **Microbound** | The fast per-block score used to rank blocks for a query. |
| **fine16** | Microbound ranking at 16-token block granularity. |
| **fine10** | The project's retrieval method: fine16 ranking with a budget of about 10% of the history. |
| **block10, block25, block50** | Earlier coarse retrieval policies from the October 22 pilot, which failed its gate. |
| **Cluster, cluster_centroid** | Qwen-era k-means retrieval, without and with centroid compensation for unselected clusters. |
| **B1, B2, B3** | Qwen baselines: all KV on the GPU, KV on the CPU with a full copy each step, and CPU attention. |

## CPU/GPU split

| Term | Meaning |
|---|---|
| **Split** | Attention in one MLA layer is divided between the CPU and GPU, and the partial results are merged. |
| **CPU share** | The fraction of the attended history computed on the CPU. |
| **Fixed share** | The `fixed` schedule. The CPU takes a configured share. |
| **Two-ended** | The `two_ended` schedule. The CPU claims 2,048-token tiles from the front and the GPU claims tiles from the back until they meet. |
| **Paced split** | The `two_ended_paced` schedule. Same claims, but each GPU claim is sized from the rates measured in the current layer so both sides are predicted to finish together. |
| **Tile** | The unit of history a device claims or moves at once, such as a 16K GPU tile. |
| **Chunk** | The smaller unit each native-kernel thread claims inside a CPU tile. The best full-history setting is 64 tokens. |
| **LSE merge** | Combining partial attention results with their log-sum-exp normalizers. A plain average would give wrong weights. |
| **Async merge** | `split_async_merge`. The CPU result moves through pinned buffers with a non-blocking copy, so the host does not wait for queued GPU work. |
| **Native kernel** | The C and AVX-512 CPU attention kernel in `kvoffload/kimi_cpu_kernel.c`. |
| **Host CPUs** | The cores running the threads that drive the GPU. |
| **CPU team** | The cores running CPU attention. The best setup uses CPUs 6 to 11 for the team and CPUs 0 to 5 for the host. |
| **Balance point** | The split where `CPU compute time = KV transfer time + GPU compute time`. |
| **Run (selected run)** | A stretch of consecutive selected blocks. Fine10's runs are mostly a single 128-token block. Also called a span. |
| **Staging copy (`gather`)** | Fine10 GPU-only packs every selected run into one pinned buffer before the GPU transfer. |
| **Copy team** | `copy_threads`. A native thread team that does the staging copy and other run packing in parallel. |
| **Batched claims** | `batch_spans`. The split's CPU side passes all runs of one claim to the native kernel in one call, instead of one call per run. |

## Prefill terms

| Term | Meaning |
|---|---|
| **Reference prefill** | The original exact prefill path, and the project default. |
| **Flash prefill** | The optional `flash_tiled` backend, which uses PyTorch's fused FlashAttention on history tiles. |
| **Boundary block** | The tile containing newly added tokens, which needs an explicit causal mask. |

## Measurement and gates

| Term | Meaning |
|---|---|
| **Paired round** | One shuffled pass in which every path runs once. Candidates are compared with their control round by round. |
| **Median change** | The median of the per-round percentage changes. It is the figure reported with each gate. |
| **Same-job comparison** | All paths timed in one job. The final report uses these because timing moved between jobs. |
| **Logit distance** | Relative L2 distance between two paths' output logits. It is not an accuracy loss. |
| **Top-1 agreement** | How many steps chose the same most likely token. |
| **p50 / p95** | Median and 95th-percentile latency. |
| **Held out** | Data kept away from fitting and tuning until final evaluation. |
| **Frozen** | Fixed before evaluation, including source, thresholds and inputs. |
| **Regret** | How much slower the chosen configuration was than the measured best. |
| **v3, v5** | Frozen simulator predictors. v3 covers 4K to 128K, and v5 is the expanded version evaluated on November 17. |

### Gate labels

A candidate is compared with its control over all rounds. The final runs use 12 rounds.

| Gate | Condition |
|---|---|
| **Faster** | Faster in every round, with a median reduction above 3% |
| **Small gain** | Faster in every round, with a median reduction of 3% or less |
| **Tie** | Median change within ±1%, without being faster in every round |
| **Slower** | Median change above +1% |
| **Unclassified** | Anything else |

A path can have a large median gain and still be Unclassified. For example, the paced split against fine10 alone at 1M is -11.29% but won 11 of 12 rounds.

**STOPPED_GATE** is a different label from the prefill runs. It means a run stopped itself because a pre-set check failed. It is not a crash.

## Infrastructure

| Term | Meaning |
|---|---|
| **nebula20** | The course GPU server: Threadripper PRO 9945WX, 12 cores, RTX PRO 6000 96 GB. |
| **Rented machine** | A RunPod container used for run 18: the same RTX PRO 6000 96 GB GPU, a 2-socket EPYC 9554 shared with other tenants. |
| **`KIMI_CPU_MAP`** | Maps the probe's CPU numbers 0 to 11, laid out for `nebula20`, to another machine's CPUs. |
| **`gpu-submit`** | The course job queue. It has no help flag, and `gpu-submit --help` queues a job. |
| **Job ID** | The queue's task ID, written by its first eight characters, such as `a71d3a4a`. |
| **Keeper** | A long-lived session that keeps `/dev/shm` run files from being removed. |
| **Project owner** | The team member who set experiment scope and approved waivers during the work. |
