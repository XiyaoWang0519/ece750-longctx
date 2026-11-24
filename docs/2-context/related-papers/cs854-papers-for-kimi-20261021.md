# CS 854 readings and the Kimi Linear experiment

> **Label: CONTEXT.** Background or project history. Use it for motivation, related work or limitations, not as a reported result. See the [documentation map](../../README.md) for labels.

Review date: 2026-10-21. Sources include the instructor's Fall 2026 reading list, the paper discussions visible on Piazza while signed in, and the original papers below. The novelty of the proposed directions remains to be checked.

Archive note, 2026-11-01. This document records the research assessment and proposed experiments as of October 21. The course links were not rechecked for the archive. Subsequent absorbed MLA, fine10 and 1M results are documented in the [execution plan](../../4-archive/plan-history-20261123.md) and [archive notes](../../4-archive/repository-archive.md).

## Sources and course coverage

- The [instructor's reading list](https://github.com/hongzhangblaze/CS854-F26) gives the schedule. Only discussions already observed on Piazza are identified as having taken place.
- Piazza: FlexGen [@8](https://piazza.com/class/mu1teo96lgv2cp/post/8) ,KVCache Cache in the Wild [@6](https://piazza.com/class/mu1teo96lgv2cp/post/6) ,PagedAttention Q&A [@7](https://piazza.com/class/mu1teo96lgv2cp/post/7) ,Sarathi-Serve [@9](https://piazza.com/class/mu1teo96lgv2cp/post/9) ,MuxWise [@10](https://piazza.com/class/mu1teo96lgv2cp/post/10) ,AlpaServe [@12](https://piazza.com/class/mu1teo96lgv2cp/post/12) ,LoongServe [@13](https://piazza.com/class/mu1teo96lgv2cp/post/13).
- InfiniGen is listed as required under Dec 1 / Other Important Topics on the list; DeepSeek-V3 is optional; CacheGen is optional. CacheBlend is listed as required under Nov 24. Class discussion of these is unconfirmed.

## Papers most relevant to the experiment

### 1. InfiniGen and selective retrieval

[Original paper](https://arxiv.org/abs/2406.19707), the focus is on Section 3.2, 4.2, 4.3.

The paper uses the rehearsal of the input of the previous layer and the partial query weights and partial key cache of the next layer to predict important tokens and selectively load CPU KV in advance. It has also discussed and designed the adjustment of loading quantity according to layers and according to queries. Therefore, "selective transfer", "pre-fetching" and "dynamic budget" themselves cannot be considered as our novelty claims.

Applicable: low-cost importance prediction, early-layer pre-start transfer, and load set selection based on prediction scores. Issues with migrating to Kimi: not a continuous full attention layer; MLA caching across heads is shared, with independent RoPE items; indexing must be sufficiently small; head set intersections may expand. The original paper also allowed CPU pool management-based elimination; if we retain the complete BF16 CPU history, we should clearly state that this is a difference in experimental design, rather than implying the original system will never eliminate it.

### 2. DeepSeek-V3 and V2 as MLA baselines

[V3, Course optional](https://arxiv.org/abs/2412.19437), focus Section 2.1.1; [V2, Supplementary tracking, independent item](https://arxiv.org/abs/2405.04434) in the non-course list, focus Section 2.1.2–2.1.3.

V2 explicitly provides weight absorption, so there is no need to explicitly reconstruct K/V for the complete historical data. It is an existing MLA inference method, not our new contribution. First implement and verify an effective complete MLA offload baseline, then compare selective paths.

The candidate selector can be derived from equivalent scoring methods such as MLA: content item q_C^T W_UK c, which can be written as (W_UK^T q_C)^T c, plus the position term q_R^T k_R. This is a design derivation, not a method that has already been implemented. It cannot be replaced by true relevance solely by latent Euclidean distance without query/head projection. Kimi's normalization, scaling, projection shape, and BF16 rounding must be implemented according to the actual model.

### 3. FlexGen and overlapping CPU/GPU transfers

[Original paper](https://proceedings.mlr.press/v202/sheng23a.html). Piazza @8 emphasizes reusing layers of weights across batches and scheduling tensors between GPU/CPU/disk, with the goal of offline throughput.

Leveraging data flow planning, layered memory and pipeline overlap; our constraints are single request decode latency, weights/KDA in GPU, BF16 KV, not directly using its large batch, weight offloading, 4-bit route, nor referencing its throughput acceleration as the project's expectation.

### 4. PagedAttention and physical block management

[Original paper](https://arxiv.org/abs/2309.06180). Borrowing fixed blocks, logical to physical mapping, slot reuse. Paging mechanism reduces fragmentation, but does not automatically identify related historical locations or reduce the historical positions that need to be calculated.

Piazza @7 discussed which requests to suspend when memory is insufficient, focusing on memory release, recovery cost, and fairness; the professor responded with a link to KVCache Cache in the Wild. We can apply the idea of separating mechanisms/strategies for block store and cache policy, without mislabeling the request suspension strategy as a token selection algorithm.

### 5. Studying cache policies with KVCache Cache in the Wild

[Original paper](https://www.usenix.org/conference/atc25/presentation/wang-jiahao). The original scenario is the KV reuse and elimination between requests; Piazza @6 emphasizes the differences in life cycles among different load categories.

The method of borrowing, first measuring access distribution and then designing the strategy: record the MLA layer, generation step, reuse block selection of task classes, reuse distance, miss bytes and cost, compare LRU with cost-aware strategies. The conclusion of the original cross-request cannot be directly taken as evidence of locality of token blocks within a single request.

## Additional references

- [Sarathi-Serve](https://arxiv.org/abs/2403.02310): chunked prefill and budget. Piazza @9 special note: small chunks will increase the repeat access history and kernel launch. We can measure prefill chunk size. A new method needs a contribution beyond chunking, and stall-free batching with multiple requests needs its own test on batch 1.
- [LoongServe](https://arxiv.org/abs/2404.09526): Pre-arrange KV placement, logical unified cache pool, and phased design; its ESP and migration mechanism depend on multiple GPUs and cannot be directly ported to single-card benefits.
- [MuxWise Classroom Discussion](https://piazza.com/class/mu1teo96lgv2cp/post/10): Phase differences, resource competition and goodput; SM allocation is not the core of KV retrieval for current single requests.
- [CacheBlend](https://arxiv.org/abs/2405.16444): Cross-text block caching fusion and selective recomputation, primarily addressing RAG prefill/TTFT, rather than the historical KV selection for each decoding step. KDA's historical state dependencies require verification for arbitrary concatenation and reuse of mixed models.
- [CacheGen](https://arxiv.org/abs/2310.07240): Cache encoding and stream context loading. Currently fixed BF16, no additional lossy KV compression; cannot equate MLA native compression with the transmission encoding of this paper.
- [AlpaServe Classroom Discussion](https://piazza.com/class/mu1teo96lgv2cp/post/12): Statistical reuse of multiple models and multiple GPUs, which is currently lower when a single card and a single model are directly associated.

## Research questions and order of validation

Research question: Under a fixed GPU memory budget, can a compact index over compressed MLA history select blocks and overlap prefetch with the preceding KDA/MLP computation? The proposed test compares the quality–latency trade-off against efficient full offload and an InfiniGen-style adaptation.

1. First establish a complete BF16 offload baseline with MLA absorption to verify the numerical values and task quality.
2. Upper limit experiment on block selection: In a short controllable context, use full attention to score and select blocks. The block selection calculation of oracle is not considered deployable performance; the quality upper limit does not equal the achievable TPS.
3. If quality is feasible, then test the compression space selector, head-by-head selection/sharing of block sets, and block size; include the cost of index construction, CPU/GPU metadata, and scratch usage.
4. Compare the demand fetch, ordinary early pre-fetch, and KDA interval early prediction and pre-fetch of the same selector. The early prediction query is still not precise, and lead time, false positive rate, and residual waiting need to be measured; it cannot be assumed that KDA calculation is sufficient to cover 1M movement.
5. Finally compare GPU cache strategy and merge end-to-end quality, decode TPS/P50/P95, TTFT, H2D bytes, hit rate and prefetch additional traffic. Fixed weights, BF16, chunking, GPU total budget and task input.

Among the existing 1M trace, 36.6% of the expanded, 44.9% of attention/casts, and 17.3% of H2D are the current reference implementation's GPU activity distribution. After improving the exact baseline, it must be measured again; it cannot be extrapolated to the speed gains of the new method.
