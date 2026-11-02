# CS 854 论文与 Kimi Linear 主实验的对应关系

核查日期：2026-10-21。范围为教授的 Fall 2026 阅读清单、已登录 Piazza 中可见的论文讨论，以及下列原始论文。此记录不是全领域的新颖性检索，不证明候选方向尚无人发表。

2026-11-01 归档说明：本文保留 10 月 21 日的研究判断与待验证设计，不代表当前实现状态，也未重新核查课程链接。后续 absorbed MLA、fine10 和 1M 实验进展以 [执行计划](../PLAN.md) 及 [归档说明](repository-archive.md) 为准。

## 来源与课堂状态

- [教授阅读清单](https://github.com/hongzhangblaze/CS854-F26)。区分排课与实际讨论，不把未来阅读写成已经讲过。
- 已实际读取 Piazza：FlexGen [@8](https://piazza.com/class/mu1teo96lgv2cp/post/8)、KVCache Cache in the Wild [@6](https://piazza.com/class/mu1teo96lgv2cp/post/6)、PagedAttention 问答 [@7](https://piazza.com/class/mu1teo96lgv2cp/post/7)、Sarathi-Serve [@9](https://piazza.com/class/mu1teo96lgv2cp/post/9)、MuxWise [@10](https://piazza.com/class/mu1teo96lgv2cp/post/10)、AlpaServe [@12](https://piazza.com/class/mu1teo96lgv2cp/post/12)、LoongServe [@13](https://piazza.com/class/mu1teo96lgv2cp/post/13)。
- InfiniGen 在清单的 Dec 1 / Other Important Topics 下列为 required；DeepSeek-V3 为 optional；CacheGen 为 optional。CacheBlend 列在 Nov 24，required。未据此宣称这些已在课堂讨论。

## 最值得使用的论文

### 1. InfiniGen：最直接的相关工作和比较对象

[原论文](https://arxiv.org/abs/2406.19707)，重点 Section 3.2、4.2、4.3。

论文用前一层的输入与下一层的部分 query 权重、部分 key cache 做 rehearsal，预测重要 token，提前选择性加载 CPU KV。它也已经讨论并设计了按层、按 query 调整加载数量。因此，“选择性搬运”“提前预取”“动态预算”本身均不能作为我们的新颖性主张。

可借用：低成本 importance prediction、提前一层启动搬运、按预测分数决定加载集合。迁移到 Kimi 的问题：不是连续的全 attention 层；MLA 缓存跨 head 共享，带独立 RoPE 项；索引必须足够小；head 集合并集可能膨胀。原论文还允许 CPU pool 的管理性淘汰，我们若保留完整 BF16 CPU 历史，应明确这是实验设计的差别，不说原系统永远不淘汰。

### 2. DeepSeek-V3 + V2：MLA 基线与选择空间

[V3，课程 optional](https://arxiv.org/abs/2412.19437)，重点 Section 2.1.1；[V2，补充追溯，非课程清单中的独立条目](https://arxiv.org/abs/2405.04434)，重点 Section 2.1.2–2.1.3。

V2 明确给出 weight absorption，无须为完整历史显式重建 K/V。它是现有 MLA 推理方法，不是我们的新贡献。先实现并校验有效的完整 MLA offload 基线，再比较 selective 路径。

可以从 MLA 等价打分推导候选选择器：内容项 q_C^T W_UK c，可写成 (W_UK^T q_C)^T c，加独立 q_R^T k_R 的位置项。此为设计推导，不是已经实现的方法。不能只用未经 query/head 投影的 latent 欧氏距离替代真正相关性。Kimi 的归一化、缩放、投影形状及 BF16 舍入须以实际模型实现为准。

### 3. FlexGen：CPU/GPU 数据流与搬运重叠

[原论文](https://proceedings.mlr.press/v202/sheng23a.html)。Piazza @8 强调跨 batch 复用一层权重以及在 GPU/CPU/disk 间安排张量，其目标偏离线吞吐。

借用数据流规划、分层内存及流水重叠；我们的约束是单请求 decode 延迟、权重/KDA 在 GPU、BF16 KV，不直接照用其大 batch、权重卸载、4-bit 路线，也不引用其吞吐加速作为本项目预期。

### 4. PagedAttention：物理块管理与选择策略分离

[原论文](https://arxiv.org/abs/2309.06180)。借用固定块、逻辑到物理映射、slot 复用。分页机制减少碎片，并不自动识别相关历史或减少需要计算的历史位置。

Piazza @7 围绕内存不足时暂停哪个请求讨论释放内存、恢复成本和公平性；教授回复链接到 KVCache Cache in the Wild。我们可将“机制/策略分开”的思路用于 block store 与 cache policy，而不将请求暂停策略误称为 token 选择算法。

### 5. KVCache Cache in the Wild：缓存策略的研究方法

[原论文](https://www.usenix.org/conference/atc25/presentation/wang-jiahao)。原场景为请求之间的 KV 复用与淘汰；Piazza @6 强调不同负载类别的生命周期差别。

借用先测访问分布再设计策略的方法：记录 MLA 层、生成步、任务类别的选块重用、reuse distance、miss 字节和代价，比较 LRU 与成本感知策略。原文跨请求的结论不能直接当成单请求内部 token 块存在局部性的证据。

## 有参考价值但不作为主线

- [Sarathi-Serve](https://arxiv.org/abs/2403.02310)：chunked prefill 与预算。Piazza @9 特别提示小 chunk 会增加反复访问历史和 kernel launch。我们可测 prefill chunk 大小，但不能因已使用 chunking 宣称新方法，也不能假定多请求 stall-free batching 在 batch1 上同样受益。
- [LoongServe](https://arxiv.org/abs/2404.09526)：提前安排 KV 放置、逻辑统一缓存池，以及分阶段设计；其 ESP 和迁移机制依赖多 GPU，不能直接移植成单卡收益。
- [MuxWise 课堂讨论](https://piazza.com/class/mu1teo96lgv2cp/post/10)：阶段差异、资源竞争与 goodput；SM 分配不是当前单请求 KV 检索的核心。
- [CacheBlend](https://arxiv.org/abs/2405.16444)：跨文本块缓存融合与选择性重算，主要解决 RAG prefill/TTFT，不是每步 decode 的历史 KV 选择。KDA 的历史状态依赖使混合模型的任意拼接复用另需验证。
- [CacheGen](https://arxiv.org/abs/2310.07240)：缓存编码与流式上下文加载。当前固定 BF16、不做额外有损 KV 压缩；不能把 MLA 原生压缩等同该论文的传输编码。
- [AlpaServe 课堂讨论](https://piazza.com/class/mu1teo96lgv2cp/post/12)：多模型、多 GPU 的统计复用，当前单卡单模型直接关联较低。

## 候选研究问题与验证顺序

候选问题：在 KDA/MLA 混合架构中，能否用小型压缩空间索引选择 MLA 历史块，利用前置 KDA/MLP 的计算时间预取，在固定 GPU 内存预算下获得优于高效完整 offload 及 InfiniGen-style 适配方案的质量—延迟权衡？这是待验证假设。

1. 先建立带 MLA absorption 的完整 BF16 offload 基线，验证数值与任务质量。
2. 做块选择的上限实验：短可控上下文中用完整 attention 打分选块。oracle 的选块计算不计为可部署性能；质量上限不等于可实现 TPS。
3. 若选择质量可行，再测压缩空间 selector、逐 head 选择/共享块并集、分块大小；计入索引构建成本、CPU/GPU 元数据与 scratch 占用。
4. 比较同一选择器的 demand fetch、普通提前预取、利用 KDA 间隔提前预测并预取。提前预测的 query 尚不精确，需测 lead time、误取率、残余等待；不能假定 KDA 计算足以覆盖 1M 搬运。
5. 最后比较 GPU 缓存策略，并合并端到端质量、decode TPS/P50/P95、TTFT、H2D 字节、命中率及预取额外流量。固定权重、BF16、chunking、GPU 总预算和任务输入。

现有 1M trace 中的 36.6% 展开、44.9% attention/casts、17.3% H2D 是当前参考实现的 GPU 活动分布。改良 exact 基线后须重新测量，不能外推为新方法的速度收益。
