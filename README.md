# ECE 750 Group 1：Kimi Linear full-attention KV 卸载

[2026-11-17 实验报告与第 23、30 步诊断进度](docs/kimi-simulator-experiment-20261117.md)。冻结独立验收已完成。Decode 有 784/792 个配置通过，prefill 与上传全部通过。

本地开发入口（2026-11-15）：[workload simulator使用说明](docs/kimi-workload-simulator.md)。已接入冻结训练成本模型，支持FIFO请求排队及prefill/upload/decode时间线；仅使用训练轨迹，开发测试通过。冻结成本模型的验收结果及适用范围见上方报告。

训练改进实验（2026-11-15）：[相对耗时候选与2%–3%分辨边界](docs/kimi-delta-simulator.md)。只用训练数据完成分组嵌套验证；尚未证明小幅收益分辨能力，未替换冻结模型或服务器验收。

最新 [真实整模型并发与独立分工验收](docs/kimi-concurrent-20261104.md)（11月4日）：持久CPU worker已接入真实48B模型。冻结预测器在24K/96K、72条未参与拟合的路径上全部通过，最大p50误差7.20%、p95误差6.54%、32步总耗时误差6.93%；12组决策最大损失1.54%，串并行联合选择最大损失0.0501%。36组独立串并行logits逐bit一致。修复了profiler对后续计时的持续污染，最终校准/验证完全隔离profiler。入口[`simulator-inputs.json`](results/kimi-concurrent-20261104/simulator-inputs.json)，限当前4K–128K、full/fine10、BF16 batch1、固定全局share及实测split执行路径；不外推1M或任意调度。默认不变。以下保留历史阶段记录。

最新 [profiling充分性与独立验收](docs/kimi-simulator-proof-20261103.md)（11月4日）：冻结真实Q/KV/完整decode状态，完成真实4K–128K校准和64K独立盲测；联合模型p50最大误差5.51%、p95最大4.87%，分工排序正确。42组跨进程诊断一致；并发波动经等待策略、执行顺序及内部线程绑核对照归因。115,416个正式样本与约6GB张量已归档，入口为[`simulator-inputs.json`](results/kimi-simulator-proof-20261103/simulator-inputs.json)。两个单层变体仍未过门槛，不宣称任意并发与硬件等价。默认不变、未跑1M。以下保留历次记录。

最新 [simulator profiling完整数据](docs/kimi-simulator-profile-20261103.md)：已完成≤128K组件/8K真实模型范围的61,950个计时样本、90组阶段时间线、10个trace，含独立进程复测、权重常驻、实际selector布局和原始logits。覆盖/数据校验完成，但部分组件和并发的跨运行稳定性不足，不能宣称硬件等价simulator已具备；默认和kernel保持不变，未跑1M。

最新 [CPU MLA / split 与隔离 profiling](docs/kimi-cpu-split-20261103.md)：已实现显式 CPU/GPU 分区和 LSE 合并；86 项服务器测试、12 个 CUDA oracle 组件检查、真实 48B 的 512+4 teacher-forced 检查完成。实际串行 adapter 的 held-out 最大预测误差 8.49%，packed 并发不稳定使全局成本门槛失败，未自动选择分工或更换默认。无整模型提速/答案质量结论，未重启 1M。

最新[128K组合验证](docs/kimi-prefill-fine10-combo-20261103.md)通过：reference/full与Flash/fine10均12/12正确且正常停止，512输出上限；配对总耗时中位加速2.260×（含prefill、索引上传与生成），全程峰值allocated约92.50/92.49GiB。限本批合成题，未重启1M、未更换默认。


最新[512-token单题复查](docs/kimi-prefill-stop512-20261103.md)：原128K截断题reference在367 token正常答完，Flash仍245 token，均正确且EOS正常；与上轮logits/生成前缀一致，确认原题是256-token上限导致截断。原矩阵STOPPED_GATE记录保留，1M未重启。


最新[32K/128K多题质量结果](docs/kimi-prefill-quality-20261103.md)：双方每档答案评分均12/12；32K通过，128K因reference一题达到256-token上限而STOPPED_GATE，Flash全部正常停止。未观察到Flash答案评分回退；prefill配对中位加速约1.415×/2.366×。默认reference不变，1M未重启。下文保留历史阶段记录。


课程要求代码不要放公开仓库，这个仓库请建成 **private**（GitHub 私有或 git.uwaterloo.ca）。

## 当前执行计划（2026-11-03）

主实验已切换到 **Kimi Linear 48B-A3B，BF16，单张 RTX PRO 6000 96 GB，batch 1**。完整范围、已完成证据和下一步见 [执行计划](PLAN.md)。Qwen 保留为历史 baseline。

最新真实 1M 同轮对比：完整 absorbed 基线 4.32 token/s，fine10 7.89 token/s，decode 约提速 1.83 倍，应用层 KV 搬运量减少约 90%。四道近 1M 合成题两种方法均为 3/4，**质量门槛未通过**；不能宣称普遍无损。约 110 分钟的共同 prefill、重置和索引上传未包含在 decode 提速中。

CPU 搬运和 Kimi compressed-latent CPU attention 均已实现；可显式启用 `decode_backend="split"` 和固定 `split_cpu_share`，支持 full/fine10 的选中集合，权重/KDA 保持 GPU。短上下文分区/合并正确性已验证，整模型执行仍为串行；自动模型加载校准、并发整模型收益未完成。原设计要求加载时校准，不要求每 token 在线调度；fine10 仍是 query-dependent 选块、固定约 10% 预算。

2026-11-03 已完成[失败题输入重建与短文本诊断](docs/kimi-twohop-diagnostic-20261103.md)：四个原 1M prompt 哈希全部匹配；两道 two-hop 题、两种事实顺序的四个短 prompt，在真实 checkpoint 的 native/absorbed 后端各为 4/4。短文本可以答对，尚不能判定原 1M 失败属于远距检索、组合还是共同推理路径；下一项是原 passage 的 two-hop 复现与单跳对照。原 1M 质量门槛仍未通过。

同日后续：[原 1M passage 单跳对照](docs/kimi-singlehop-1m-20261103.md)在用户允许下先取消，最后记录 prefill 307200 token、0 条质量结果，归因仍待完成。[Flash prefill 候选](docs/kimi-prefill-flash-20261103.md)已实现并通过同卡组件探针：8K/32K 历史的 MLA 组件配对中位提速 1.30×/2.74×，不是整模型或真实 1M prefill 提速。默认参考路径保持不变，整模型质量和显存验证尚未完成。

最新[整模型验证](docs/kimi-prefill-model-20261103.md)：16K 预算首题（实际 15011 token）两种 prefill 均答对且无 OOM，单次耗时 5.212→3.877 秒；逐位置 logits 差异最高 5.612%，触发预设 5% 门槛。已停止扩大实验，32K/128K 尚未运行，默认仍为 reference。

后续[同输入数值归因](docs/kimi-prefill-drift-20261103.md)已完成六组实卡对照：旧版重复 logits 完全一致；不使用 Flash 的候选 FP32 分块/合并路径也达到 5.455% 差异，保留短前缀原路径仍有 5.129%。六组答案和九个采样位置 top-1 均一致；概率分布差异真实存在，不能据此宣称无损。原 5% 门槛和默认 reference 保留，未重启 1M。

进一步的[边界/合并拆分](docs/kimi-prefill-factorial-20261103.md)已完成：35 个固定 Q/K/V 探针及六组整模型运行表明，边界归一化与合并都能独立改变 BF16 舍入和最终 logits；短前缀替换也有独立贡献。六组答案/top-1 一致，但 raw L2 更低的替代方案反而可能有更大的概率差异，未据此更换默认实现。

之后冻结补充配对评测、归档可复现版本与结果；团队分工和实验规模待确定。源码、测试与可审计实验记录现已分批归档；提交范围与复现方法见 [归档说明](docs/repository-archive.md)。已提交 proposal 保留原样。下述旧实现说明按其历史环境阅读，不作为当前 Kimi 待办或当前实验状态。

## 历史选型与实现记录

## 主实验模型（2026-10-20）

**已确定：moonshotai/Kimi-Linear-48B-A3B-Instruct，BF16，单张 RTX PRO 6000 96 GB，batch 1。** 固定 revision `e1df551a447157d4658b573f9a695d57658590e9`；矩阵和压缩 MLA KV 保持 BF16，原有 FP32 decay 参数和 KDA 状态保持 FP32。主实验研究 KDA + 全局 MLA 混合模型的 full-attention KV 卸载，不卸载模型权重。

真实模型已完成 1,048,576 总 token 的容量/数值稳定性验证；独立生成测量为 32K 16.95、128K 6.90、512K 2.00、1M 1.03 token/s。PyTorch 峰值 allocated 为 92.50 GiB。数据见 `results/kimi-capacity-preparation-20261019/decode-tps/summary.json`。这些结果来自精确全历史 CPU KV 卸载参考实现，不能作为原生 serving 性能、长上下文任务准确率或优化加速收益证据。

下一步先对 1M prefill/decode 的 KV 搬运、MLA latent 展开、attention、KDA、MLP/MoE 与主机调度开销做实测归因，再决定优化方法。原 Qwen GQA 聚类/检索实现不能直接当作 Kimi MLA 实现使用。下述旧选型及准备状态仅保留为历史记录。

## 历史选型与容量探针准备（2026-10-19，已由上述主实验决定替代）

**当前已授权的下一步：Kimi Linear BF16 单卡容量验证，尚未定为主实验。** 固定官方 revision `e1df551a447157d4658b573f9a695d57658590e9`，矩阵权重与 MLA 缓存均为 BF16，保留 checkpoint 的 FP32 decay 参数和 FP32 KDA 状态；所有权重、KDA 状态驻留 GPU，压缩 MLA 缓存放 CPU，分块展开并对全部因果可见 token 做精确 attention。先做 SM120/FLA kernel 预检查和短上下文 dense 输出对照，再沿同一条持续增长的缓存逐级测到 1,048,576 个总 token（含生成 token）。这是容量与数值稳定性探针，不能当作长上下文准确率或速度收益证据。

实现与入口：`kvoffload/kimi_capacity.py`、`bench/kimi_capacity_probe.py`、`scripts/kimi_capacity_job.sh`。CUDA 任务必须经课程 `gpu-submit` 提交；共享目录和 quota 核实前不下载约 98 GB 的权重。`scripts/prepare_kimi_checkpoint.py` 会在下载前检查实际剩余 quota 和磁盘，并将权重直接保存到目标目录以避免双份缓存。`tests/test_kimi_capacity.py` 与 `--cpu-smoke` 仅验证缩小随机 CPU 模型，不能证明真实 checkpoint 在 96 GB 上通过。结果写独立 JSONL；只有真实 CUDA checkpoint 完成 1M 才能输出 `real_checkpoint_1M_pass=true`。一次性编排入口为 `scripts/kimi_capacity_sequence.py`：完整下载后经队列先跑 4K，通过后才跑长上下文，失败即停、不自动重投。当前准备状态及实卡预检查证据位于 `results/kimi-capacity-preparation-20261019/`。 真实 BF16 4K + 32 步生成已通过；1M 结果仍需查看长实验日志。数值基准使用 `--sdpa-math`：同一分块方式下比较原生与卸载整模型，并对 7 个真实 MLA 层单独强制跨 KV tile 验证；单个有界 KV tile 复用原生 SDPA。原生模型自身的整段/分块 BF16 输出存在差异，正式对照必须匹配 prefill 分块，不能将其归为卸载误差。 生成 TPS 可使用 `--measure-decode --decode-steps 80 --decode-warmup 16` 单独测量：排除 prefill/预热/日志和逐 token 显存查询，CUDA 同步墙钟包含采样、forward 与 CPU KV 搬运，报告 64 个 decode step 的 TPS、原始延迟、P50/P95。在总长度 1M 时计时覆盖最后 64 个位置，保持在官方窗口内。当前运行进程未增加计时；`scripts/kimi_decode_tps_job.sh` 的独立冻结副本已排在其后，当前 1M 未通过时该后续任务会停止而不加载模型。计划与队列 ID 见 `results/kimi-capacity-preparation-20261019/decode-tps/plan.json`。

已选的集成候选为 **Qwen/Qwen3.8-27B，BF16，纯文本、单 GPU、batch 1**，目标机器为课程分配的 RTX PRO 6000 Blackwell 96 GB。主实验模型与工作负载正在重新筛选，范围包括 GLM、DeepSeek、Llama、Mistral，不受现有 Qwen 实现限制。保留 Qwen3.5-2B 做调试、Qwen3.5-9B 的关键对照与已有结果。Qwen3.5-27B 不列入必做矩阵。

**容量动机复审：** 上述是已选的集成模型，主实验工作负载尚未最终确定。27B BF16、单请求、256K 的常驻部分约 66.24 GiB，很可能完整驻留 96 GB 卡，不能仅凭这一配置声称卸载是运行所必需。更大 MoE 的 KV 未必更大：Qwen3.5-35B-A3B 在 256K 仅需 5 GiB KV，122B-A10B 仅需 6 GiB；122B 的 BF16 权重本身约 227.45 GiB，仅卸载 KV 无法使其装入。候选容量工作负载为 27B 的更长上下文（需要验证原生 256K 之外的位置编码与准确率），或多个原生 256K 会话（需要扩展现有 batch-one 实现）。尚未承诺实施其中任何一条，也未启动正式实验。

**本轮筛选约束：** 保留 DeltaNet、没有原生稀疏 attention，并在官方支持的上下文内形成 96 GB 单卡的 KV 容量压力。不将 Qwen 的 1M 扩展作为默认实验前提。此前筛选的 DeepSeek-R1-Distill-Llama-70B 不含 DeltaNet，不再是满足本轮条件的主实验候选；历史计算保留在 `results/open-model-screen-20261019/screen.json`。

**DeltaNet 家族候选：** GLM-5.3-Flash 的 34 个 KDA 层搭配 11 个原生 DSA 层，不满足无原生稀疏 attention 的条件。Kimi-Linear-48B-A3B-Instruct 使用 20 个 KDA 层和 7 个全局非稀疏 MLA 层，官方支持 1,048,576 tokens；KDA 是 Gated DeltaNet 的变体，并非原样保留 Qwen GDN。官方 BF16 checkpoint tensor payload 约 91.50 GiB，以压缩 MLA 缓存计算，1M KV 为 7.875 GiB，加固定状态约 99.41 GiB（未计工作区）。因此它是允许 KDA 时的容量探针候选，尚非已验证主实验：按 96 GiB 容量估算，卸载 KV 后只余约 4.46 GiB 运行空间；当前实卡可见约 94.97 GiB，实际余量更小。FP8 权重又可能消除容量压力，必须纳入实际替代方案比较。现有 Qwen 层识别、cache、hook 与 latent-space 检索均需适配，不能仅换模型名。元数据、限制和可复算结果见 `results/deltanet-model-screen-20261019/screen.json`，运行 `python3 analysis/screen_deltanet_capacity.py` 重算。该文件仅记录元数据筛选阶段，未包含后续权重下载及 CUDA 验证；是否迁移仍取决于上述实卡探针。

Qwen3.8-27B 保留 48 个 GDN 层与 16 个 full-attention 层，不是原生使用 QSA 的 Flash-Next。选用更新权重不改变研究问题：测量完整 GPU 驻留与不同 KV 驻留/检索预算下的延迟、准确率、显存和 PCIe 流量，评估簇布局、GPU cache 及 CPU/GPU attention 分工。完整驻留的 dense baseline 是主要对照；不预设卸载更快。

当前配置/源码核查与缩小随机 CPU 模型的全预算数值检查通过；真实 27B 权重、BF16 CUDA 和 256K 尚未实机验证。两字节纯文本权重约 50.10 GiB，256K KV 为 16 GiB，加固定 GDN 状态合计约 66.24 GiB，不含临时工作区和分配器开销。原生上下文范围内，prompt 加生成 token 总数不得超过 262,144。

正式实验前待完成：

- [ ] 加载器支持显式 BF16，并记录实际 dtype 与模型 revision。
- [ ] 将固定 2B/32K 的 runner 和数据路径参数化，使用课程 `gpu-submit` 队列。
- [ ] 核实 SM120 的 PyTorch、FLA、causal-conv1d 和实际 attention backend。
- [ ] 从短上下文验证真实权重的 dense、B2/B3、检索和 cache 路径，再逐步测到 256K。
- [ ] 测量 256K prefill/聚类初始化峰值和耗时，再确定完整实验矩阵。

下文的 2080 Ti 环境、测量口径和 2B/32K 脚本描述属于现有实现与历史实验，尚未完成上述迁移。

## 目录

```
bench/
  common.py          统一结果格式：每次运行往 results/results.jsonl 追加一行 JSON（机器、版本、git commit 自动带上）
  check_pcie.py      核实 PCIe 带宽（同时给 GB/s 和 GiB/s）和负载下协商的链路宽度
  check_gdn.py       fused GDN kernel（flash-linear-attention / causal-conv1d）在这张卡上能不能跑
  cpu_attn_micro.py  CPU decode attention 微基准（FP32 vs FP16 存储，1%/5% 预算或整段 context）
  run_decode.py      端到端：chunked prefill + N 步 decode，--method b1/b2/b3，带分项计时
kvoffload/
  cpu_attention.py   CPU 上的单 query GQA attention，返回 LSE，带 merge_partial（Stage 3 合并用）
  baselines.py       B2（每步整份拷回 GPU）和 B3（CPU 上 FP32 算 attention），挂在 transformers 的 cache 和 sdpa 上
accuracy/ruler_lite.py   RULER 子集（multi-key needle、variable tracking、QA）：gen 生成样本，eval 跑 dense 精度
analysis/kmeans_coverage.py  dump KV 和 decode query，离线 k-means，看 top cluster 覆盖多少 attention mass（对比 oracle）
tests/test_baselines.py  小随机 Qwen3.5 上检查 B2/B3 的 decode 输出和 B1 一致（CPU 就能跑）
scripts/round1.sh    服务器第一轮：环境、GDN、PCIe、CPU attention、B1/B2/B3，一条命令跑完
scripts/round2.sh    服务器第二轮：9B NF4、RULER（1.7B 和 2B，8K–32K）、k-means 覆盖率
scripts/round3.sh    服务器第三轮：9B 用 --offload-prefill（prefill 时 KV 就在 CPU 上）跑 B2/B3；重跑 variable tracking
scripts/summarize.py 把 results.jsonl 打印成 markdown 表
data/get_text.sh     下载 War and Peace
```

## 环境

transformers 正式版（5.19.0）已经支持 Qwen3.5，不用源码装。`scripts/round1.sh` 会在 `~/ece750-venv` 建 venv（torch cu126 wheel，支持 2080 Ti），已有能跑 2B 128K 的环境就设 `ECE750_ENV=那个路径`。

## 统一测量口径

eceubuntu2（2080 Ti）为准，War and Peace，batch 1，FP16，2048 chunked prefill，seed 0，decode 32 步，去掉前 2 步取平均。
服务器是共享的：脚本开头会打印 `nvidia-smi`，有人在用就先别跑；每一步都有 timeout。

```bash
bash scripts/round1.sh                      # 全部
STEPS="pcie cpu" bash scripts/round1.sh     # 只跑其中几步
python accuracy/ruler_lite.py   RULER 子集（multi-key needle、variable tracking、QA）：gen 生成样本，eval 跑 dense 精度
analysis/kmeans_coverage.py  dump KV 和 decode query，离线 k-means，看 top cluster 覆盖多少 attention mass（对比 oracle）
tests/test_baselines.py              # 改了 kvoffload/ 之后先跑这个
```

`results/results.jsonl` 不进 git，跑完把 `python scripts/summarize.py` 的输出贴出来。

## B2 / B3 怎么挂进模型

prefill 和 B1 完全一样（GPU 上），之后 `offload_full_attention(model, cache, mode)` 把 6 个 full-attention 层（2B 是 3, 7, 11, 15, 19, 23）的 KV 挪到 CPU，GDN 层不动：
- cache 里这些层的 `DynamicLayer` 换成 `OffloadLayer`：B2 存 pinned FP16，每步整份拷回 GPU（计入 `transfer_ms`）；B3 存 FP32。
- 全局 `sdpa` 换成一个包装：只有带 `_cpu_attn` 标记的层（B3）走 CPU attention（计入 `cpu_attn_ms`，含 q 和输出的来回），其他层照常。
- 新 token 的 K/V 追加到 CPU 计入 `kv_append_ms`。B2 的显存数字不代表真实卸载后的显存（每步还要把整份拷回来）。

## Stage 2：在线 cluster 取回与 centroid 补偿

`kvoffload/retrieval.py` 提供两个 decode 方法（batch 1、单 token，先用 2B / 32K）：

- `cluster`：prompt KV 存在 pinned CPU 内存；每个 full-attention 层、每个 KV head 建一次 L2 k-means 索引。GQA 组共享取回集合，在 GPU 上对取回 KV 做精确 attention。
- `cluster_centroid`：额外用未取回簇的 mean K / mean V 估计 attention；簇 logit 加 `log(count)`。已取回簇完全排除于补偿，避免重复计数。这是近似，准确率需要实测。

排序按组内 query 对 centroid 的估计总 attention mass（包含簇大小）。默认 cluster size 16、10 次迭代、seed 0、sink 4、recent 64。固定 token 不参与聚类；prompt 的末 64 token 和所有新生成 token 始终精确保留。本轮不做索引重建，也不包含 GPU cluster cache 或自适应 CPU/GPU 切分。

预算按每个 KV head 的**当前总 KV 数**计算，包含固定 token。完整簇取回可能超过预算，固定集合本身也可能超过小预算，因此以结果中的 `selected_keys_pct` 为准。共用 GQA 集合与早期离线脚本逐 query head 选簇不同，覆盖率不能直接对照。

```bash
python tests/test_retrieval.py
python bench/run_decode.py --model Qwen/Qwen3.5-2B --context 32768 --method cluster_centroid --budget 0.05
python accuracy/ruler_lite.py eval --model Qwen/Qwen3.5-2B --lengths 32768 --tasks niah_multikey qa --method cluster_centroid --budget 0.05
bash scripts/stage2.sh
# 缩小首轮规模：一轮速度、每个任务前 5 条、只测 5% 预算
N=5 REPEATS=1 BUDGETS="0.05" bash scripts/stage2.sh
```

完整脚本对 dense/B2/B3 和两个取回方法的 1%/5%/10% 预算测量，速度默认重复三次；QA/needle 数据只生成一次，已有文件复用。准确率预测文件名包含全部取回配置，防止不同预算互相覆盖。`N` 是最多评测条数；已有文件少于 N 时按实际条数报告，25 条仅用于首轮筛选。

速度记录：`ttft_ms` 仍为 prefill 时间；`decode_setup_ms` 单独记录卸载和索引构建，`prefill_plus_setup_ms` 包含两者。`ms_per_token` 去掉前两步；分项包括 retrieve、CPU gather、H2D transfer、attention、KV append；`transfer_bytes` 只统计取回 KV 的 H2D payload（不含索引/控制信息），key 数跨所有层和 KV head 累加。显存分别报告 prefill、setup 和 decode 峰值。

当前实现以正确性和可测量性为先，包含同步、Python head 循环和 CPU assignment 扫描；是否加速应由 CUDA 端到端结果判断，不能从减少传输字节直接推断。

本地验证（2026-10-18，macOS CPU，torch 2.14.1 / transformers 5.19.0）：5 个 Stage 2 测试通过，覆盖全预算 GQA/增长、centroid multiplicity、已取回/剩余簇分区、固定集合边界、小模型 logits、连续精度评测与异常清理，以及速度结果字段接线；原 B2/B3 与 blockwise prefill 回归通过。CUDA accounting 在速度接线测试中被 mock；尚未验证 pinned H2D 路径，也尚未运行 2B/32K 的 CUDA 速度或 QA/needle 实验。

## Stage 2 补全：连续簇布局与 GPU cluster cache

`--storage packed` 将每个 layer / KV head 的 prompt KV 按簇排序，簇的 K/V 在 pinned CPU 内存中连续存储。只保存簇 offsets；decode 不再扫描全 prompt 的 assignment。固定 sink/recent 及生成 KV 使用独立的精确 buffer，原 token-order prompt 副本释放。

`--storage packed --cache-tokens 2048` 开启每个 layer / KV head 上限为 2048 token 的 GPU LRU cluster cache。缓存只包含不可变的 prompt 簇，命中无需 H2D；超出容量的簇绕过缓存，其他簇按 LRU 淘汰。每个缓存条目拥有独立 tensor，避免 slice 保留整个 miss batch。瞬时显存仍包含本步精确 attention、miss staging 和输出拼接，不能把缓存容量当作总显存上限。

两种布局与 cache 使用相同的簇打分、预算、固定 token 和 centroid 补偿。结果记录 cache request/hit tokens、cluster 数、淘汰数、驻留 bytes、实际 H2D bytes 和缓存更新时间；`cache_hit_tokens_pct` 是请求 prompt 簇的 token 命中率，不包含固定/生成 buffer。

```bash
python tests/test_packed_retrieval.py
python tests/test_retrieval_cuda.py  # 空闲 CUDA GPU
python bench/run_decode.py --context 32768 --method cluster_centroid --budget .01 --storage packed --cache-tokens 2048
```

完整对比入口为 `scripts/stage2_cache_background.sh`（由空闲 GPU admission check 启动 `stage2_cache_compare.py`）。矩阵：B1/B2/B3，加上 indexed / packed / packed+2048-token cache 的 centroid 补偿，预算各为 1%/5%/10%，合计 12 配置。速度各 3 次（36 条），QA/needle 各 25 条（24 项分数、600 条生成）。复用同一数据集。

预检查覆盖 CPU 回归、fused GDN、真实 CUDA cache 命中/淘汰与取回对齐，以及三种布局实际 2B/32K 速度和 QA/needle 单样本路径。全部通过才写 `results/preflight.passed`。预检查记录单独保存；正式成功条目在 `results/completed/` 留下凭据，断点续跑跳过已成功的实验。最终验收读取 `results/accepted-results.jsonl`；`results/results.jsonl` 保留包括失败尝试的审计记录。不能将单样本通过解释为精度保持。
