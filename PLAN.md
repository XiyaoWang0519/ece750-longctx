# ECE750 执行计划：Kimi Linear full-attention KV 卸载

2026-11-17 进度见[冻结独立验收及慢步诊断报告](docs/kimi-simulator-experiment-20261117.md)。完整矩阵已跑完，剩余真机作业用于第 23 与第 30 步的分段归因。 10 月 31 日记录了 CPU 搬运、Qwen B3 与当时尚待实现的 Kimi CPU attention，可对照[当日执行计划](https://github.com/XiyaoWang0519/ece750-longctx/blob/325c26e5ad34d27ac1eb7102431e298a833fc89c/PLAN.md)。

最新 [真实整模型并发与独立分工验收](docs/kimi-concurrent-20261104.md)（11月4日）：持久CPU worker已接入真实48B模型。冻结预测器在24K/96K、72条未参与拟合的路径上全部通过，最大p50误差7.20%、p95误差6.54%、32步总耗时误差6.93%；12组决策最大损失1.54%，串并行联合选择最大损失0.0501%。36组独立串并行logits逐bit一致。修复了profiler对后续计时的持续污染，最终校准/验证完全隔离profiler。入口[`simulator-inputs.json`](results/kimi-concurrent-20261104/simulator-inputs.json)，限当前4K–128K、full/fine10、BF16 batch1、固定全局share及实测split执行路径；不外推1M或任意调度。默认不变。以下保留历史阶段记录。

2026-11-04最新：[profiling充分性验收](docs/kimi-simulator-proof-20261103.md)已具备第一版限定范围simulator的输入。真实4K/16K/32K/128K校准，独立64K盲测p50最大误差5.51%、p95最大4.87%，最优固定分工选择正确；冻结状态的42组跨进程诊断一致。受控packed串行和25%CPU并发组件通过，两个全CPU组件变体仍拒绝自动预测。入口`results/kimi-simulator-proof-20261103/simulator-inputs.json`，全部失败与适用条件保留。下一步按该契约建立trace-driven decode simulator；不要把独立组件直接相加成resident模型，不外推1M或未实现的整模型并发，不改默认。以下是历次阶段记录。

最新 [simulator profiling补齐](docs/kimi-simulator-profile-20261103.md)已完成：61,950个原始计时、90组时间线、10个trace；独立holdout保留给未来simulator。跨进程adapter58/130、packed serial92/130、concurrent72/130点满足p50差≤10%；真实8K模型各路径三轮变化≤3.71%，但保留一次跨运行logits差异。后续应先按当前硬件/软件/布局建立带不确定性的模型，不继续盲目扩大share sweep，不将同sweep插值误差当硬件等价保证。资源已释放。

最新 [CPU MLA 与 profiling 双线结果](docs/kimi-cpu-split-20261103.md)：组件实现、full/fine10 分区合并、86 项实卡环境测试及 512+4 短模型 teacher-forced 检查完成。1K–16K 隔离测量显示实际 adapter 多数配置优先 CPU share 0，fragmented 10% 部分场景优先 1；mixed share 无最优点。实际串行 held-out 最大误差 8.49%，全局成本模型因 packed 并发误差未过门槛。后续限于真实 selector 的 0/1 配对复测；不自动扩大或改默认。

最新[128K组合验证](docs/kimi-prefill-fine10-combo-20261103.md)通过：reference/full与Flash/fine10均12/12正确且正常停止，512输出上限；配对总耗时中位加速2.260×（含prefill、索引上传与生成），全程峰值allocated约92.50/92.49GiB。限本批合成题，未重启1M、未更换默认。


最新[512-token单题复查](docs/kimi-prefill-stop512-20261103.md)：原128K截断题reference在367 token正常答完，Flash仍245 token，均正确且EOS正常；与上轮logits/生成前缀一致，确认原题是256-token上限导致截断。原矩阵STOPPED_GATE记录保留，1M未重启。


最新[32K/128K多题质量结果](docs/kimi-prefill-quality-20261103.md)：双方每档答案评分均12/12；32K通过，128K因reference一题达到256-token上限而STOPPED_GATE，Flash全部正常停止。未观察到Flash答案评分回退；prefill配对中位加速约1.415×/2.366×。默认reference不变，1M未重启。下文保留历史阶段记录。


更新日期：2026-11-03。此文件是项目内部执行计划；已提交的 proposal 保留原样。团队分工和后续实验规模待确定。

## 研究范围

主实验模型固定为 `moonshotai/Kimi-Linear-48B-A3B-Instruct`，revision `e1df551a447157d4658b573f9a695d57658590e9`，BF16，batch 1，单张 RTX PRO 6000 96 GB。模型包含 20 个 KDA 层和 7 个全局 MLA 层；权重与 KDA 状态驻留 GPU，压缩 MLA KV 放在 CPU。矩阵权重和压缩 KV 保持 BF16，原有 FP32 decay 参数与 KDA 状态保持 FP32。

比较完整历史 absorbed MLA 卸载基线与 fine10 选择性取回，衡量 decode 延迟、质量、显存和实际应用层 KV 搬运量。prefill、索引构建和上传成本单独报告。Qwen 的 GQA 聚类／检索、B1/B2/B3 和已有测量保留为历史 baseline，不直接当作 Kimi MLA 的实现或同轮性能对照；Qwen GPU cluster cache 未验收的计划不列为当前 Kimi 必做项。

## 已完成及证据边界

以下证据已随源码、测试和冻结实验版本归档。归档保留原始事件、失败记录、环境和汇总，排除下载资产、重复 console 日志与大型 profiler trace；详见 [归档说明](docs/repository-archive.md)。归档不表示新的质量评测或 CUDA 复测已完成。

| 工作 | 已核实状态 | 本地证据 |
|---|---|---|
| Qwen 2B/32K Stage 2 | 2026-10-18 验收：27 次速度、18 项精度、450 条预测；聚类取回当时未超过 GPU 完整驻留基线 | `results/stage2-20261018-0950Z/acceptance.json` |
| Kimi BF16 容量与数值检查 | 真实 checkpoint 完成 1,048,576 总 token；该结果不等于长文本任务准确率 | `results/kimi-capacity-preparation-20261019/` |
| Kimi 真实 1M 瓶颈归因 | 已完成；先评估 MLA latent-space／weight absorption，再测选择性取回；CUDA 活动占比不能直接解释为墙钟占比 | `results/kimi-bottleneck-20261020/state.json` |
| MLA absorbed 基线及有界质量诊断 | 已完成；BF16 运算顺序改变需做数值验证，不声称逐 bit 等价 | `results/kimi-latent-baseline-20261021/` |
| fine10 32K／128K | 修复两例开发失败；合成 heldout 48/48 context-cases 正确；128K 同轮 decode 约提速 25.5%–25.8%，32K 约 2.2%–3.6% | `results/kimi-microbound-20261022/summary.json` |
| fine10 真实 1M 对比 | 2026-10-23 完成，7 个 GPU 组件检查、12 条性能记录、8 条质量记录齐全 | `results/kimi-microbound-1m-20261023/summary.json` |

最新 1M 生成测量：同轮完整 absorbed 基线 4.32 token/s，fine10 7.89 token/s，约 1.83 倍；三次生成配对提速为 1.82–1.99 倍。每 token 应用层 KV payload 从约 7.87 GiB 降至 0.79 GiB，减少约 90%；这不是 PCIe 总线计数器。GPU 索引约 1.97 GiB，测得峰值 allocated 约 93.81 GiB。

质量输入实际约 1,048,087–1,048,091 token，四道合成题共用一个长 passage。完整基线和 fine10 均答对 3/4，输出逐 token 相同且正常停止；预设门槛要求完整基线 4/4，因此 **1M 质量门槛未通过**。只能说这四题未观察到新增退步，不能声称普遍质量保持或正式 benchmark 通过。

性能分支真实处理到 1,048,576 token，无 KV cache replay；不足 1M 的公开语料 token 流被重复，但每个 token 均实际前向处理。共同 prefill 约 110 分钟。上述提速只针对 decode，包含选择、更新、CPU 打包和搬运等解码开销，不包含 prefill、重置和索引上传，不能当作端到端提速。

## CPU 搬运、CPU attention 和分工校准的实际状态

| 项目 | Qwen 历史路径 | 当前 Kimi 路径 | 验证结论 |
|---|---|---|---|
| CPU 保存 KV／搬运 | B2 将 KV 保存在 pinned CPU 内存，每步整份搬回 GPU；已实现并运行 | CPU 保存 BF16 compressed MLA KV；full 搬全部，fine10 由 CPU gather／打包选中块再搬到 GPU | Kimi 1M 已验证实际运行及同轮 decode 收益；payload 降约 90%，不是硬件 PCIe 总流量 |
| CPU 真正计算 attention | B3 将 query 送到 CPU，在 FP32 CPU KV 上计算，再把输出送回 GPU；代码和实机结果均存在 | 新 `kimi_cpu_attention.py` 在 BF16 compressed KV 上做 FP32 partial attention；`split` adapter 让 CPU 就地读取分区，权重留 GPU | CPU/GPU oracle 与真实 48B 短 teacher-forced 检查通过；不是长上下文质量或整模型吞吐结果。原 full/fine10 默认路径仍在 GPU 算 attention |
| CPU/GPU attention 分工 | 有 `merge_partial` 数学合并辅助函数和微基准检查；历史 Qwen 结果不替代 Kimi 验证 | 显式固定 `split_cpu_share`、完整不重叠分区、每头 LSE 合并已实现；实际模型 adapter 支持 opt-in 持久worker层内并发，默认串行 | 真实24K/96K独立验收72/72路径、12/12决策组通过；当前范围已有离线simulator和分工建议，加载时自动接入尚未实现。原proposal不要求在线每token scheduler |

实现定位：Qwen 的 `kvoffload/baselines.py`（B2 `OffloadLayer.update`、B3 `_attention`）和 `kvoffload/cpu_attention.py`（`cpu_decode_attention`、`merge_partial`）；运行证据为 `results/stage2-20261018-0950Z/results/results.jsonl` 及对应 `acceptance.json`。Kimi 的 `kvoffload/kimi_selective.py`（`select_blocks`、`gather`、`decode`）、`kvoffload/kimi_microbound.py`（固定比例的 query-dependent 排序）、`kvoffload/kimi_latent.py`（将 latent/shared KV 移到 query device 后计算 attention）和 `bench/kimi_microbound_1m.py`（full／fine10 实验分支）对应最新 1M `events.jsonl` 的搬运计数和性能记录。

最新已完成真实整模型串行/层内并发、固定全局分工的干净校准与独立预测验收，见 `docs/kimi-concurrent-20261104.md`。离线simulator可读取GPU基线选块轨迹，在当前4K–128K范围估算候选并给出建议。后续接入加载时校准应保持opt-in，并为改变kernel、线程数、上下文范围或跨层预取重新建立独立验证；当前证据不自动认证这些变更。CPU share允许为0或1，不预设混合收益。

## 下一步顺序与验收

2026-11-03 最新整模型验证：[首轮数值门槛停止](docs/kimi-prefill-model-20261103.md)。真实 checkpoint 的 16K 预算 needle（15011 prompt token）两后端均答对且输出 token 相同，无 OOM；单次 prefill 5.212→3.877 秒。最大逐位置 logits 相对 L2 为 5.612%，超过运行前 5% 门槛，已 STOPPED_GATE，32K/128K 未运行。候选不替换默认 reference；下一项先定位同一输入的数值漂移，不放宽或覆盖本次门槛结果。下文保留此前进展。

后续[同输入数值归因](docs/kimi-prefill-drift-20261103.md)已完成六组实卡对照：旧版重复 logits 完全一致；不使用 Flash 的候选 FP32 分块/合并路径也达到 5.455% 差异，保留短前缀原路径仍有 5.129%。六组答案和九个采样位置 top-1 均一致；概率分布差异真实存在，不能据此宣称无损。原 5% 门槛和默认 reference 保留，未重启 1M。

进一步的[边界/合并拆分](docs/kimi-prefill-factorial-20261103.md)已完成：35 个固定 Q/K/V 探针及六组整模型运行表明，边界归一化与合并都能独立改变 BF16 舍入和最终 logits；短前缀替换也有独立贡献。六组答案/top-1 一致，但 raw L2 更低的替代方案反而可能有更大的概率差异，未据此更换默认实现。

2026-11-03 最新更新：用户允许取消慢的 1M 单跳实验，任务已在最后记录 prefill 307200 token 后停止，0 条质量结果，归因仍未完成。随后完成 [Flash prefill 候选与组件验证](docs/kimi-prefill-flash-20261103.md)：新增 opt-in `flash_tiled`，10 项 CPU 测试通过；同卡真实投影权重/合成输入的 MLA 组件在 8K/32K 历史下配对中位提速 1.30×/2.74×。尚无整模型/真实 1M prefill 加速或质量结论，默认仍为 reference。后续先验证整模型 32K/128K 数值、质量与显存，再决定长实验；不自动重投已取消的 1M 任务。下段“开始运行”描述取消前的状态。

2026-11-03 后续：用户已授权原 passage 的单跳实卡对照。[冻结协议与运行状态](docs/kimi-singlehop-1m-20261103.md)已建立，任务 `1f309cd7-9a85-4a6f-8fe6-6c830140476d` 已开始运行。三种问题加前后重复 anchor，full/fine10 共 8 条预期记录；当前尚无新质量结论。以 `results/kimi-singlehop-1m-20261103/monitor-state.json` 和最终汇总为准。下段“未启动”描述的是此前短文本诊断完成时的状态。

2026-11-03 [诊断进展](docs/kimi-twohop-diagnostic-20261103.md)：原 1M 共同 prefix 和四个完整 prompt 已精确重建，哈希全部匹配，目标事实无背景冲突。两道原 two-hop 题各交换事实顺序，四个短 prompt 在真实 checkpoint 的 native/absorbed 后端均为 4/4；8 条生成均正常停止。短文本能答对，但不能外推为 1M 质量通过。下一项是原 passage 上的 two-hop 复现加两个单跳问题，区分长距离事实提取与组合失败；本轮未启动新的 1M 推理。以下第 1 项中的 11 月 2 日结论为历史进展。

1. **先确认质量评测有效性。** 诊断完整基线也失败的 1M two-hop 样本，分别检查题目、停止条件、答案评分与模型能力。保留原题、原预测和失败结论；新协议单独版本化，不能事后放宽原门槛或只保留答对的样本。2026-11-02 [离线复盘](docs/kimi-1m-two-hop-audit-20261102.md)确认：两策略均正确输出第一跳后选择配置 EOS，未输出访问码；不是评分误判或输出上限截断。冻结合成事实及答案一致，但完整输入重建、短上下文/单跳对照与共同推理路径排查尚未运行，不能唯一归因于模型能力。
2. **确定并冻结补充质量矩阵。** 在已验证的 32K／128K 路径基础上，增加独立长文本、多位置和多题型的 full/fine10 配对评测，再决定 1M 的题数与预算。固定 seed、模型 revision、prompt hash、停止规则、输出上限及评分；报告样本量、基线正确率、配对失分和截断。具体规模与质量容忍阈值待确定，运行前冻结，不宣称当前已通过。
3. **归档可复现版本与结果。** 将实验对应的冻结源码、环境、数据生成配置、原始事件和汇总建立清单；校验 source hash、重复数、配对 ID 与预测。将必要代码和可共享结果另行审查提交，保留失败记录，排除权重、凭证和不应入库的大文件。2026-11-01 已完成现有本地源码、冻结版本和结构化结果的归档及哈希清单，并重算核对最新 1M 汇总。完整数据重建、历史配置逐一重跑和新增质量矩阵仍待完成。
4. **补齐性能结论的适用范围。** 以同轮 absorbed full 为主要对照，分别报告 teacher-forced／greedy 的重复结果和波动；分开列 prefill、建索引、上传、重置与 decode，记录显存和应用层 payload。保留 1M 小样本及共享 passage 限制；没有额外测量前不作端到端、广泛质量或部署收益承诺。
5. **确定团队安排和材料准备。** 分工建议拆为质量协议／评测、性能与复现、结果审阅三项，负责人、算力预算和内部时间待团队确定。课程日期以最新官方通知为准。后续报告和展示由团队按课程规则准备；本次不生成课程交付内容，也不通知组员。

原 2026-10-23 的 1M 实验及其自动检查已结束。2026-11-03 单跳诊断经用户授权取消，Flash prefill 组件探针已完成，整模型首轮因数值门槛停止；这些任务均不再运行，其他待办不自动提交新 GPU 任务。
