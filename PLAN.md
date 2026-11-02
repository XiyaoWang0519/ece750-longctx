# ECE750 执行计划：Kimi Linear full-attention KV 卸载

更新日期：2026-11-01。此文件是项目内部执行计划；已提交的 proposal 保留原样。团队分工和后续实验规模待确定。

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

## CPU 搬运、CPU attention 和动态调度的实际状态

| 项目 | Qwen 历史路径 | 当前 Kimi 路径 | 验证结论 |
|---|---|---|---|
| CPU 保存 KV／搬运 | B2 将 KV 保存在 pinned CPU 内存，每步整份搬回 GPU；已实现并运行 | CPU 保存 BF16 compressed MLA KV；full 搬全部，fine10 由 CPU gather／打包选中块再搬到 GPU | Kimi 1M 已验证实际运行及同轮 decode 收益；payload 降约 90%，不是硬件 PCIe 总流量 |
| CPU 真正计算 attention | B3 将 query 送到 CPU，在 FP32 CPU KV 上计算，再把输出送回 GPU；代码和实机结果均存在 | 当前 full／fine10 的 absorbed attention 均在 query 所在 GPU 上计算；CPU gather 和建索引不等于 CPU attention | Qwen 2B/32K B3 平均 87.13 ms/token，B1 39.99、B2 94.09；CPU 路径跑通过，但未优于 GPU 完整驻留。Kimi CPU attention 尚未实现／验证 |
| CPU/GPU attention 动态分工 | 有 `merge_partial` 数学合并辅助函数和微基准检查；未发现模型内在线 CPU/GPU 切分调度器或对应端到端结果 | fine10 按每步 query 动态排序选块，但约 10% 预算固定；未实现按运行状态决定 CPU/GPU attention 分工、预算或搬运／计算重叠的调度器 | 不能把 query-dependent retrieval、静态 full/fine10 对比或 GPU 排队 admission 当作 CPU/GPU 动态调度已完成 |

实现定位：Qwen 的 `kvoffload/baselines.py`（B2 `OffloadLayer.update`、B3 `_attention`）和 `kvoffload/cpu_attention.py`（`cpu_decode_attention`、`merge_partial`）；运行证据为 `results/stage2-20261018-0950Z/results/results.jsonl` 及对应 `acceptance.json`。Kimi 的 `kvoffload/kimi_selective.py`（`select_blocks`、`gather`、`decode`）、`kvoffload/kimi_microbound.py`（固定比例的 query-dependent 排序）、`kvoffload/kimi_latent.py`（将 latent/shared KV 移到 query device 后计算 attention）和 `bench/kimi_microbound_1m.py`（full／fine10 实验分支）对应最新 1M `events.jsonl` 的搬运计数和性能记录。

若继续原本 CPU attention 与动态调度目标，应将 **Kimi CPU attention 基线、CPU/GPU partial attention 合并的正确性、在线分工策略及收益验证** 单独作为待确定工作包，先评估可行性和算力成本，再决定是否纳入本期范围。现有结果不支持把它们标记完成；本计划更新不自动启动开发或实验。

## 下一步顺序与验收

1. **先确认质量评测有效性。** 诊断完整基线也失败的 1M two-hop 样本，分别检查题目、停止条件、答案评分与模型能力。保留原题、原预测和失败结论；新协议单独版本化，不能事后放宽原门槛或只保留答对的样本。
2. **确定并冻结补充质量矩阵。** 在已验证的 32K／128K 路径基础上，增加独立长文本、多位置和多题型的 full/fine10 配对评测，再决定 1M 的题数与预算。固定 seed、模型 revision、prompt hash、停止规则、输出上限及评分；报告样本量、基线正确率、配对失分和截断。具体规模与质量容忍阈值待确定，运行前冻结，不宣称当前已通过。
3. **归档可复现版本与结果。** 将实验对应的冻结源码、环境、数据生成配置、原始事件和汇总建立清单；校验 source hash、重复数、配对 ID 与预测。将必要代码和可共享结果另行审查提交，保留失败记录，排除权重、凭证和不应入库的大文件。2026-11-01 已完成现有本地源码、冻结版本和结构化结果的归档及哈希清单，并重算核对最新 1M 汇总。完整数据重建、历史配置逐一重跑和新增质量矩阵仍待完成。
4. **补齐性能结论的适用范围。** 以同轮 absorbed full 为主要对照，分别报告 teacher-forced／greedy 的重复结果和波动；分开列 prefill、建索引、上传、重置与 decode，记录显存和应用层 payload。保留 1M 小样本及共享 passage 限制；没有额外测量前不作端到端、广泛质量或部署收益承诺。
5. **确定团队安排和材料准备。** 分工建议拆为质量协议／评测、性能与复现、结果审阅三项，负责人、算力预算和内部时间待团队确定。课程日期以最新官方通知为准。后续报告和展示由团队按课程规则准备；本次不生成课程交付内容，也不通知组员。

当前完成的一次 1M 实验及其自动检查已结束。以上待办不表示已有实验在运行，也不自动提交新 GPU 任务。
