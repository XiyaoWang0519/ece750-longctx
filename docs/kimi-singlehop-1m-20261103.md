# 原 1M passage 单跳对照：冻结协议与运行状态

2026-11-03。用户明确要求在原 passage 上区分访问码提取失败与两跳组合失败。本轮启动后，用户允许因耗时先取消以优先研究 prefill 优化。已停止于最后记录的 307200 个 prefill token，质量记录为 0；没有新的归因结论。下文保留已冻结的协议与原运行安排。[后续 Flash prefill 组件验证](kimi-prefill-flash-20261103.md)另行记录，不替代这项未完成诊断。

任务 ID：`1f309cd7-9a85-4a6f-8fe6-6c830140476d`。本地证据目录：`results/kimi-singlehop-1m-20261103/`。以该目录 `monitor-state.json`、`status` 和最终 `summary.json` 为最新状态。

## 固定输入与对照

固定原模型 revision、BF16、原软件环境、原 1M passage、512-token prefill 分块及原 absorbed/fine10 实现。重新运行完整 prefill，不重放已有 KV。原 prefix 与失败题完整 prompt 哈希均在 CPU 准备阶段核对一致，GPU runner 开始前会再次核对冻结协议和源文件。

| 顺序 | 问题 | 标准答案 |
|---|---|---|
| anchor_before | 原题：Find the person assigned to KEY_FDLAURA, then their access code. Output only its seven digits. | 9203083 |
| person | Who is the person assigned to KEY_FDLAURA? Output only the person's identifier. | PERSON_SBASFXY |
| code | What is the access code assigned to PERSON_SBASFXY? Output only its seven digits. | 9203083 |
| anchor_after | 再次运行完全相同的原题，检查中间分支对状态的影响 | 9203083 |

每个分支先独立恢复共同 prefix 的 KDA 状态和 MLA 有效长度，再处理自己的问题 suffix。full/fine10 分别恢复问题后的缓存与索引，共用问题 prefill 产生的首 token logits，语义与原实验一致。三种问题、一个原文、原题重复两次，合计 8 条策略配对记录；不是 8 道独立题。

最大输出 256 token，greedy，保持原 EOS 集合。code 沿用唯一七位数字评分；person 要求输出中出现且仅出现正确的完整 `PERSON_[A-Z]{7}` 标识符，允许解释，多个不同候选失败。截断单独报告，不更改原 1M 四题的质量门槛。

保存实际 suffix/token hash、输出 token、逐步 top-2/EOS logits，以及 fine10 每步每层对两个目标 span 的块覆盖。目标答案与 span 只用于记录和事后评估，不传入选块决策。

## 预先约定的归因规则

1. 原题前后输出或停止 token 不一致：先报告状态/数值稳定性问题，不能归因为单一模型能力。
2. 原题不再精确复现原 16-token 输出与停止 token：报告原失败未精确复现，不硬套原结论。
3. 在原失败可复现且无输出截断的前提下：
   - 直接提供 PERSON 后 code 仍答错：访问码直接提取也失败，优先调查长距检索或共同推理路径。
   - 两个单跳均答对、两跳仍失败：支持长上下文组合/指令执行问题；不等于排除数值/架构影响。
   - person 单跳失败、code 单跳成功：报告此混合结果，不强行归入上述两个类别。

归因首先基于 full，fine10 配对结果另外报告。所有结论限定于这一固定 passage 和问法。

## 验证与运行保障

- CPU 3 项测试通过，包括真实缩小 Kimi 模型：A 后运行不同问题 B，切换 full/fine10，再恢复 A；A 的 logits 必须逐元素完全一致。
- 原共同 prefix 和 anchor prompt hash 核对通过，协议已在 GPU 提交前冻结。
- 新汇总器会拒绝未完成、缺失配对、评分错误、输入 hash 或 token 轨迹不一致的记录；相关离线测试通过。
- GPU 任务设 7050 秒进程上限，低于课程队列 7140 秒软超时；按原测量共同 prefill 约需 110 分钟。没有自动重投。
- group1 磁盘软配额宽限期已到期，使用 `/dev/shm/group1-singlehop-1m-20261103-v1` 临时内存目录，不删除历史资产。本地 `scripts/monitor_kimi_singlehop.py` 保持 SSH 会话，每分钟拉回证据；任务完成后自动验证汇总。
- 本聊天的 heartbeat 仅在完成、失败或需要行动时通知；正常进行中保持安静。原始记录和失败记录均保留。

运行中不能把 prefill token 数当作质量结果。最终报告须在 8 条质量记录及完成事件齐全后生成。
