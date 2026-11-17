# 冻结独立验收最终结果（2026-11-17）

**验收工作已完成，整体未通过：decode 有 8 个配置未达到冻结误差门槛。** 原始数值、源码、归档完整性与冻结时序审计通过；所有失败保留，没有放宽阈值、重跑成功项或使用独立数据调参。

| 项目 | 完整覆盖 | 结果 |
|---|---:|---|
| Decode 配置 | 792，无遗漏重复 | 784 通过，8 失败 |
| Decode 方案选择 | 8 组 | 全通过，最大选择损失 1.08% |
| Prefill 配置 | 134 | 全通过 |
| Prefill 后端选择 | 67 组 | 全通过，最大选择损失 2.46% |
| 索引上传 | 5 | 全通过 |
| 原始结果与冻结审计 | 60 个历史成功目录 + 58 个 v12 成功目录 | 通过，本地复算与服务器一致 |

## 误差和失败边界

Decode 总耗时绝对相对误差：中位数 1.269%，95 分位 4.557%，最大 10.494%。这不是置信区间，也不代表能分辨同等大小的方案收益。

8 个失败均为 hold-1048544/full：7 个为 1 线程，1 个为 2 线程，CPU attention 份额为 0 或 0.125。8 个均未满足“至少 90% 的步骤，其预测误差不超过 15%”；其中 2 线程的一个配置还触发 p95（20.017%）与总耗时（10.494%）门槛。原始数值审计通过，不能把这些预测误差排除为无效测量。此处只定位失败配置及指标，不据此调整模型或断言硬件根因。

| 线程 | 配置 | 步骤通过率 | 失败门槛 |
|---:|---|---:|---|
| 1 | split-f1.0-s0.0-serial-p0 | 81.250% | at_least_90pct_steps_within_15pct |
| 1 | split-f1.0-s0.0-concurrent-p0 | 81.250% | at_least_90pct_steps_within_15pct |
| 1 | split-f1.0-s0.0-serial-p1 | 81.250% | at_least_90pct_steps_within_15pct |
| 1 | split-f1.0-s0.0-concurrent-p1 | 81.250% | at_least_90pct_steps_within_15pct |
| 1 | split-f1.0-s0.125-concurrent-p0 | 75.000% | at_least_90pct_steps_within_15pct |
| 1 | split-f1.0-s0.125-serial-p0 | 87.500% | at_least_90pct_steps_within_15pct |
| 1 | split-f1.0-s0.125-concurrent-p1 | 87.500% | at_least_90pct_steps_within_15pct |
| 2 | split-f1.0-s0.0-serial-p0 | 71.875% | p95_error_le_20pct, total_error_le_10pct, at_least_90pct_steps_within_15pct |

## 适用范围

仅限本次冻结的 RTX PRO 6000 Blackwell Max-Q、Threadripper PRO 9945WX、相同内核与运行时；decode 的 49K/393K/786K/约1M 上下文、1/2/4/6/8/12 线程、冻结的后端/CPU-GPU份额/预取组合，32 步、每配置 6 次重复。Prefill 与索引上传按单独冻结矩阵验收。

可把 simulator 用作受这些边界约束的性能估计和候选筛选，但整体 decode 认证仍为失败；8 组选择损失通过不能外推为任意两方案排序正确。2%–3% 小幅提升、任意跨请求并发、FIFO 请求排程、端到端 TTFT 和新硬件均未获本次认证。两轮训练专用相对预测候选仍未升级；后续新模型若开发，必须继续仅用训练数据并另用未暴露的独立数据验收。

## 归档与资源

完整导出 13884 个文件，原始大小约 3.80 GB；本地另核验 13774 个历史归档条目。evidence.tar.gz 大小 2166292853 字节，SHA-256：`1a4583333a9751b557f2fe6119064ff7a36d84488ea4973ee06103af6e51bb4f`。未在 Mac 重跑 Torch 数值审计；保留服务器既有 Torch 审计，并逐字节校验全部对应归档，原冻结预测器在本地重新计算两类验收结果。

五份原始 prefix 本地备份共 37,632,039,343 字节，全部 SHA 再验证通过。5 份旧/新采样日志均已停止、同步并逐行审计；v12 的 30 个 allocation 最长 6303 秒，原模型加载失败 allocation 78 秒的证据保留。

确认备份后释放约 18.46 GB 远端 prefix/压缩块 RAM，并停止 keeper。最后一次只读检查确认本任务进程全部退出。keeper 退出后的新 SSH 会话已看不到原 RAM 根目录；最终结果和 prefix 均以已验证的本地归档为恢复依据。没有为此重建远端目录或提交新任务。

半小时自动检查 kimi-profiling 已从应用删除（确认见 automation-deletion.json）。

关键文件：`local-decode-acceptance.json`、`local-prefill-acceptance.json`、`decode-failures.json`、`local-integrity-audit.json`、`prefix-backup-audit.json`、`resource-cleanup-confirmation.json`；原服务器报告在 `evidence/server-v12/`。
