# 已完成独立decode部分对照（不调参）

覆盖 548/792 条冻结路径；已检查 60 个本地原始审计通过目录。
原逐路径门槛通过 548 条、失败 0 条；完整独立认证仍为 false。

| 长度 | 路径数 | 通过/失败 | p50误差中位/最大 | 总耗时误差中位/最大 | p95误差最大 |
|---|---:|---:|---:|---:|---:|
| 49152 | 198 | 198/0 | 1.31% / 8.26% | 1.33% / 9.11% | 11.85% |
| 393216 | 198 | 198/0 | 1.11% / 6.25% | 1.13% / 5.84% | 12.51% |
| 786432 | 152 | 152/0 | 1.80% / 7.95% | 1.09% / 5.64% | 14.42% |

## 完整候选组的决策对照

- hold-1048544 fraction=0.1: 0/66，候选不全，不计算全局最优损失。
- hold-1048544 fraction=1.0: 0/132，候选不全，不计算全局最优损失。
- hold-393216 fraction=0.1: regret=0.00%, passed=True; predicted t1 selected-fine10, measured best t1 selected-fine10
- hold-393216 fraction=1.0: regret=0.68%, passed=True; predicted t4 absorbed-full, measured best t12 absorbed-full
- hold-49152 fraction=0.1: regret=1.08%, passed=True; predicted t6 selected-fine10, measured best t1 selected-fine10
- hold-49152 fraction=1.0: regret=0.48%, passed=True; predicted t12 absorbed-full, measured best t8 absorbed-full
- hold-786432 fraction=0.1: 52/66，候选不全，不计算全局最优损失。
- hold-786432 fraction=1.0: 100/132，候选不全，不计算全局最优损失。

## 总耗时误差最大的10条（完整路径和失败保存在JSON）

- hold-49152 t12 split-f1.0-s0.375-serial-p0: predicted=4476.6ms, actual=4925.3ms, error=9.11%, failed_gates=[]
- hold-49152 t12 split-f1.0-s0.625-serial-p0: predicted=5330.6ms, actual=5795.8ms, error=8.03%, failed_gates=[]
- hold-49152 t12 split-f1.0-s0.125-serial-p0: predicted=3741.9ms, actual=4031.5ms, error=7.18%, failed_gates=[]
- hold-49152 t2 split-f1.0-s0.125-concurrent-p0: predicted=3415.1ms, actual=3189.8ms, error=7.06%, failed_gates=[]
- hold-49152 t2 split-f1.0-s0.125-serial-p1: predicted=4249.3ms, actual=3974.2ms, error=6.92%, failed_gates=[]
- hold-49152 t2 split-f1.0-s0.125-concurrent-p1: predicted=3431.3ms, actual=3234.8ms, error=6.07%, failed_gates=[]
- hold-49152 t12 split-f1.0-s0.875-serial-p0: predicted=6304.6ms, actual=6704.8ms, error=5.97%, failed_gates=[]
- hold-393216 t8 split-f1.0-s0.875-serial-p1: predicted=35938.5ms, actual=38167.9ms, error=5.84%, failed_gates=[]
- hold-786432 t1 split-f1.0-s0.125-concurrent-p1: predicted=41432.2ms, actual=39221.1ms, error=5.64%, failed_gates=[]
- hold-786432 t6 split-f1.0-s0.375-concurrent-p0: predicted=32476.7ms, actual=30762.9ms, error=5.57%, failed_gates=[]

没有重新拟合、选择系数、改阈值或使用这些数据开发新成本公式。原完整矩阵验收入口保持不变。
本报告校验了冻结模型/源码/硬件/运行时/时序、已有审计绑定数据SHA、重复次数、配置覆盖去重。原始logits数值审计沿用之前通过记录，本次未重复加载张量。
GPU计时期间未同步远端大日志；远端尚未同步的完成组和未完成组都列为缺失，不算通过。
该报告不证明新FIFO请求排程、prefill组合或端到端TTFT预测准确。
