# Simulator profiling 完成报告（2026-11-03）

本轮完成了限定范围的 profiling 覆盖和证据校验：同一课程服务器、固定 Kimi BF16/FP32 实现、最大128K合成KV历史，以及8K真实模型teacher-forced decode。共 **61,950个正式计时样本、90组独立阶段时间线、10个CPU/CUDA trace**。全部任务结束，证据归档后释放keeper；未改默认、未运行1M、未commit/push。

**覆盖完成不等于已经能建立与硬件几乎一样的simulator。** 独立进程复测发现部分组件、尤其并发路径仍不稳定；这些数据必须带运行状态和不确定性使用，不能全部拟合成确定性常数。本轮没有拟合新的simulator，也没有用holdout调整模型。

## 本轮补齐的数据

| 数据 | 实际完成 |
|---|---|
| 基础矩阵 | 26配置×2独立进程；同输入、不同随机测量顺序 |
| 未见配置 | 5种长度/线程/比例组合，另一个输入seed；留作未来simulator验收 |
| 权重常驻 | 8配置×3独立进程，真实48B权重常驻GPU，与standalone配对 |
| 真实模型 | 每轮8K reference prefill；full/fine10 selector×5 CPU share，每路径30次；3独立进程，共900个token计时 |
| 基础分项 | gather、BF16→FP32、CPU/GPU attention、KV H2D/D2H、Q D2H、partial H2D、launch、sync |
| 固定分项 | Q absorption、value projection、GPU merge，每项100样本 |
| 时间线 | 84组packed串行/并发stage窗口，6组实际adapter嵌套窗口；与正式计时分开 |
| Trace | 7个组件trace、3个真实模型trace；确认有实际CUDA kernel/copy活动 |

基础历史4K/16K/64K/128K，块128/4096，比例10%/100%，主要4 threads并含1/12线程对照。CPU share为0/0.1/0.25/0.5/1。包括热缓存、CPU/GPU各256MiB驱逐尝试，以及入口线程affinity对照。各轮随机交错路径，每项5 warmup +30原始样本，保存实际顺序、context switches和minor faults；GPU温度/频率/功耗/利用率/显存另有CSV。

所有正式计时使用同步完成墙钟；profiling窗口、trace开销不混入它们。缓存驱逐不是硬件验证的冷缓存，入口线程pin也不是所有OpenMP内部线程完全隔离；线程mask已记录。

## 独立复测结果：此前的8.49%不能当泛化保证

同配置base-a与base-b的p50相对差（分母base-a）：

| 路径 | 比较点 | 差异≤10% | 相对差中位数 | 最大相对差 |
|---|---:|---:|---:|---:|
| 实际串行adapter | 130 | 58 | 11.42% | 34.44% |
| Packed serial | 130 | 92 | 5.89% | 33.22% |
| Packed concurrent | 130 | 72 | 9.20% | 494.46% |

这是跨进程重复性，不是simulator预测误差。此前8.49%是同一次sweep内的插值holdout，验证条件弱得多。不能据它保证换运行时状态后仍准确。异常点和完整原始样本没有删除；没有放宽运行前10%复现性观察门槛。

真实权重常驻时，第一轮实际adapter相对两次standalone p50均值的比值为0.906–1.268，中位1.054；packed serial中位0.996，packed concurrent中位0.997但范围0.490–1.622。不能用统一“权重常驻惩罚系数”替代逐条件数据；这些比值也混有运行波动，并非显存占用的纯因果效应。

## 实际布局和固定成本

128K历史、10%取回、128-token块的一例包含13,108个选中token、93个连续区间。第一轮hot测量实际adapter：CPU share0约30.005ms，share1约15.084ms；这说明simulator必须输入连续区间数/长度分布，而不仅是selected token数。该结果是现有逐run实现的成本，不能外推到打包或fused实现。

独立固定形状分项，4 threads，host wall至CUDA完成：

| 分项 | p50 | p95 |
|---|---:|---:|
| Q absorption | 0.02252ms | 0.02520ms |
| value projection | 0.02274ms | 0.02505ms |
| GPU merge | 0.09974ms | 0.10376ms |

这些数包含现有PyTorch调用/必要cast，不能当裸GPU硬件延迟。实际adapter的6组instrumented重放输出与未instrumented参考逐bit一致；其嵌套区间不可相加。

## 8K真实模型：三轮性能较稳定，数值并非全部逐bit相同

共同8192-token输入，恢复相同prefix后计时一个固定teacher token。restore不计时，selector、当前KV append、全部模型层和CUDA完成计时。各路径每轮30次，顺序随机交错。

| Selector / CPU share | 主轮p50 | 独立control p50 | 独立v2 p50 |
|---|---:|---:|---:|
| fine10 / 0 | 52.059ms | 52.797ms | 53.318ms |
| fine10 / 0.1 | 55.747ms | 55.917ms | 56.230ms |
| fine10 / 0.25 | 55.874ms | 56.703ms | 56.537ms |
| fine10 / 0.5 | 53.194ms | 53.726ms | 53.927ms |
| fine10 / 1 | 51.731ms | 52.992ms | 52.788ms |
| full / 0 | 58.902ms | 59.471ms | 59.733ms |
| full / 0.1 | 61.747ms | 62.848ms | 63.322ms |
| full / 0.25 | 65.456ms | 66.703ms | 66.825ms |
| full / 0.5 | 69.498ms | 71.478ms | 71.319ms |
| full / 1 | 72.534ms | 75.220ms | 74.382ms |

同输入三轮中，所有路径相对主轮p50变化不超过3.71%；fine10两端接近，不能根据小于波动的差值选优。这是固定token/cache重放，不是自由生成吞吐或答案质量。full也保留selector，只是fraction=1，不能与省去selector的最简full baseline直接等同。

每层fine10实际选中769/8193 token，不能直接按10%计算成本。v2在正式计时结束后保存了10条路径×7层的实际block IDs；原始input IDs/hash、每层分区/逻辑payload和完整logits tensor均保存，独立审计通过。

**数值限制：** 主轮与v2的10组logits逐bit一致；额外control相对主轮最大logits L2差4.523%、最大绝对差1.1875，top1仍相同。输入hash相同，原因未在本次profiling中隔离；不将该control宣称为逐bit相同的内部状态重放，不把top1相同当质量通过。原始差异全部保留于`model-numeric-audit.json`和logits文件。

环境日志显示KDA使用安装的FLA路径，但`causal_conv1d`短卷积使用PyTorch reference fallback。本轮未中途更换kernel。simulator必须绑定这一实际软件实现；若安装优化短卷积或修改attention实现，需要新校准。

## 数据入口与复算

根目录：`results/kimi-simulator-profile-20261103/`。

- `audit.json`：完整性、源hash、统计复算、跨进程重复性、常驻对照、模型/选块信息。
- `calibration-table.csv`：2,025行组件/路径摘要，标记`repeat_p50_within10pct`、`repeat_p50_unstable`及保留的holdout；是测量表，不是拟合参数。
- `run-r1/`：两轮基础、holdout、首轮常驻/真实模型、raw samples/trace/环境/telemetry。
- `resident-repeat/`与`resident-repeat-v2/`：两次额外独立常驻对照；v2另有实际选块重放。
- `fixed-stages/`：固定投影/merge成本及实际adapter阶段诊断。
- `model-numeric-audit.json`：从保存的tensor独立重算的跨运行数值差异。
- `resource-release.json`：全部任务COMPLETE、无活动实验进程、keeper释放记录。

```bash
python3 analysis/audit_kimi_sim_profile.py results/kimi-simulator-profile-20261103/run-r1 --output /tmp/sim-profile-audit.json
python3 analysis/export_kimi_sim_profile.py results/kimi-simulator-profile-20261103 --output /tmp/sim-profile-table.csv
python3 analysis/check_kimi_sim_logits.py results/kimi-simulator-profile-20261103 --output /tmp/sim-profile-numeric.json
```

最后一条需要torch。命令拒绝覆盖已有输出。字段和计时边界见 `docs/kimi-simulator-profile-data-20261103.md`，预设矩阵/资源上限见 `docs/kimi-simulator-profile-protocol-20261103.md`。

原resident-repeat的revoke请求没有阻止其实际执行；保留为额外control，未删除其数值差异或性能样本。所有任务通过课程队列顺序执行，没有同时跑性能任务。88项服务器Kimi测试全过；每个case的CPU/GPU和adapter正确性检查均在性能测量前通过。

## 对后续simulator的约束

现在可以按明确的host/shape/layout/software条件开始构建分层、带不确定性的simulator；holdout保留验收。先约束于当前测量范围，分别模拟串行adapter、packed实验和完整模型，输入实际run结构、线程/缓存状态、分区及依赖。不能从本轮宣称1M准确性、其他硬件可迁移、罕见尾延迟已刻画、并发性能可精确预测，或硬件PCIe/DRAM counters已测齐。覆盖完成与性能模型可信度是两个独立结论。
