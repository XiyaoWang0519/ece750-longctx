# 真实整模型并发与独立分工验证

状态：真实整模型并发与冻结预测器独立验收均已完成。72/72条路径、12/12组分工决策通过预先冻结的门槛。当前可以支撑4K–128K、full/fine10、固定全局share的真实串行和层内并发实验；不意味着完整1M实验范围或任意新调度已获得硬件等价保证。

协议：[kimi-concurrent-protocol-20261104.md](kimi-concurrent-protocol-20261104.md)。数据根：`results/kimi-concurrent-20261104/`。

## 实际实现与计时对象

`KimiCapacityOffload`新增显式`split_execution='concurrent'`。七个MLA层共用持久CPU worker：先完成absorbed query的D2H，再并行执行CPU partition与GPU partition，等待CPU结果后按逐头LSE合并，最后在GPU投影。分区、分块、计算精度与合并顺序和串行对照相同。异常路径也先等待worker结束，再允许上层恢复或释放KV。

权重、20个KDA层及状态仍留GPU，CPU share只表示选中MLA attention计算的分配。选中位置按绝对位置排序，再以固定全局share切分。默认执行方式仍为serial；没有跨层预取或逐层在线调度。

混合分工时，单个MLA层的依赖关系如下；相邻层仍按模型原顺序执行。

```mermaid
flowchart LR
    A[KV append与选块分区] --> B[GPU吸收Q]
    B --> C[Q复制到CPU并完成同步]
    C --> D[持久CPU worker读取KV并计算partial]
    C --> E[GPU分区KV搬运与partial计算]
    D --> F[等待CPU结果并搬回GPU]
    E --> F
    F --> G[逐头LSE合并]
    G --> H[GPU value与output投影]
```

真实48B模型的干净4K/16K/32K/128K校准中，40组同share的串行/并发完整logits逐bit一致；定向补测另有20组同share数值对照通过。隔离的诊断采集中，原主校准的56个混合MLA CPU分支区间均与真实CUDA kernel活动重叠，串行对照为0。这里的CPU区间是分支经过时间，不等于所有CPU核心持续忙碌时间。

正式性能数据使用无profiler的同步model forward墙钟，包含选择器、当前KV append和所有层；不包含模型加载、tokenization、prefix恢复、诊断哈希和argmax。连续步骤之间正常推进状态，仅在整段轨迹之间恢复。不能把forward耗时之和写成完整服务请求延迟。

## 发现并修复：profiler影响后续“干净”计时

最初主校准每个workload之后采集CUDA trace，下一workload继续计时。定向补测不采trace，两者同输入的GPU0基线在16K/32K/128K相差约15–16%，尽管Q、选块、MoE路由和logits哈希相同。GPU核心、显存时钟中位数也相同。

随后在真实16K驻留模型上做两个新进程对照：每个进程先正式计时，再做observer-only诊断并复测；最后一个进程运行CPU+CUDA profiler，另一个做同样前向的observer-only sham。每个阶段都有完整热身和六段16步轨迹。

| 路径 | profiler前p50 | profiler退出、重新热身后p50 | 增幅 | sham增幅 |
|---|---:|---:|---:|---:|
| full / GPU0 / serial | 57.447 ms | 68.700 ms | 19.59% | -0.16% |
| full / CPU25% / concurrent | 60.207 ms | 70.709 ms | 17.44% | +0.13% |
| fine10 / CPU25% / concurrent | 59.600 ms | 70.834 ms | 18.85% | -0.35% |

按整段轨迹重采样的95%区间：profiler三条路径的增幅分别约19.42–19.80%、17.16–17.72%、18.30–19.50%；sham区间全部落在约±1%内。同变体跨phase/process logits哈希完全相同。[原始控制汇总](../results/kimi-concurrent-20261104/profiler-residue-summary.json)

这证明该软件栈上，profiler会给同进程后续未插桩前向留下可复现的额外开销；没有声称已定位其内部实现机制。仅把诊断移到计时区间外不足以隔离该影响。

修正后的正式校准和验证进程从始至终不调用profiler，诊断trace只作为单独的并发证据。fitter显式拒绝含profiler的计时进程。初始`calibration-r1`计时和`predictor-v1/v2.json`保留，排除出最终干净校准，不回写旧数据。

## 冻结预测器与独立验证

当前冻结版本为`predictor-v3.json`，冻结记录为`predictor-freeze-v3.json`。只使用：

- `calibration-clean-r1/calibrate_clean.jsonl`：4K/16K/32K/128K，share0/.25/.5/.75/1，full/fine10，serial/concurrent。
- `refinement-r1/refine.jsonl`：同四个前缀的full/concurrent share.1/.2/.3/.4，以及新进程的full/share0/serial对照。

干净主校准与独立补测的GPU0基线差分别为0.40%、0.53%、0.19%、0.89%。训练内按整档长度或整档比例留出的CV：p50最大误差6.39%，p95最大8.53%。这是训练内模型选择结果，不能代替独立验收。

独立验证使用此前只捕获状态、未测decode耗时的24K结构化记录和96K新文本；每条路径32个连续teacher-forced步骤、六段正式轨迹。九个share为0/.125/.25/.375/.5/.625/.75/.875/1，其中四个比例未参与拟合。两个输入×两个fraction×两个执行方式×九个share，共72条路径。验证进程启动时记录冻结预测器哈希，结束时再次核验。

每条路径要求p50误差≤10%、经验p95误差≤20%、至少90%的逐步中位数误差≤15%、整段forward耗时中位数误差≤10%。分别在serial、concurrent及两者合并候选中检查决策：所选分工的实测p50相对实测最优损失≤5%。不放宽门槛，不用全局平均掩盖单条路径失败。

**独立验收通过，未使用验证数据重新拟合。** 432段轨迹、13,824个正式token计时，36组同share串行/并发完整logits逐bit一致。全部72条路径各自满足门槛，无删除配置或放宽门槛。

| 验收项 | 最坏实测结果 | 运行前门槛 |
|---|---:|---:|
| 每条路径p50预测误差 | 7.20% | ≤10% |
| 每条路径经验p95预测误差 | 6.54% | ≤20% |
| 32步forward总耗时中位数误差 | 6.93% | ≤10% |
| 逐步中位数误差 | 最大8.21%；每条路径100%步骤通过 | 至少90%步骤≤15% |
| 12组候选选择的实测损失 | 最大1.54%；10组精确选中实测最快 | ≤5% |

12组分别包含两个输入、两个fraction下的serial、concurrent与联合候选选择。联合选择允许在两种执行方式及所有share间挑选，四组的最坏损失仅0.0501%。最大1.54%的偏差来自24K/fine10只允许concurrent时选择CPU87.5%，实测最佳为CPU75%。原始门槛结果见[validation-v3.json](../results/kimi-concurrent-20261104/validation-v3.json)，逐路径与逐决策表保留所有结果。

## 并发实际带来多少收益

以下是独立验证完整forward的p50，单位ms。GPU/CPU比例只针对MLA attention，其他模型计算仍在GPU；GPU0使用本轮同一split算法。

| 输入 | GPU0串行 | CPU100%串行 | 最佳混合并发 | 混合比例 |
|---|---:|---:|---:|---:|
| 24K / full | 66.916 | 103.843 | 68.450 | CPU12.5% |
| 24K / fine10 | 67.148 | 57.704 | 62.341 | CPU75% |
| 96K / full | 147.820 | 294.905 | 148.118 | CPU25% |
| 96K / fine10 | 166.899 | 113.768 | 126.151 | CPU87.5% |

本批四种输入下，最佳混合并发均未超过最佳端点：full偏向GPU0，fine10偏向CPU100%串行。96K/full的差异只有约0.20%，不能据此声称有稳定优劣。完整候选还包括CPU0的concurrent入口；该入口没有CPU分支，不能把它比serial快约0.38%的24K记录解释成重叠收益。

结果与当前实现的依赖关系一致：重叠仅发生在七个MLA层各自的partial阶段，query D2H、join、partial H2D、merge、projection以及其余模型层仍在关键路径上。fine10只处理少量选中KV，CPU端点避免GPU分区搬运与双分支合并；混合可能节省部分计算，却增加固定成本。独立数据确认了最终选择，但没有把完整耗时差精确归因给每一个阶段，不能将相关性写成已识别的硬件成本。

六次重复的各路径p50极差最大7.56%，全部重复和尾部样本保留。上述经验p95不是罕见尾延迟或服务SLA保证。[比较及重复波动明细](../results/kimi-concurrent-20261104/summary.json)

## Simulator的含义与边界

这是给当前真实split实现建立的经验性能simulator：输入GPU基线的每层选块轨迹，按候选share重新划分，使用几何特征及训练数据选出的成本曲面预测完整forward。它不读取候选分工的计时、选块或MoE路由。训练内CV选择模型；系数不是独立识别出的物理部件耗时，不能拿来任意拼接新调度DAG。

硬件固定为Nebula20的Threadripper PRO9945WX与RTX PRO6000 Blackwell Max-Q96GB，Kimi revision `e1df551a447157d4658b573f9a695d57658590e9`、BF16、batch1、reference短卷积fallback、key tile4096、TF32关闭。主线程团队固定物理核0–3，worker团队6–9，各4线程，共8核预算；OpenMP PASSIVE，interop1。硬件/驱动、计算源码、Torch/CUDA与线程上下文不匹配会拒绝预测。

范围是4K–128K内的固定全局分工、full/fine10、当前串行及层内并发路径。GPU0是同一split算法的GPU分区对照；这些结果不自动代表默认absorbed/selected后端或更换kernel之后的性能。没有外推到1M、超过已验证步数的长期生成、其他硬件/精度、batching、跨层预取、逐层动态策略或罕见尾延迟。性能simulator不预测答案质量和EOS。

证据已完整归档：761份远端文件逐一SHA256通过，六份真实前缀原始张量的语义哈希通过。142组串并行logits、1,524组重复比较、142组诊断Q/选块/output/路由对照和88组跨进程诊断匹配均通过；20份trace包含70个并发MLA区间重叠、70个串行区间零重叠。主验收使用9,600个干净训练计时和13,824个独立计时，受profiler污染的旧计时及控制实验另存。

删除候选计时记录后的`baseline-only.jsonl`与完整日志生成的72个预测、四组联合建议完全一致。最终实卡运行前的18项组件/状态测试通过，冻结拟合源码和五份计算kernel哈希均核对一致。六项GPU任务均COMPLETE，无活动实验进程；keeper已核实身份并释放。原始文件约5.36GB（十进制），重复训练前缀复用了经哈希验证的本地副本。清单`evidence.sha256`同时覆盖本地分析与最终报告；`remote-evidence.sha256`保留远端原始清单。

入口：[simulator-inputs.json](../results/kimi-concurrent-20261104/simulator-inputs.json)、[audit.json](../results/kimi-concurrent-20261104/audit.json)、[validation-table.csv](../results/kimi-concurrent-20261104/validation-table.csv)、[decision-table.csv](../results/kimi-concurrent-20261104/decision-table.csv)。默认后端未更改，没有重启1M实验。

## 验收与使用入口

在项目根目录、具备NumPy的Python环境中运行冻结验收。输出文件采用独占创建，避免覆盖历史结果：

```bash
python analysis/kimi_concurrent_simulator.py evaluate \
  --input results/kimi-concurrent-20261104/validation-r1/validate.jsonl \
  --predictor results/kimi-concurrent-20261104/predictor-v3.json \
  --output /tmp/kimi-concurrent-validation-recheck.json
```

通过独立验收且完整证据审计完成后，导出的`simulator-inputs.json`给出输入契约；`validation-table.csv`和`decision-table.csv`保留每条路径及每组决策，不能只检查总平均。模拟命令使用只保留GPU基线选块记录的输入：

```bash
python analysis/kimi_concurrent_simulator.py simulate \
  --input results/kimi-concurrent-20261104/validation-r1/baseline-only.jsonl \
  --predictor results/kimi-concurrent-20261104/predictor-v3.json \
  --validation results/kimi-concurrent-20261104/validation-v3.json \
  --shares 0 .125 .25 .375 .5 .625 .75 .875 1 \
  --output /tmp/kimi-concurrent-predictions.json
```

输入须附同次运行的冻结kernel源码及硬件记录供核验。新的输入需要GPU基线的真实选块轨迹；这不是只凭上下文长度或文本就生成完整硬件执行过程的模拟器。未提供通过验收的匹配预测器记录时，代码只输出性能估计，不启用自动分工建议。
