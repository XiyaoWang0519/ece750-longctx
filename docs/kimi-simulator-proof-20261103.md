# Profiling 对 simulator 的支持范围与独立验收

执行：2026-11-03–04，America/Toronto。入口：[`simulator-inputs.json`](../results/kimi-simulator-proof-20261103/simulator-inputs.json)。预先声明的协议及执行期补充见 [`protocol`](kimi-simulator-proof-protocol-20261103.md)。

现有数据足够建立第一版**限定硬件、软件路径和分工策略的 decode 性能 simulator**：真实模型的固定全局 CPU share、GPU 基线选块轨迹、串行 split 执行，以及通过独立门槛的组件路径。它不保证任意并发流水线与硬件等价。实际模型并发尚未实现，不能把组件并发收益直接当成模型收益。

本轮以独立预测误差、数值复现和分工排序验收，继续追查了状态漂移、线程等待、内部绑核和工作集非线性。累计115,416个正式计时样本；样本数不是充分性的判据。

## 实际通过的验收

原门槛保持：每个留出路径 p50 误差≤10%、经验 p95 误差≤20%；至少90%的逐步中位数误差≤15%；选择的分工相对实测最优损失≤5%；16步 forward 耗时之和的中位数误差≤10%。单层组件另要求每个独立 case 达到10%/20%，不以整模型固定开销掩盖组件误差。

| 证据 | p50最大误差 | p95最大误差 | 分工选择 | 结果 |
|---|---:|---:|---|---|
| 短域第一版：8K/12K独立盲测，12条真实模型路径 | 2.97% | 10.06% | 4组均为实测最优 | 通过 |
| 联合模型：64K独立盲测，6条真实模型路径 | 5.51% | 4.87% | 2组均为实测最优 | 通过 |
| 联合模型：已观察过的8K/12K回归检查 | 2.86% | 11.68% | 4组均为实测最优 | 通过；不算新盲测 |
| 隔离线程池后的packed serial，48个留出case | 4.50% | 10.94% | 各真实层状态的选择损失在5%内 | 全部通过 |
| 同一受控环境的packed concurrent，CPU share=.25，16个case | 6.66% | 8.52% | 完整候选比较的排序损失在门槛内 | 通过 |

64K盲测的16步 forward 总耗时最大误差5.04%；短域首版为1.39%，联合模型短域回归为2.92%。各留出模型路径的16个逐步中位数全部在15%门槛内。

联合预测器只用4K/16K/32K/128K训练时间，冻结后才收集64K时间。它读取GPU基线路径的每层选块，按候选share重新划分，**不需要候选分工已经执行后的选块和路由**。短域首版也做了这一额外检查，结论保持。

主要文件：

- [`model-predictor-joint-v2.json`](../results/kimi-simulator-proof-20261103/model-predictor-joint-v2.json)：真实模型的非负几何成本预测器。
- [`model-long-validation-v2.json`](../results/kimi-simulator-proof-20261103/model-long-validation-v2.json)：未参与拟合的64K验收。
- [`model-short-regression-v2.json`](../results/kimi-simulator-proof-20261103/model-short-regression-v2.json)：联合模型的短域回归检查。
- [`replay-predictor-isolated-v4.json`](../results/kimi-simulator-proof-20261103/replay-predictor-isolated-v4.json)：受控组件成本模型；packed按分工/取回比例插值，adapter按区间/tile/token规模回归。
- [`replay-validation-isolated-v4-audited.json`](../results/kimi-simulator-proof-20261103/replay-validation-isolated-v4-audited.json)：逐case、逐路径的通过/拒绝标记。
- [`validation-table.csv`](../results/kimi-simulator-proof-20261103/validation-table.csv)：预测与实测表。

回归系数是经验参数，不是独立测得的硬件部件耗时；不能把它们或 profiler inclusive 时间解释为GPU busy time。

## 固定的是真实状态

保存并重新加载完整 MLA CPU prefix、selector bounds、KDA recurrent/conv cache、输入IDs，以及真实层的Q/KV、选中位置、投影权重和参考输出。共63个冻结张量文件，约6.01GB；另有原始logits、时间样本和诊断。不是只保存随机seed。

大型张量按已有`*.pt`规则不进入Git，已在释放服务器RAM目录前下载并核验。迁移复现实验时，需要一并复制`artifacts/`、`artifacts-long/`和各run的`*-logits.pt`，核对`evidence.sha256`；只复制源码不含这些资产。

同一变体的独立进程复测中：42组诊断轨迹的Q哈希、选块、MoE路由、logits哈希全部一致；24组保存的完整训练轨迹logits跨进程逐bit一致；396次进程内重复轨迹比较全部逐bit一致。全部张量内容哈希、11个源码快照、样本数和原始分位数通过审计。

这解决了本轮测量中“起始状态是否相同”的可验证性。上一轮额外control的4.523% logits L2漂移仍是未完全归因的历史异常，没有用新结果改写旧记录。

**跨分工比例**的数值运算顺序会变化，后续Q、MoE路由和少量选块也可能变化。因此同时保留真实各路径轨迹，以及固定同一个真实层输入的单层重放。相同token输入不等于内部工作量必然相同。这里不作答案质量、EOS或无损生成结论。

## 并发波动的可复现原因

128K history、fine10、CPU share=.25的packed并发路径，ABBA独立进程对照如下。每条路径200个正式样本，第二半反转交错/连续运行顺序。

| OpenMP等待策略 / 执行顺序 | 两进程p50（ms） | 两进程p95（ms） |
|---|---|---|
| 默认 / 随机交错路径 | 5.969 / 5.799 | 9.789 / 10.927 |
| 默认 / 连续重复同一路径 | 2.123 / 2.081 | 5.221 / 2.127 |
| PASSIVE / 随机交错路径 | 2.357 / 2.289 | 2.556 / 2.577 |
| PASSIVE / 连续重复同一路径 | 1.738 / 1.548 | 2.067 / 1.651 |

仅把Python切换间隔从5ms降到100µs，没有复现PASSIVE在大工作集上的改善。单线程能减少部分短任务开销，却让128K full的并发混合路径变慢，不能统一代替多线程。

前序执行、OpenMP等待行为和线程池状态必须进入成本契约。不能把并发无条件算成`max(CPU,GPU)`，或将随机矩阵的平均数用于任意真实程序顺序。诊断timeline与clean timing分开；前者改变执行状态，不能替代后者。

随后核实：原“入口绑核”后仍有3个内部线程允许使用0–23全部逻辑CPU。修正实验在`torch.set_num_threads`之前限制全部启动线程，在worker初始化之前设置其核心组，并在每个case热身后核验所有线程掩码。最终受控环境：主线程/其计算线程0–3、CPU worker/其计算线程6–9；实测11个主侧/驱动线程与4个worker侧线程均符合掩码，没有SMT核心混入。

工作集规模也有非线性。同一真实训练Q/KV的prefix派生输入，packed串行全CPU attention在4097、8192、12288 token附近约为1.21、3.00、5.08ms。额外测了中间长度和8192/8193、12288/12289的tile边界。这支持工作集相关成本建模；没有硬件计数器，不能断言具体L3 miss率或DRAM饱和。

服务器`perf_event_paranoid=4`拒绝了包括task-clock在内的perf事件。保留拒绝记录、`/proc`逐线程CPU运行/运行队列等待统计、线程CPU时钟、掩码及GPU遥测；没有改系统权限。软件调度归因有控制实验支持，硬件带宽因果归因仍有限。

## 失败没有消失

默认等待、随机交错的第一版组件预测器未通过独立验收，原始数据保留。其packed特征曾误用原始选块区间数，后来按gather后的连续计算区间修正。PASSIVE但未固定内部线程的中间候选，训练残差仍过大，没有获得验证通过标记。

最终受控组件预测器的144个留出点中，两个点仍未满足10%的p50门槛：

| 路径 | 失败点 | p50误差 | 处理 |
|---|---|---:|---|
| 单层adapter，CPU share=1 | hold8K/full/step0/layer26 | 10.32% | 该变体拒绝自动预测/决策 |
| packed concurrent，CPU share=1 | hold12K/full/step15/layer3 | 12.39% | 该变体拒绝自动预测/决策 |

其余142点满足p50门槛，144点均满足p95门槛。没有将10.32%四舍五入成通过，没有放宽阈值、删除点或反复运行直到偶然通过。packed serial三个分工比例全部通过；adapter与packed concurrent各自的share0/.25通过。全CPU worker路径不等于inline串行全CPU路径，成本不能互换。

组件报告曾把full/fine10和不同层样本混为一个分布，错误影响聚合判断；已按fraction分开，以每个真实层状态分别验收和比较分工，并新增回归测试。原报告保留，`*-audited.json`为正确结果；两个逐case失败在修正前后均保留。

真实完整模型share1的独立**总耗时**门槛通过，不代表每个内部组件也有相同精度。第一版simulator可以使用已验证的完整调用模型；任意重组阶段或逐层改变配比必须另做组合验证。

## 输入契约与复现

真实模型范围：同一CPU/GPU和冻结软件栈、Kimi BF16、batch1、4个intra-op线程、1个inter-op线程、禁用TF32；reference prefill，20个FLA KDA +7个MLA，短卷积仍为PyTorch reference fallback。训练prefix4K/16K/32K/128K，连续16个teacher-forced步骤；每条路径1次完整热身轨迹+6次正式轨迹，只在轨迹之间恢复状态。另保留少量16步上限的greedy执行控制。

完整模型保留原进程允许的0–23逻辑CPU掩码，启动记录已核对一致。隔离组件另使用两个各4核的物理核心组，并发计算核心预算为8，不能把它误写成总共只用4核。两种环境的成本分别标注。

CPU share为0/.25/1，selector fraction为.1/1；实际选中数量和边界按记录取值，fine10不强制等于恰好10%。CPU share只分配MLA选中KV的attention计算，权重/KDA一直在GPU。

正式模型时间是forward到CUDA完成的墙钟，含selector、当前KV append和所有层；不含模型加载、tokenization、prefix恢复、诊断哈希与argmax。16步总耗时是forward时间之和，不是包含所有应用逻辑的服务请求时延。

组件使用真实4K/16K层状态校准、8K/12K独立状态验证，另有训练prefix派生点。packed不含Q absorption/最终value projection/selector；单层adapter含投影但不含selector/current append。组件无完整模型权重常驻，不能直接替代resident模型成本。受控核心组、等待策略和执行顺序必须匹配。派生校准覆盖部分相同形状，组件留出检验的是新真实张量和独立进程，不声称所有形状均未见过。

```bash
python analysis/audit_kimi_sim_proof.py results/kimi-simulator-proof-20261103 --output /tmp/kimi-proof-audit.json
python analysis/kimi_sim_predict.py evaluate \
  --input results/kimi-simulator-proof-20261103/long-validation-r1/validate.jsonl \
  --predictor results/kimi-simulator-proof-20261103/model-predictor-joint-v2.json \
  --output /tmp/kimi-proof-model-validation.json
```

需要torch/numpy。输出exclusive创建，避免覆盖历史。源码和命令冻结在11个run目录中；GPU一律经课程队列顺序运行。17项本地协议/预测器测试通过；两次捕获任务的15项CPU/CUDA检查通过；所有重放执行真实CUDA数值检查，隔离线程池的58个训练/验证case核验掩码。

不外推到1M、其他硬件/模型/精度、batching、优化后的短卷积、prefill流水线、任意交错并发或逐层在线分工。经验p95不是罕见尾延迟SLA。完整simulation框架和生产加载时自动校准尚未实现，默认kernel和配置保持原样。

11个实验快照全部COMPLETE。内容审计见[`audit.json`](../results/kimi-simulator-proof-20261103/audit.json)，服务器传输校验见`remote-evidence.sha256`，最终资源释放见`resource-release.json`。没有运行1M、commit/push或通知他人。
