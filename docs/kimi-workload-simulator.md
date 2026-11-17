# 本地 Kimi workload simulator（开发版）

这是一层可运行的请求/阶段时间线模拟器，复用训练数据拟合后冻结的成本模型。它不等待服务器的独立验收结束，也不读取独立测量来拟合、选择参数或校正成本。**开发逻辑测试通过，不等于性能预测已通过独立验收。**

入口：`analysis/kimi_workload_simulator.py`。冻结模型的原模块及系数不变。

## 运行

从仓库根目录运行；仅需 Python 3.10+ 和 NumPy，不需要 PyTorch、GPU、模型权重、VPN 或服务器连接。11 月 17 日的仓库快照包含下例所需的两份训练轨迹与冻结预测器。完整训练及重新拟合还需本地归档。

```sh
mkdir -p /private/tmp/kimi-sim-demo
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 -m analysis.kimi_workload_simulator \
  --bundle examples/kimi-workload/models-v1.json \
  --scenario examples/kimi-workload/three-requests.json \
  --output /private/tmp/kimi-sim-demo/report.json \
  --trace /private/tmp/kimi-sim-demo/trace.json

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 -m unittest discover \
  -s tests -p test_kimi_workload_simulator.py -v
```

输出采用独占创建，已有文件不会覆盖。`trace.json` 是 Chrome/Perfetto trace 格式，所有时段均为预测，不是实测 profiler trace。示例使用三个到达时间不同的请求和 4K 训练轨迹，各执行16个 decode step；后端分别为 absorbed/full、split/full/concurrent/prefetch、selected/fine10。它用于演示配置接入，不构成质量相同的公平后端排名。

## 当前实现

- 单个常驻模型、batch=1，非抢占 FIFO。到达时只排队；前一个请求完成后才开始下一个请求，按输入顺序打破同到达时间的平局。
- `prefill` 初始化：把整个 prompt 分成32–512 token的块，用冻结 prefill 模型逐块预测，再计入一次索引上传，最后执行捕获范围内的 decode。
- `prepared_prefix` 初始化：显式假设 prefix 已准备好，仅模拟 decode；不计加载、恢复、prefill、索引上传时间。
- decode 使用七个 MLA 层的训练基线选块轨迹和已测配置元数据。CPU/GPU share、serial/concurrent、backend、线程、跨层预取均通过冻结的**整模型每步成本**进入预测。不会再把组件耗时相加而重复计入重叠部分。
- 每个操作独占 `resident_node` 资源。没有构造未经测量的跨请求 CPU/GPU/DMA 重叠。
- 输出每个请求的等待、服务、响应时间，各阶段耗时和每步开始/结束时间，以及窗口内吞吐、忙/闲时间。空闲时间不包括第一个请求到达之前。
- 排程使用每个操作的预测 p50；p95仅是操作注释，不当作总响应时间的p95或置信上界。累计p50也不是整个请求延迟分布的精确中位数。

## 输入与数据隔离

`models-v1.json` 显式固定 decode / prefill 预测器的路径和 SHA256。程序校验模型内容、冻结源码 SHA、两个模型的硬件/数值kernel身份。

每个请求必须写明 `id`、非负有限的 `arrival_ms`、`decode` 和 `initialization`。

- `decode.trace` 只能是该预测器 `training` 清单中唯一登记的路径，**在读取路径内容之前**检查名单；再核对整个文件 SHA 和 `dataset=train`，拒绝混合/holdout数据。
- `decode.workload`、`config_name` 必须在该训练文件中。线程数来自捕获环境，不任意覆盖；`steps` 不能超出实际捕获步数（并且最多32），长度不能超出模型范围与1M上限。
- 每一步必须有七个不同的 MLA 层和合法、不重复的块。不会重复最后一个轨迹步去外推任意长输出。
- prefill backend 必须有冻结模型。初始化与decode组合目前要求4线程，避免编造线程切换成本。容量必须覆盖 prompt+decode，并且在512–1M之间。
- 上传的 payload/capacity 必须匹配 prefill 训练日志里的记录；上传实测耗时不会参与模拟。
- 预测不读取候选的 `samples`、`total_ms`、上传 `timing`；这些字段即使被合成测试替换成无效数据，也不改变时间线。改变真实训练文件则会先被SHA拒绝。
- 没有 fit/tune/evaluate/validation 参数，不调用独立验收入口，`recommendations_enabled` 固定为 false。报告附带所用训练输入、预测器、模拟器与场景的SHA。

## 适用边界与后续

此版本是**训练轨迹驱动的工作负载模拟**，不是生成文本、答案质量评价、cycle-accurate硬件模型或多请求并发serving实现。

prefill多块组合是尚未独立验证的成本组合；捕获的decode是teacher-forced，不能说明真实生成的选择轨迹。输出名称 `time_to_first_decode_completion_ms` 特意不叫TTFT：prefill首token logits、sampling等并未单独建模。权重加载、prefix恢复、请求间状态清理/切换和内存容量可行性也不包含在预测中。预留容量匹配上传训练形状，但组合成整段请求的缓存行为仍需后续端到端验证。

多请求并发、batching、抢占、KV admission/eviction和组件级资源调度应作为后续扩展，需要对应训练测量才能给出可信成本。不能靠读取当前独立验收结果来填这些缺口。

服务器继续原冻结矩阵和独立门槛。最终验收若失败，保留失败证据；模型修正只能使用训练数据，新版本必须配新的独立数据。该开发层不修改服务器控制器、gpu-submit作业、source-v19、冻结矩阵或阈值。

## 训练内分工/预取对比示例

2026-11-15 已跑32K、4线程、full选块、16步、prepared-prefix的20组配对对比：CPU份额0/25/50/75/100% × serial/concurrent × prefetch关闭/开启。每个方案独立从相同起点模拟，不混入队列等待差异。脚本先产生全部预测，再单独读取已登记训练轨迹的六次重复总耗时作描述性对照；没有拟合、独立数据或远端操作。

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 scripts/compare_kimi_workload_training.py \
  --bundle examples/kimi-workload/models-v1.json \
  --trace results/kimi-expanded-20261104/calibration-short-t4-r2/measure.jsonl \
  --workload train-32768 --steps 16 \
  --output-dir /private/tmp/kimi-training-comparison-32k
```

输出目录必须是新目录。完整JSON/CSV/Markdown结果见 `results/kimi-workload-dev-20261115/compare-32k-t4/`。预测最快0%CPU/serial/无预取1261.8ms；训练实测最快0%CPU/concurrent/预取1272.2ms。预测选择的训练实测耗时比实测最快高0.66%，20组训练内最大总耗时误差1.84%；这些不是独立泛化指标。没有据此修改系数或开启自动推荐。
