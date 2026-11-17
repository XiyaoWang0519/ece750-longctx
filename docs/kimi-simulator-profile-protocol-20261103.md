# Simulator 输入 profiling 协议（2026-11-03）

本轮只补齐指定范围的测量，不开发 simulator、不优化 attention kernel、不改变默认、不运行 1M。冻结源和协议在 `results/kimi-simulator-profile-20261103/run-r1/`。原结果不覆盖。

## 覆盖范围

| 阶段 | 目的 | 配置数 |
|---|---|---:|
| base-a / base-b | 同一输入、两个独立进程、不同随机顺序，验证复现性 | 各 26 |
| holdout | 未参与基础矩阵的长度、比例、线程组合和新输入 seed，留给后续 simulator 验证 | 5 |
| resident | 同一组件协议，真实 BF16 48B 权重常驻 GPU，和 standalone 配对 | 8 |
| resident-repeat | 独立进程、不同测量顺序，重复权重常驻矩阵和真实模型 | 8+10 路径 |
| real model | 8K 真实 prefill，恢复相同 cache 后计时一个 teacher token；真实 full/fine10 selector | 10 路径 |

基础历史长度 4K/16K/64K/128K；块大小 128/4096；10%/100% 选择；主要 4 threads，并有 1/12 threads 对照。另有 256MiB CPU 和 256MiB GPU 缓存驱逐尝试、主线程/CPU worker 入口线程 affinity 探针。记录所有可见线程的 affinity，不假定内部 OpenMP pools 已完全隔离。

每个配置比较 CPU share 0/0.1/0.25/0.5/1，每个 share 分别测 packed serial、packed concurrent、实际 contiguous adapter。每项 5 warmup +30 正式样本；每轮随机打乱所有路径，记录实际顺序。独立组件另测 gather、BF16→FP32、CPU/GPU attention、H2D/D2H、Q D2H、partial H2D、launch、sync。计时为 host wall 至 CUDA 完成；显式记录组件的 allocation 和同步范围。固定 BF16 存储、FP32计算、H32/R512/shared64/NoPE128/V128，禁用 TF32。

目标共 65 配置 ×25 操作 ×30 次 =48,750 原始组件/路径样本，加 300 个真实模型 token 样本；独立 resident-repeat 再增加 6,000 组件/路径样本和 300 个模型样本，总计 55,350。各轮源码完全相同；base order seeds 11/29、输入 seed750；holdout seed1750/order41；resident seed750/order53，resident-repeat order71。

## 时间线与扰动

不对正式延迟样本加 profiler。预先指定的代表场景另采 CPU stage 起止、CUDA stream event 窗口和 Chrome/Kineto trace。CPU worker 的人工时间线用于补充 profiler 跨线程覆盖限制。CUDA stream event 窗口可能包含等待，不能等同于 GPU busy time；host inclusive 时间、CUDA窗口和kernel duration不可相加。

真实模型 trace 使用原 `KimiActivityProfiler` 标注 KDA、MLP/MoE、norm、embedding、MLA projection 和 attention；保存真实 CUDA活动及其区间并集。旁路记录 GPU温度/频率/功耗/利用率和内存、每次运行的进程上下文切换/小页错误。它们帮助解释异常，不等同于硬件带宽计数器或 OS scheduler trace。

## 真实模型协议

固定原 revision，BF16 checkpoint，权重和 KDA 留 GPU。8192 token reference prefill后，针对 selector fraction0.1/1 ×5 CPU share恢复相同KDA和MLA prefix，测同一 teacher token；restore不计入decode墙钟，selector、当前KV append、全部模型层和完成同步计入。保存输入IDs/hash、raw logits、top1、dispatch/选择/逻辑payload字段。这个实验是执行性能和数值对照，不是生成答案质量测试。

## 数据验收与资源

先通过全部88项Kimi测试（含实际CUDA）。完整性验收检查源码hash、配置/样本数、随机顺序、原始样本重算p50/p95、分区和真实模型dispatch、trace中实际CUDA活动。跨进程同配置p50相对差10%是运行前设置的复现性观察门槛；不因失败删除样本或放宽门槛。30次样本的p95只是经验分位数，不代表罕见长尾已被刻画。

只有一个gpu-submit任务，物理CPU0–11；阶段顺序执行，独立Python进程。基准每轮1800s、holdout900s、resident+真实模型1500s硬上限，首个任务总预算低于队列上限；resident-repeat 另一个队列任务硬上限1800s，顺序执行。home超配额，使用独立`/dev/shm/group1-kimi-simprofile-20261103`，keeper保持至证据下载和核验完成。结束后释放自己的进程，不删除历史资产。

“覆盖完成”只表示以上矩阵完成，不能表述成已建立近似真实硬件的simulator。1M、其他GPU/CPU、其他模型、极端尾延迟、硬件PCIe/DRAM counters、prefill流水并发仍在范围外。

## 执行期补充（保留全部数据）

原 resident-repeat 任务收到 revoke 请求后仍实际执行；其结果作为额外独立对照保留，不删除或改写。resident-repeat-v2 只在正式计时全部结束后增加10种真实selector布局重放，记录每层block IDs；timed代码和kernel不变。最终有3轮独立权重常驻/真实模型数据。

另排队180秒有界的fixed-stages任务：以100样本分别测Q absorption、value projection和GPU merge；在计时外给实际adapter的内部函数增加嵌套stage窗口，验证instrumentation前后输出逐bit一致。它补足packed时间线没有覆盖的投影/实际连续区间路径。基础/常驻原始样本共60,750，真实模型900，固定阶段300，总计61,950；另外还有独立instrumented时间线/trace。

真实模型日志显示causal_conv1d短卷积使用PyTorch reference fallback；本轮保留当前环境，不在测量过程中安装或切换kernel。后续simulator必须绑定这一软件路径，不能把这些数字直接用于优化后的短卷积实现。
