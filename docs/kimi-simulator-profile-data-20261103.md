# Simulator profiling 数据接口

读取 `run-r1/{base-a,base-b,holdout,resident}.jsonl`，不要混合不同 event 或路径的计时范围。源码、环境、协议随 run 归档。

- `started`：输入/顺序 seed、参数、torch并行库配置、机器/CPU affinity、dtype和固定模型维度、源码hash。
- `components`：独立阶段测量；每操作 `samples` 保存 round、墙钟ms、进程自愿/非自愿context switches和minor faults，`order`记录实际随机顺序。`summaries`只能从原始samples重算。
- `case`：15条完整组件路径（5 share ×3执行路径），同样的raw samples/order。`geometry`保存选中token总数、连续区间数和长度列表、选择hash；每线程CPU affinity保留。CPU数据pin、热缓存或驱逐尝试必须作为输入条件。
- `timeline`：独立诊断运行的host stage区间及CUDA event stream窗口；包含instrumentation开销，不纳入正式latency samples。
- `trace`：独立Kineto Chrome trace文件hash与事件category统计；CPU worker也有manual spans。事件duration可能重叠，不能直接累加推断墙钟。
- `model_loaded`：真实checkpoint revision和常驻显存。
- `model_input`：8K prefix加一个teacher token，完整IDs/hash，prefill墙钟；不是生成质量输入。
- `model_decode`：真实模型同prefix恢复、随机交错的30次token latency；含selector、append、模型各层和CUDA完成；reset/深拷贝在计时外。每层实际selected/cpu/gpu token和payload见dispatch。
- `activity_profile`：真实model的instrumented trace及GPU活动区间并集；不要以此替代无instrumentation的model_decode墙钟。
- `complete` / `failed`：只有complete才能认定该进程的矩阵覆盖完成；所有失败原样保留。

## 路径区别

`packed_serial` / `packed_concurrent`：absorbed Q已生成；GPU分区先gather进复用pinned buffers，CPU分区也gather，然后调用现有partial kernel。含Q回传、KV/位置上传、CPU/GPU attention、partial上传和merge；不含selector、Q absorption、value projection或缓存分配。

`adapter`：直接调用现有split_decode；CPU直接读连续cache views、GPU逐连续run/有界tile搬运。含分区、GPU投影、位置创建/校验、搬运、attention和merge；selector已在计时外给定。不代表packed并发已接入整模型。

真实模型路径：selector fraction0.1或1，并非严格selected_tokens/history==fraction，mandatory sink/recent与块尾会影响实际数量。必须以dispatch字段为准。

## 应用payload与依赖

compressed KV每token为 `(512+64)*2=1152` bytes。设选中数N，CPU数`floor(N*share)`，GPU数为补集：

- KV H2D：GPU数 ×1152 bytes。
- Packed位置H2D：GPU数 ×8 bytes；adapter的GPU位置在设备上创建。
- CPU分区非空时Q D2H：32×(512+64)×4 =73,728 bytes。
- CPU分区非空时partial/LSE H2D：32×(512+1)×4 =65,664 bytes。

这是应用tensor payload，不包含PCIe协议开销、页/缓存流量或整模型append。基础依赖为Q ready→CPU compute→partial ready；GPU分区gather→KV upload→GPU compute；merge依赖两边partial。实际并发程度需要由时间线验证，不能把独立stage简单相加或取max。

## 使用门槛

先运行 `analysis/audit_kimi_sim_profile.py` 检查数量、hash、分位数和跨进程重复性。未通过重复性门槛的点应作为含波动的观测，不可当确定性常数。holdout暂时仅存为未来simulator验收数据，本轮没有用它拟合或调整成本模型。样本数不足以证明罕见尾延迟或跨机器可移植性。
