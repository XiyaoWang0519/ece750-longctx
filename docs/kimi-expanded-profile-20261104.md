# 扩展 simulator 覆盖协议

状态：实现与实卡测量进行中。4K/32K、4线程的384段正式轨迹和40组逐bit数值参考已完成；真实模型预取trace已完成；1M真实状态正在捕获。长配置与独立验收未完成，不能作为扩展覆盖通过证明。

用户于本轮明确授权补测1M、其他线程配置、仓库现有kernel与跨层预取候选。此授权取代历史handoff的“不自动重启1M”对本轮性能profiling的限制；不改变默认、不重跑已取消的质量题、不通知他人。

## 覆盖对象

- 同一Kimi checkpoint、Nebula20、BF16/batch1；性能模拟不预测答案质量。
- 当前expanded/absorbed/selected、split serial/concurrent；prefill reference/flash_tiled在固定4线程下单独计量，包含增量CPU索引构建；GPU索引上传另测并单独验收。不把prefill与decode成本混合。
- 长度扩至1M总token预算，32步decode时最大prefix为1,048,544，不能使用1,048,576 prefix后再追加32步。
- CPU团队1/2/4/6线程；串行路径另测8/12线程，避免把4线程端点误当整台CPU上限。并发两团队使用不相交物理核，明确总核预算；不能用超额线程的加速宣称公平比较。
- decode统一保留fine索引及增量维护，以支持同一状态下后端切换；不把这些总耗时当作关闭索引后的裸kernel耗时。expanded作为仓库原始完整展开baseline补测。
- 固定全局share；加载时选比例，不扩成多用户serving或任意DAG。

## 预取候选必须遵守的数据依赖

full历史位置提前已知，可在前置KDA层期间搬运下一MLA层的历史tile。当前token KV须等下一层计算后追加，不能提前假造。必须有独立CUDA stream、event依赖、有界双缓冲以及异常时排空。

fine10选块依赖下一MLA层query，不能使用尚未产生的真实选块做oracle预取。先验证full预取；fine10若复用前一步选块，只作为显式预测性预取：记录命中、浪费字节、miss补取与等待，最终attention仍消费当前真实选块。若显存容量不足，记录不可行配置，不能隐式缩小工作集后继续声称同一路径通过。

## 数据与验收

旧v3与原始证据保持不变。长上下文训练拟用256K/512K及边界长度，独立新内容384K/768K；1M边界还需独立新输入复测。每个新实现/线程族先数值与容量门槛，再计时。具体训练与holdout清单、seed和源码在测量前冻结；不得用已看过的holdout重新调参后仍称盲测。

每条独立路径要求p50误差≤10%、经验p95≤20%、轨迹总耗时≤10%、至少90%逐步中位数误差≤15%；决策损失≤5%。必须同时检验后端/线程/分工/预取选择，不能只验证固定后端内部share排名。失败保持未认证，定位缺口后以新holdout验证。

性能进程全程不启用profiler，trace使用独立进程；课程gpu-submit独占顺序运行，CPU/内存争用测量明确隔离。先核实1M所需snapshot、双缓冲、GPU峰值容量与运行时间，再提交长任务；不沿用旧5000秒超时导致长prefill被误杀。

“全部覆盖”的验收对象是以上已定义实现与实验参数，仍不能认证未来任意kernel、其他硬件、精度、batch、无限生成长度或答案质量。

## 1M容量实测发现

原FP32索引常驻配置在1M decode正式计时前OOM，证据calibration-1m-t4-r1保留；模型本身约91.5GiB，加约2GiB索引和CUDA开销后不足。新增opt-in CompactCapacityMicroBoundSelector：BF16 KV产生的坐标边界经精确往返检查后以BF16保存，当前层评分仍使用原FP32算术。默认生产类不变。必须通过GPU 1M形状score/selection和真实整模型logits逐bit对照，再重新校准所有长度；不能将FP32旧计时混入compact模型，也不能把原OOM路径改写为成功。
