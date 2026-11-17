# FlashAttention prefill 候选与实卡组件验证

2026-11-03。用户要求优化 prefill，并允许先取消耗时的 1M 单跳任务。已实现可选 `prefill_backend="flash_tiled"`，默认仍是 `reference`；未修改历史冻结源码及其结果。

后续：[真实整模型首轮验证](kimi-prefill-model-20261103.md)完成一对 16K 预算样本，答案一致、无 OOM，但最大逐位置 logits 相对差异 5.612% 触发预设门槛；尚未批准默认切换。以下保留较早的组件测量。

## 为什么原路径没有使用 FlashAttention

原容量实现以 BF16 完整历史、CPU KV 和有界显存为基础。runner 显式关闭 Flash、memory-efficient 和 cuDNN SDPA；当历史超过一个 KV tile，`exact_mla_attention` 直接执行 FP32 QK、softmax、AV 和分块合并，绕过 SDPA。后续 absorbed/fine10 优化主要接在单 token decode 分支，多 token prefill 保留了这条参考路径。

这不是显卡不能运行 FlashAttention 的证据。本轮已在同一 RTX PRO 6000 Blackwell 上实际调用 PyTorch 2.14.0+cu132 的 Flash 内核并通过校验。

不能仅开启全局 SDPA 开关：CPU KV 分块产生的 attention 输出必须按每块的 softmax 归一化权重合并，不能直接平均；新增 query 的绝对因果位置也不能当作普通左上角三角 mask。Kimi 的 expanded Q/K 宽度为 192，V 为 128，还需处理该内核对维度的约束。

PyTorch 官方 [SDPA 文档](https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.scaled_dot_product_attention.html)说明融合内核有输入限制、非方形 causal mask 的对齐语义，以及不同后端可能有数值差异。当前安装版本的 ATen Flash op schema 已在服务器读取核实。

## 实现

- CPU compressed KV 仍分块传入 GPU，完整历史都参加计算；没有稀疏化、量化或删除历史。
- 完全位于 query 之前的历史块使用内置 `aten::_scaled_dot_product_flash_attention`，得到块输出和 log-sum-exp（LSE）。
- 将 V 从 128 补零到 192，内核输出再截回 128，保留原 attention scaling。
- 用 LSE 在 FP32 中合并块输出；包含新 token 的边界块保留绝对位置 mask 的显式计算。
- 后端不满足 CUDA/BF16/FP16 条件或 Flash 调用失败时明确报错，不静默改用 math 后仍声称 Flash 加速。
- 新分支只接入多 token prefill，不改变原 decode 分支。统计 Flash tile、边界 tile 和应用层 KV payload。

代码：`kvoffload/kimi_prefill.py`、`kvoffload/kimi_capacity.py`。由于使用私有 ATen 接口，升级 PyTorch 后须重新运行兼容性和 LSE 检查。

## 实卡结果：仅 MLA 组件

任务 `69b6312a-6dab-4af5-bfe7-194ba6750339` 经课程队列执行并完成，5 分钟超时上限。使用固定 checkpoint 的第 3 层真实 `kv_b_proj` 权重、合成 Q/压缩 KV、32 heads、512 query tokens、4096 KV tile，BF16。没有加载整个 48B 模型。

每个长度先做数值检查与预热，再交替执行三次 reference/flash_tiled 配对；同步墙钟包含 CPU→GPU KV 传输、MLA 展开、attention 和输出合并。

| 历史长度 | reference 中位耗时 | flash_tiled 中位耗时 | 配对加速比中位数 |
|---|---:|---:|---:|
| 8,192 | 7.09 ms | 5.44 ms | 1.30× |
| 32,768 | 26.50 ms | 9.68 ms | 2.74× |

三次配对范围分别为 1.29–1.34× 和 2.72–2.83×。组件增量峰值 allocated 约从 908.8 MiB 降到 896.7 MiB；这里边界块仍使用显式矩阵，不能声称全部临时显存开销已消除。

Flash op 单块输出相对 L2 误差约 0.20%，LSE 最大绝对误差 `7.15e-7`；完整 tiled 输出相对参考路径的 L2 误差分别约 0.248% 和 0.249%，低于运行前 2% 的组件门槛。所有结果有限，8K 为 1 个 Flash tile + 1 个 masked tile，32K 为 7 + 1。

**这不是整模型 prefill 或真实 1M 提速测量。** 组件测试没有权重占满显存的压力，也不覆盖 KDA/MoE、BF16 路由变化或下游任务准确率。2% 组件误差门槛不是“质量无损”的标准。不能用 110 分钟直接除以 2.74 来预测新耗时。

## 验证及后续边界

- CPU 共 10 项测试通过（6 项新测试和 4 项原容量测试），覆盖不对齐分块、LSE 加权合并、全 mask 行、因果边界、完整小模型接线及 decode 不变。CPU 测试以数学 tile 函数代替 Flash；实际 Flash 由上述 CUDA 探针单独验证。
- CUDA 1 项内核/LSE 检查、2 项 tiled 数值检查、12 条性能记录齐全，离线汇总复核通过。
- 代码编译、shell 语法、源文件哈希及 diff 空白检查通过。
- 下一步应先做真实整模型 32K/128K 的 reference/flash_tiled prefill 配对，核对峰值显存、logits 和任务输出，再评估长 prefill。不自动替换主实验，不自动重投 1M。

证据目录：`results/kimi-prefill-flash-20261103/`，包含 `events.jsonl`、`summary.json`、`source.sha256`、`snapshot/`、环境及设备信息。离线复核：

```bash
python3 analysis/summarize_kimi_prefill_flash.py \
  --events results/kimi-prefill-flash-20261103/events.jsonl \
  --output /tmp/kimi-prefill-flash-summary.json
```

## 原 1M 单跳任务的取消

用户允许因耗时先取消。任务 `1f309cd7-9a85-4a6f-8fe6-6c830140476d` 已收到 SIGTERM 并退出，最后记录 prefill 307200 token，质量记录为 0。wrapper 原始状态是 `FAILED exit=143`；语义状态在本地 `state.json` 标记为 `CANCELLED_BY_USER`，没有伪装成完成，也没有产生新的质量结论。最后日志已保存。原 1M two-hop 失败的单跳归因仍待后续实验解决。
