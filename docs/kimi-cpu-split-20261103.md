# Kimi CPU MLA 与隔离 profiling（2026-11-03）

两条开发线已并行完成：压缩 latent CPU attention、CPU/GPU partial 合并、显式 split 接口，以及基础搬运/真实 kernel/受控并发 profiling。实卡 86 项测试全部通过，12 个真实维度组件通过 FP64 oracle 检查；真实 48B checkpoint 的 512-token prefix + 4 teacher-forced token 检查完成。默认 reference 未改、未启动 1M、未 commit/push。

实际串行 adapter 的 8K held-out 延迟预测最大误差 8.49%；整个成本模型因 packed 并发路径的不稳定性，仍判定 `heldout_validation_failed`，没有输出已验证分工建议。不能据此声称整模型提速或长上下文质量通过。

## 实现与接口

- `kvoffload/kimi_cpu_attention.py`：GPU 吸收 Q 的 key 投影；CPU 直接使用 BF16 compressed latent/shared KV，以 FP32 计算 `[H,Q,R]` partial output 和 `[H,Q]` 自然对数 LSE。按每头 normalizer 合并后，在 GPU 做一次 value 投影。支持绝对因果位置、空分区、非整块尾部、sinks/recent 去重与完整不重叠覆盖检查。
- `kvoffload/kimi_split.py`：选中集合按固定比例分区；CPU 读连续 cache views，GPU 只搬它负责的有界 tiles。支持 full 或现有 fine10 选块集合。当前整模型 dispatch 为串行；并发仅在独立 benchmark 中实验。
- `KimiCapacityOffload(..., decode_backend="split", split_cpu_share=...)`：显式启用，比例包含 0 和 1；默认参数保持原样。权重和 KDA 留 GPU，历史不展开成每头 K/V，不做量化。未实现自动模型加载校准或在线 scheduler。
- `bench/kimi_split_profile.py`、`analysis/kimi_split_cost.py`：隔离测量、原始样本和同机插值模型；不能跨机器、形状、线程、布局、路径混用或外推。

CPU 测试覆盖不同 head 数、BF16/FP32、0/部分/100% 分区、不均匀/极端 scores、空 partition、非连续选择和因果边界。微型整模型测试包括 full 及 fine10 所选 union；性能数据中的随机选块仅模拟相同存储/访问形态，不包含 fine10 ranking 成本。

## 正确性结果

本机 86 项测试中 85 通过、1 项 CUDA 测试按预期跳过；服务器相同 86 项全部通过。此前独立 CUDA partial 阶段也通过 9 项测试。

12 个实卡组件检查使用 H=32、rank=512、NoPE=128、shared=64、V=128，257-token 历史；full/非连续目标 × FP32/BF16 × CPU share 0/0.25/1。相对 FP64 展开 oracle，最大相对 L2：FP32 `2.8204e-7`，BF16 `4.3898e-5`。BF16 最大绝对误差 `0.000244140625`。

真实模型固定 revision `e1df551a447157d4658b573f9a695d57658590e9`。共同 reference prefill 512 token 后，恢复相同 KDA cache、MLA prefix，输入相同 4 个 teacher token。每个 split 配置实际调用 28 次（7 MLA 层 × 4 token），7 层 cache 均到 516。

| Decode 路径 | CPU share | 相对 absorbed 的 logits L2 | 最大绝对差 | Top-1 一致 |
|---|---:|---:|---:|---:|
| absorbed | 0 | 0 | 0 | 4/4 |
| expanded reference | 0 | 0.8760% | 0.425781 | 4/4 |
| split | 0 | 0.6076% | 0.136719 | 4/4 |
| split | 0.25 | 0.7502% | 0.203125 | 4/4 |
| split | 1 | 1.0187% | 0.375000 | 4/4 |

输入 IDs/hash、逐配置 top-1 IDs、每层 dispatch/搬运字段、汇总差值均保存。未保存完整 logits tensor，因此差值只能核对记录值与验证代码，不能独立重算。这里没有生成答案、EOS 或吞吐测量；不能用这 4 个位置代替任务质量，也没有将旧 5% raw-logit 门槛移作本次验收规则。

## 资源与 profiling 协议

开发在本机并行；服务器性能阶段串行独占一个课程 `gpu-submit` allocation。服务器为 Threadripper PRO 9945WX，使用物理核心 0–11（不用 SMT siblings）；单张 RTX PRO 6000 Blackwell Max-Q，torch 2.14.0+cu132。整个源 cache 在 CUDA 测量中预先 pin，BF16 存储/FP32 运算与 adapter 一致。

fit 历史 1K/4K/16K，独立 held-out 8K；线程 1/4/12，访问块 128/4096，取回比例 10%/100%，CPU share 0/0.25/0.5/1。每点 2 warmup + 5 原始样本，完成同步墙钟计时。48 种几何配置、1104 个 measurement 记录，profiling 本身 11.498 秒，不含模型加载/正确性阶段。只有单轮、固定测量顺序、热缓存/复用 buffers，不能当作持续 DRAM/PCIe 峰值带宽。

三种路径分别建模：

1. `dispatch_serial`：实际 adapter，包含分区、Q absorption、CPU 原地读取、Q D2H、GPU KV H2D、位置构造/校验、partial H2D/merge、value projection 和完成同步；不含 selector、当前 KV append 和其他模型层。
2. `split_serial`：预分配 staging、CPU/GPU 两份 gather 的 packed 基准；含搬运/attention/merge，排除 Q absorption、value projection、buffer 分配和 selector。
3. `split_concurrent`：相同 packed 路径，CPU worker 与主线程 GPU 分支有意重叠；记录 worker 线程数，并包含实际 CPU packing/attention 争用。没有把独立阶段简单相加或取 max。

单独保存连续读取/复制、分块复制、gather、BF16→FP32、pinned H2D/D2H、同步/launch、CPU/GPU attention。例：16K full retrieval、4 threads 的 CPU kernel 约 5.00 ms、GPU kernel 约 0.54 ms；18.87 MB 应用 KV payload 的 H2D 约 0.338 ms。这是指定热缓存组件路径的墙钟结果，不是硬件 PCIe 计数。

## 分工与成本模型结论

实际 adapter 的 48 种配置中：CPU share 0 最快 38 种，share 1 最快 10 种，没有 mixed share 最快。100% retrieval 均优先 GPU。CPU 优势主要出现在 fragmented 128-token blocks、10% retrieval：

| 实际串行 adapter，4 threads | CPU share 0 | CPU share 1 |
|---|---:|---:|
| 8K history，128-token blocks，10% | 2.478 ms | 1.334 ms |
| 16K history，128-token blocks，10% | 4.068 ms | 2.098 ms |
| 8K history，4096-token blocks，10% | **0.538 ms** | 0.694 ms |

以上是组件内观察到的最小值，不是稳定部署建议。CPU 优势可能主要来自避免多次 GPU dispatch/校验/搬运开销；packed GPU 路径说明还有优化空间，不能宣称 CPU attention 普遍优于 GPU。

成本模型只拟合 fit 长度，对 held-out 数据做线性插值检验。运行前固定最大相对误差 25%，不放宽门槛：

| 路径 | Held-out 点数 | 平均绝对相对误差 | 最大误差 | 超过 25% |
|---|---:|---:|---:|---:|
| 实际 `dispatch_serial` | 48 | 2.686% | 8.491% | 0 |
| Packed serial | 48 | 6.613% | 40.883% | 1 |
| Packed concurrent | 48 | 20.235% | 418.828% | 5 |

全局模型门槛失败，`recommendations=[]`；候选仅保留在 `exploratory_candidates`。实际串行子集满足同一个 25% 数值条件，但不据此绕过全局失败。最差并发 fit 点的原始样本为 1.17–13.45 ms，而对应 8K held-out 中位数为 0.559 ms；没有删掉异常值。调度/线程争用是可能原因，当前未采集 trace，不能确定归因。

下一项若继续，应限定为真实 selector 的 fragmented 10% 场景、4 threads、share 0 与 1 的交错重复配对，再决定是否需要更长上下文或自动加载校准。当前没有依据扩大 mixed-share sweep、上线并发路径或重启 1M。

## 证据、复算和失败记录

`results/kimi-cpu-split-20261103/summary.json` 为审计摘要，`server-r2/` 保存完整源码 hash、协议、环境、原始 samples、组件/model events 和成本摘要。首轮 `server-r1/` 因漏打包两个历史 audit-test fixtures 失败，84/86 测试通过，未进入 profiling/model；失败日志原样保存。r2 仅补齐只读 fixture 后全量通过，未修改旧结果。

成功任务 `2c855d57-ab4a-49f8-a3c1-f7cf459c83a1`，最终 `COMPLETE`。证据下载后核实没有活动实验进程，已释放 SSH keeper；记录见 `resource-release.json`。home 超软配额，因此实验使用独立 `/dev/shm`，未删除历史资产。

```bash
python3 analysis/summarize_kimi_cpu_split.py \
  results/kimi-cpu-split-20261103/server-r2 --output /tmp/kimi-split-audit.json
python3 analysis/kimi_split_cost.py \
  results/kimi-cpu-split-20261103/server-r2/profile.jsonl \
  --output /tmp/kimi-split-cost.json
```

两条命令拒绝覆盖已有输出。开发分工/资源计划见 `docs/kimi-cpu-split-plan-20261103.md`；原 1M 质量门槛和此前 128K 组合结果的边界保持原样。
