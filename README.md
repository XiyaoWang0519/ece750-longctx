# ECE 750 Group 1：Kimi Linear full-attention KV 卸载

课程要求代码不要放公开仓库，这个仓库请建成 **private**（GitHub 私有或 git.uwaterloo.ca）。

## 当前执行计划（2026-10-31）

主实验已切换到 **Kimi Linear 48B-A3B，BF16，单张 RTX PRO 6000 96 GB，batch 1**。完整范围、已完成证据和下一步见 [执行计划](PLAN.md)。Qwen 保留为历史 baseline。

最新真实 1M 同轮对比：完整 absorbed 基线 4.32 token/s，fine10 7.89 token/s，decode 约提速 1.83 倍，应用层 KV 搬运量减少约 90%。四道近 1M 合成题两种方法均为 3/4，**质量门槛未通过**；不能宣称普遍无损。约 110 分钟的共同 prefill、重置和索引上传未包含在 decode 提速中。

CPU 搬运在 Kimi 中已实现并测量；CPU attention 仅在历史 Qwen B3 跑过。Kimi CPU attention 和 CPU/GPU 动态分工尚未实现／验证；fine10 是 query-dependent 选块、固定约 10% 预算。

接下来先核实质量协议和失败样本，再冻结补充配对评测、归档可复现版本与结果；团队分工和实验规模待确定。本次仅更新执行计划，已提交 proposal 保留原样。下述旧实现说明按其历史环境阅读，不作为当前 Kimi 待办或当前实验状态。

## 历史 Qwen baseline 说明

## 目录

```
bench/
  common.py          统一结果格式：每次运行往 results/results.jsonl 追加一行 JSON（机器、版本、git commit 自动带上）
  check_pcie.py      核实 PCIe 带宽（同时给 GB/s 和 GiB/s）和负载下协商的链路宽度
  check_gdn.py       fused GDN kernel（flash-linear-attention / causal-conv1d）在这张卡上能不能跑
  cpu_attn_micro.py  CPU decode attention 微基准（FP32 vs FP16 存储，1%/5% 预算或整段 context）
  run_decode.py      端到端：chunked prefill + N 步 decode，--method b1/b2/b3，带分项计时
kvoffload/
  cpu_attention.py   CPU 上的单 query GQA attention，返回 LSE，带 merge_partial（Stage 3 合并用）
  baselines.py       B2（每步整份拷回 GPU）和 B3（CPU 上 FP32 算 attention），挂在 transformers 的 cache 和 sdpa 上
accuracy/ruler_lite.py   RULER 子集（multi-key needle、variable tracking、QA）：gen 生成样本，eval 跑 dense 精度
analysis/kmeans_coverage.py  dump KV 和 decode query，离线 k-means，看 top cluster 覆盖多少 attention mass（对比 oracle）
tests/test_baselines.py  小随机 Qwen3.5 上检查 B2/B3 的 decode 输出和 B1 一致（CPU 就能跑）
scripts/round1.sh    服务器第一轮：环境、GDN、PCIe、CPU attention、B1/B2/B3，一条命令跑完
scripts/round2.sh    服务器第二轮：9B NF4、RULER（1.7B 和 2B，8K–32K）、k-means 覆盖率
scripts/round3.sh    服务器第三轮：9B 用 --offload-prefill（prefill 时 KV 就在 CPU 上）跑 B2/B3；重跑 variable tracking
scripts/summarize.py 把 results.jsonl 打印成 markdown 表
data/get_text.sh     下载 War and Peace
```

## 环境

transformers 正式版（5.19.0）已经支持 Qwen3.5，不用源码装。`scripts/round1.sh` 会在 `~/ece750-venv` 建 venv（torch cu126 wheel，支持 2080 Ti），已有能跑 2B 128K 的环境就设 `ECE750_ENV=那个路径`。

## 统一测量口径

eceubuntu2（2080 Ti）为准，War and Peace，batch 1，FP16，2048 chunked prefill，seed 0，decode 32 步，去掉前 2 步取平均。
服务器是共享的：脚本开头会打印 `nvidia-smi`，有人在用就先别跑；每一步都有 timeout。

```bash
bash scripts/round1.sh                      # 全部
STEPS="pcie cpu" bash scripts/round1.sh     # 只跑其中几步
python accuracy/ruler_lite.py   RULER 子集（multi-key needle、variable tracking、QA）：gen 生成样本，eval 跑 dense 精度
analysis/kmeans_coverage.py  dump KV 和 decode query，离线 k-means，看 top cluster 覆盖多少 attention mass（对比 oracle）
tests/test_baselines.py              # 改了 kvoffload/ 之后先跑这个
```

`results/results.jsonl` 不进 git，跑完把 `python scripts/summarize.py` 的输出贴出来。

## B2 / B3 怎么挂进模型

prefill 和 B1 完全一样（GPU 上），之后 `offload_full_attention(model, cache, mode)` 把 6 个 full-attention 层（2B 是 3, 7, 11, 15, 19, 23）的 KV 挪到 CPU，GDN 层不动：
- cache 里这些层的 `DynamicLayer` 换成 `OffloadLayer`：B2 存 pinned FP16，每步整份拷回 GPU（计入 `transfer_ms`）；B3 存 FP32。
- 全局 `sdpa` 换成一个包装：只有带 `_cpu_attn` 标记的层（B3）走 CPU attention（计入 `cpu_attn_ms`，含 q 和输出的来回），其他层照常。
- 新 token 的 K/V 追加到 CPU 计入 `kv_append_ms`。B2 的显存数字不代表真实卸载后的显存（每步还要把整份拷回来）。
