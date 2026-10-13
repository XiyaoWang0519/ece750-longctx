# ECE 750 Group 1：Qwen3.5 full-attention KV 卸载

课程要求代码不要放公开仓库，这个仓库请建成 **private**（GitHub 私有或 git.uwaterloo.ca）。

## 目录

```
bench/
  common.py          统一结果格式：每次运行往 results/results.jsonl 追加一行 JSON（机器、版本、git commit 自动带上）
  check_pcie.py      核实 PCIe 带宽（同时给 GB/s 和 GiB/s）和负载下协商的链路宽度
  cpu_attn_micro.py  CPU decode attention 微基准（FP32 vs FP16 存储，1%/5% 预算或整段 context）
  run_decode.py      端到端：chunked prefill + N 步 decode，B1 已写，B2/B3 待实现
kvoffload/
  cpu_attention.py   CPU 上的单 query GQA attention，返回 LSE，带 merge_partial（Stage 3 合并用）
scripts/summarize.py 把 results.jsonl 打印成 markdown 表，周五贴数字用
data/get_text.sh     下载 War and Peace
```

后面 Stage 2 的聚类取回、Stage 3 的分工都放进 `kvoffload/`，每条线开自己的 branch，合 main 前让另一个人看一眼。

## 环境（所有人用同一个）

```bash
conda create -n ece750 python=3.11 -y && conda activate ece750
pip install torch==2.7.* --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

装好后把 `pip freeze | grep -i -E "torch|transformers|fla|conv1d|bitsandbytes"` 的结果贴到这里，锁住 transformers 的 commit。

## 统一测量口径

eceubuntu2（2080 Ti）为准，War and Peace，batch 1，FP16，2048 chunked prefill，seed 0，decode 32 步，去掉前 2 步取平均。
服务器是共享的：跑之前 `nvidia-smi` 看一眼有没有人在用，命令前加 `timeout 30m`。

```bash
bash data/get_text.sh
python bench/check_pcie.py
python bench/cpu_attn_micro.py --threads 10
python bench/run_decode.py --model Qwen/Qwen3.5-2B --context 32768 65536 131072 --method b1
python scripts/summarize.py
```

`results/results.jsonl` 不进 git（各人机器上各一份），周五把 `summarize.py` 的输出贴到群里/进度表。

## B2 / B3 实现思路（线 B）

- 用 `full_attention_layers(model)` 拿到 full-attention 层号（2B 是 3, 7, 11, 15, 19, 23），只动这些层，GDN 层不动。
- **B2**：prefill 后把这些层的 K/V 挪到 pinned CPU 内存；每步 decode 前把整份拷回 GPU（单独计时为 `transfer`），算完把新 token 的 K/V 追加到 CPU 那份。注意只算时间，不能用这个方案报显存。
- **B3**：给这些层的 attention 模块换 forward：q/k/v 投影和 RoPE 照常在 GPU 上算，新 k/v 追加到 CPU 的 FP32 cache，attention 调 `kvoffload/cpu_attention.py`，输出送回 GPU 再过 o_proj。分项计时 `cpu_attn` / `sync`。
- Qwen3.5 的 cache 类在 transformers 源码里（hybrid cache），先读一遍它怎么存 full-attention 层的 K/V，再决定是 patch cache 还是 patch attention forward。
