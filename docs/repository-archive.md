# 仓库归档与复现

## 2026-11-17 归档补记

11 月 3–17 日的实验入口、训练候选、冻结预测器、示例轨迹及审计后的汇总已纳入私有仓库。各次 allocation 的重复源码树、原始大归档、模型与前缀张量保存在本地。恢复完整验收需要核对原归档 SHA。最新定位、已提交的诊断及实测覆盖见[实验报告](kimi-simulator-experiment-20261117.md)。

## 2026-11-01 归档记录

更新日期：2026-11-01。只整理已有本地工作，未启动新的 GPU 任务。课程代码按 README 要求保存在私有仓库。

## 提交范围

| 内容 | 处理与原因 |
|---|---|
| Qwen 聚类检索、centroid 补偿、packed CPU 布局和 GPU LRU cache | 提交实现、runner、测试与历史验收记录；不将历史 Qwen 性能当作 Kimi 对照 |
| Kimi 容量、profiling、absorbed MLA、selective 和 microbound | 按依赖顺序分批提交实现、实验入口、汇总器和测试 |
| 模型选型元数据 | 保留配置、模型 tensor 索引、来源及计算结果，便于离线复算；不含权重 |
| 原始实验事件与汇总 | 显式跟踪冻结的 events.jsonl、Qwen Stage 2 结果与预测、环境、状态、源码哈希；保留失败与中间诊断 |
| 冻结源码 | 保留已有 snapshot/；仅存于旧压缩包的不同源码版本展开至 frozen-sources/。映射及原压缩包哈希见 results/FROZEN_SOURCES.json |
| 历史 round*.out | 保留已有早期运行记录；这些不是与最新 Kimi 同轮的性能对照 |
| 下载语料、tokenizer、tensor dump、模型权重 | 留在本地并忽略。语料使用 data/get_text.sh 获取；固定模型 revision 见 PLAN.md，模型准备入口为 scripts/prepare_kimi_checkpoint.py |
| 重复 console/GPU job 日志、压缩包、大型 profiler trace | 留在本地并忽略。结构化事件保留；缺少原 trace 时不能重新运行依赖 trace 的完整 profiler 汇总 |
| monitor-state、live/、PID、锁、工作站 SSH 配置脚本 | 留在本地并忽略。scripts/setup_course_group_key.py 是个人账号配置辅助，不是实验依赖 |

results/**/state.json 中部分文件是实验结论与证据索引，仍予保留；其中路径和队列状态只描述历史时刻。不要把它们理解成当前运行状态。

新实验的 JSONL 默认仍被忽略；审阅完成后按具体路径使用 git add -f，避免误收新运行。不要对整个 results/ 执行强制添加。所有未提交资产仍保留在磁盘，没有删除。

## 本地验证

本次在 macOS CPU、Python 3.11、torch 2.15.0、transformers 5.19.0 下，使用仓库外的临时环境完成：

```bash
python -m venv /tmp/ece750-check
/tmp/ece750-check/bin/python -m pip install -r requirements.txt torch
PYTHONPATH=.:tests OMP_NUM_THREADS=2 /tmp/ece750-check/bin/python -m unittest discover -s tests -p 'test_*.py'
```

54 项 unittest 通过；导入时执行的原有 B2/B3 和 blockwise prefill 断言也通过。GPU 测试模块在 discovery 时只被导入，其 main() 未运行。真实 pinned-memory H2D/cache 测试需在空闲 CUDA GPU 上单独执行 `python tests/test_retrieval_cuda.py`。本次没有重新加载真实 48B 权重或运行 CUDA；历史 GPU 结果以归档证据为准。

归档检查解析了 82 份 JSON 和 25,574 条 JSONL 记录，核对了完整展开快照中的 137 项源码哈希，并检查 Python 语法及常见凭证格式。原始证据中的尾随空白保持不变，以保留原始哈希。校验清单覆盖归档时的 361 个证据文件，不包括清单自身与本文：

```bash
# 从仓库根目录执行；Linux 也可用 sha256sum -c
shasum -a 256 -c results/ARCHIVE_SHA256SUMS
```

最新 1M 的计算汇总可由原始事件离线重建，不需要 GPU：

```bash
python analysis/summarize_kimi_microbound_1m.py \
  --run results/kimi-microbound-1m-20261023/evidence/20261023T075803Z-108173 \
  --output /tmp/kimi-1m-summary.json
```

本次重算的所有字段与已归档 summary.json 一致。summary.json 还含原有补充审计字段（如 source_hash_verified、derived、conclusion），汇总器不会自动生成这些字段。

## 重跑实验的边界

以 PLAN.md 和各 runner 的 --help 为入口。Kimi job 脚本用于课程 Linux CUDA 环境，依赖 gpu-submit、已准备的固定 checkpoint、KIMI_PYTHON、KIMI_MODEL_DIR、KIMI_TEXT，以及从冻结源码生成或携带的 snapshot.sha256。在所选 snapshot 目录运行 `sha256sum -c snapshot.sha256`；根目录历史清单对应的旧版本通过 FROZEN_SOURCES.json 查找，不能拿当前开发源码冒充原实验源码。

部分失败诊断入口只存在冻结快照中。当前开发代码和历史快照版本可能不同；复现历史结果应使用匹配的冻结版本、环境与数据生成配置。归档不是全部历史任务已重新跑通的证明，也未包含供离线加载的模型与 tokenizer。

当前可支持的结论仍为：真实 1M 同轮 greedy decode 从约 4.32 提高到 7.89 token/s，约 1.83 倍；应用层 KV payload 减少约 90%。四道共享 passage 合成题，两种方法均 3/4，预设质量门槛失败。decode 数据不包含约 110 分钟共同 prefill、重置和索引上传；不能据此声称端到端加速或普遍无损。
