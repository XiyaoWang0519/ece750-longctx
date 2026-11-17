# Two-hop 输入重建与短文本实卡诊断

2026-11-03 完成。接续 [1M 离线复盘](kimi-1m-two-hop-audit-20261102.md)。本轮完成原输入审计和短文本对照，没有重跑 1M 推理，也没有更改原质量门槛。

## 新结论

原始输入可精确重建；原失败题在短文本中能答对。当前证据将问题缩小到长上下文条件下的事实提取、两跳组合/指令执行或共同推理路径，尚不能在这些原因之间唯一归因。

1. 使用原服务器语料、固定 revision tokenizer 与冻结生成器，重建共同 prefix 及四个完整 prompt。所有 token 哈希与原始事件完全一致；重解码输出 token 也与原 prediction 一致。
2. 在完整 passage 中，失败题 KEY 出现一次，PERSON 出现两次，访问码出现一次；原背景语料均无这些字符串。两条目标事实与 span 解码一致。问题 suffix 完整，chat 控制符正确；停止 ID `163586` 对应 `<|im_end|>`。
3. 真实 BF16 checkpoint、同一 96 GB GPU、同一软件依赖清单，原生 MLA 和 absorbed 各完成四条短 prompt。均 4/4 正确且正常停止。

## 冻结的短文本矩阵与结果

仅保留目标两条事实和原问法，使用两道原 two-hop 题及两种事实顺序；每个后端都从全新 cache 独立 prefill。prompt 为 71 或 73 token。最大输出 256，greedy，seed 17，原停止和宽松七位数字评分不变。

| 原题 | 事实顺序 | native | absorbed | 生成 token 数（native/absorbed） | 输出 token 是否一致 |
|---|---|---|---|---|---|
| sample 0，1M 曾答对 | code → link | 正确 | 正确 | 157 / 157 | 是 |
| sample 0，1M 曾答对 | link → code | 正确 | 正确 | 3 / 3 | 是 |
| sample 1，1M 曾失败 | code → link | 正确 | 正确 | 123 / 113 | 否，访问码均为 9203083 |
| sample 1，1M 曾失败 | link → code | 正确 | 正确 | 68 / 68 | 是 |

`native` 表示原生 MLA attention；两种后端均使用与原实验相同的 FLA KDA kernel 安装路径。它不是完全独立于原实现的软件栈。短 prompt 的 prefill 都在一个 chunk 内，不能覆盖 1M 的分块、长距离及状态恢复行为。

仅 2/8 输出严格只有七位数字，其余有解释；按预先冻结、允许解释的评分均正确。说明格式遵循确实不稳定，但不能把原失败改判正确：原失败输出根本没有访问码。

sample 1 / code → link 的首个输出差异在零基 step 47：native 的 top-2 logits 为 23.25/23.0，absorbed 为 23.0/22.875，两个候选的顺序互换。说明两后端输出并非逐 token 普遍等价；本例答案没有改变。各步 top-2 和 EOS logits 已保存，但不是完整 logits，也没有重新计算原 1M EOS 的 margin。

## 现在可以排除和仍不能排除的解释

- 可排除原输入/标签重建不一致、目标事实缺失或目标实体在背景中冲突；原评分和输出长度截断也已排除。
- 短文本结果反驳“模型对这两个实体关系完全不会做 two-hop”，也表明反向事实顺序本身并不必然导致失败。
- 本轮没有观察到 absorbed 在这四个短 prompt 上造成答案错误，但不能外推为 1M 后端正确性证明。
- 长文本干扰、事实距离/位置、两跳组合与回答终止、分块 prefill/KDA 状态及 BF16 数值路径仍未分离。两种原策略共同失败，不构成 fine10 独有错误证据。
- 仍只有原来的一个共享 1M passage、四道问题；原 full/fine10 均 3/4，原质量门槛仍未通过。本轮的 8 条是四个短 prompt 的后端配对，不能混入 1M 准确率分母。

## 下一步最小 1M 对照

保留原 passage 和原 two-hop 失败题作为复现锚点，增加“KEY 对应哪个 PERSON”及“PERSON 对应哪个 code”两个单跳问题。独立恢复干净 prefix，记录完整输入哈希、生成 token、EOS logits，先观察完整基线，再比较 fine10。

- code 单跳也失败：优先调查前部访问码的长距离提取或共同推理路径。
- 两个单跳都成功，原组合题失败：更支持长上下文下的组合/指令执行问题。
- 原题不能稳定复现：优先查数值与状态恢复，避免把一次结果当作模型能力结论。

这些是诊断方向，不是已观测结果。尚未启动这轮 1M；需保留约 110 分钟共同 prefill 的时间预算。

## 复现与证据

结果目录：`results/kimi-twohop-diagnostic-20261103/`。

- `input-audit.json`：原 prefix/prompt 哈希、suffix 文本、实体计数、语料哈希。
- `short-protocol.json`：运行前固定的四条完整 prompt 与 token IDs、顺序、答案、评分预算。
- `events.jsonl`：8 条真实质量记录和逐步 top-2/EOS logits，含开始和完成事件。
- `summary.json`：经过完整性及评分复核的配对汇总。
- `source.sha256`、`snapshot/`：本轮冻结的三份脚本与协议；模型实现依赖原 1M 冻结 snapshot，详见 `state.json` 的路径。
- `environment.txt`：与原 1M 的 pip freeze 完全相同；`nvidia-smi.txt` 保存设备信息。
- `state.json`：任务 ID、运行状态、环境问题与处理记录。

执行入口：`analysis/reconstruct_kimi_1m_input.py`、`bench/kimi_twohop_short_diagnostic.py`、`scripts/kimi_twohop_short_job.sh`。实卡诊断经课程 `gpu-submit` 队列执行，20 分钟进程超时，实际从 started 到 complete 约 106 秒。

离线重算（输出路径须不存在）：

```bash
python3 analysis/summarize_kimi_twohop_short.py \
  --events results/kimi-twohop-diagnostic-20261103/events.jsonl \
  --protocol results/kimi-twohop-diagnostic-20261103/short-protocol.json \
  --output /tmp/kimi-twohop-summary.json
python3 -m unittest discover -s tests -p 'test_kimi_twohop_summary.py'
```

汇总测试覆盖正常配对，以及未完成、重复/缺失后端、错误评分、错误 token 轨迹、prompt hash 和停止 ID 的拒绝。Python 编译、shell 语法及 diff 空白检查通过。

服务器 group1 的磁盘软配额宽限期已到期。本轮用独立 RAM 临时目录保存小型诊断和编译缓存，结果已复制回本地；未删除或改写历史模型及实验资产。临时重建的完整 token 数组未入库，可通过原资产及哈希重建。队列工具不支持 `--help`，误提交的帮助请求已撤销；输入脚本适配 tokenizer 返回格式的一次失败由状态记录注明，成功重建及 GPU 运行日志另存本地。
