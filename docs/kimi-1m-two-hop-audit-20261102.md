# 1M two-hop 失败题离线复盘

复盘日期：2026-11-02。对象为 2026-10-23 冻结实验的 `two_hop/sample=1`。

后续更新：2026-11-03 已完成原始输入精确重建与短文本实卡对照，见[诊断结果](kimi-twohop-diagnostic-20261103.md)。下文保留 11 月 2 日离线复盘当时的证据边界；“尚未重建输入/运行短文本”的状态已由新报告更新，原 1M 失败判定不变。

## 结论

直接失败机制是：full 和 fine10 都正确输出第一跳的人名，随后选择 EOS，未完成访问码这一第二跳。不是七位数字格式评分造成的误判，也不是达到输出长度上限后被截断。生成器与事件记录中的题目、事实和答案一致，未发现合成事实冲突。

这支持“当前模型加推理路径在该样本上未完成任务”，不能据此认定模型本身普遍不具备 two-hop 能力。长上下文检索、指令遵循、BF16 absorbed 运算及共同 prefill/KDA 状态路径尚未通过干预实验分离。原有 1M 质量门槛仍未通过。

## 原题与输出

冻结生成器要求：

> Find the person assigned to KEY_FDLAURA, then their access code. Output only its seven digits.

答案链：

| 事实 | token 范围（左闭右开） | 占共同 passage 的位置 |
|---|---|---|
| The person assigned to KEY_FDLAURA is PERSON_SBASFXY. | 830711–830728 | 约 79.3% |
| The access code assigned to PERSON_SBASFXY is 9203083. | 109305–109322 | 约 10.4% |

标准答案为 `9203083`。full 和 fine10 的实际输出均为：

> The person assigned to KEY_FDLAURA is PERSON_SBASFXY.

两者 16 个生成 token 完全相同，然后生成停止 ID `163586`。该 ID 同时属于运行时记录的停止集合 `[163585, 163586]`，并等于归档模型配置的 `eos_token_id`。runner 在 token 属于停止集合时退出，没有按句号、人名或换行截断的逻辑。

## 四项归因核查

| 候选原因 | 核查结果 | 证据边界 |
|---|---|---|
| 题目或标签错误 | 冻结生成器重建 24 条合成事实；16 个 KEY、8 个人名、16 个 code 各自唯一。两跳关系与记录一致，答案正确，两条 span 均位于共同 prefix 内 | 本机没有原 tokenizer 与完整语料；未重建实际百万 token 输入、重新计算 prompt hash 或扫描整个背景语料。不能把生成器核对称为完整输入重建 |
| 评分错误 | 调用冻结 `score_code` 重算全部 8 条记录，全部一致。评分允许解释，只要求唯一七位数字候选等于答案；失败输出根本不含七位数字 | `strict_answer_only` 是额外字段，不决定 `correct`；答对的 two-hop/sample=0 也有解释且正常计分 |
| 停止配置或长度截断 | 16/256 token；`hit_output_limit=false`；prompt 1048091 加 256 仍小于 1048576。模型实际选择配置 EOS | “模型过早选择 EOS”是观察到的现象；不等于停止规则错误。延长 max tokens 不会跨过 EOS；忽略 EOS 属于新诊断协议，不能替换原分数 |
| 模型/推理路径失败 | 正确完成第一跳，未交付第二跳，full 与 fine10 一致 | 无逐步 logits、EOS margin、独立新 prefill 或其他后端配对数据，不能唯一归因于模型能力或排除共同实现问题 |

失败题需要先定位后部人名映射，再回查前部访问码，两条事实起点相距 721406 token。成功的 two-hop/sample=0 则是先出现人名映射、后出现访问码，起点为 180959 与 447400。方向、位置、间距、实体及答案都同时变化，只有各一个样本，不能推断反向顺序是原因。

## 检索与状态恢复复核

失败题 fine10 对第一跳目标块的完整覆盖是 112/112 层调用，第二跳是 77/112（68.75%）。这是 16 次 forward × 7 层的聚合块覆盖，不是 attention mass 或模型实际利用事实的证明。缺少逐步逐层轨迹，不能定位哪次遗漏影响了答案；full 已失败，因此也不能把这次共同失败单独归因于 fine10。反过来，两者输出相同不能证明 fine10 无损。

冻结 runner 的 `branch` 会重置共同 prefix 长度、恢复共同 KDA cache、重新处理问题 suffix；`restore` 会恢复问题后的 cache、KV 有效长度与索引。CPU KV 按有效长度读取，后续分支追加会覆盖旧 suffix。源码审阅没有发现明显的前一分支尾部泄漏；归档 CPU preflight 也报告 cache branch integration 通过。这不等同于本次重新运行真实 1M 状态隔离验证。

两策略共用完整问题 prefill 后的首 token logits，因此首 token 一致是实验设计的一部分；后续输出及 EOS 一致才是额外观察。full 的 coverage 0/0 表示未挂检索覆盖回调，不表示 full 没有看到目标块。

## 已执行的验证

从仓库运行 `python3 analysis/audit_kimi_1m_two_hop.py`，仅依赖 Python 标准库：

- 校验运行时 `source.sha256` 的 20 个冻结源码文件。
- 用冻结评分函数重算全部 8 条质量记录，full/fine10 均保持 3/4。
- 在冻结生成器第一次调用 tokenizer 前截获已生成的合成事实，核对唯一性、目标链及答案；没有模拟 tokenizer。
- 核对两策略输出 token、prompt hash 字段、目标 span 与停止 ID 相同，验证上下文预算与输出预算。

原始事件、快照、评分及汇总均未修改。本次没有启动 GPU 实验。

## 下一轮最小诊断矩阵（尚未运行）

1. **先重建输入。** 使用固定 revision tokenizer 和原服务器语料核对 common/prompt hashes、实际 suffix、special tokens 及目标实体全局出现次数，补齐完整输入审计。
2. **短上下文事实对照。** 原实体、原问法、原停止规则不变，只给两条事实；分别测试原先的“code 在前/link 在后”及交换顺序。用原生与 absorbed 路径配对。若仅 absorbed 失败，优先查实现；若都通过，说明至少短上下文可以完成该题。
3. **原 1M 三问对照。** 保留原 two-hop 题作锚点，另问 `PERSON_SBASFXY` 的 code（绕过第一跳），以及仅问 KEY 的 person。每问从同一干净共同 prefix 恢复，保存实际完整 prompt 和 hash。若直接 code 问题也失败，应优先调查远距事实提取；若两个单跳都成功而组合失败，更支持组合/指令执行困难，但仍不是独立因果证明。
4. **只在必要时追加定位。** 原题用独立 prefill 重跑以排查分支状态；记录首个 EOS 的 logit/排名以及继续生成的诊断分支。强制续写、改问法、交换事实位置均另记协议和结果，不修改原题的失败判定。位置实验应有多个配对样本，避免把实体差异误当顺序效应。

先完成输入重建与低成本短上下文对照，再安排 1M；后者的原共同 prefill 约需 110 分钟。上述矩阵是诊断建议，不是已经取得的新质量证据。

## 证据索引

- 原始质量记录：`results/kimi-microbound-1m-20261023/evidence/20261023T075803Z-108173/events.jsonl` 第 235–238 行（两道 two-hop 的 full/fine10）。
- 运行时模型与停止集合：同文件第 1、3 行。
- 冻结题目：`results/kimi-microbound-1m-20261023/snapshot/bench/kimi_1m_suite.py`。
- 冻结分支、生成与退出逻辑：同快照 `bench/kimi_microbound_1m.py`。
- 冻结评分与停止集合：同快照 `accuracy/kimi_protocol.py`。
- 原 preflight：`results/kimi-microbound-1m-20261023/evidence/cpu-preflight.json`。
- 归档模型 EOS 配置：`results/deltanet-model-screen-20261019/kimi-config.json`。
