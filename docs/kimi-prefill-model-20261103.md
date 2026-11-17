# Flash prefill 真实整模型验证：首轮触发数值门槛

2026-11-03。任务 `20e66cdc-fffa-4225-acc9-cd8e29001b79` 已结束，状态 **STOPPED_GATE**。完整真实 checkpoint 能在原单卡上运行，首题答案相同且正常停止；数值一致性未达到运行前门槛，因此没有继续 32K/128K，也没有重投已取消的 1M。

## 冻结的验证设计

模型固定为 Kimi Linear 48B-A3B，revision `e1df551a447157d4658b573f9a695d57658590e9`，BF16，FP32 decay/KDA 状态不变。服务器软件依赖清单与原 1M 实验完全相同，GPU 为 RTX PRO 6000 Blackwell。

计划分 16K、32K、128K 三阶段。16K 使用 needle/9101 与 two_hop/9001；32K/128K 各增加 two_hop/9002，并将 needle 重复三次用于交替顺序的配对计时。最多 24 条运行记录、12 对，8 个 context-cases，只有三组复用的种子，不是 24 道独立题，也不是新的盲测集。

两后端每次均从空 cache 独立 prefill，同一 token 输入、512-token chunk、4096-token KV tile。prefill 含所有层和 CPU 取回索引构建，完成后上传索引并保留它，以检查实际驻留压力；后续均使用完整 absorbed decode，不混入 fine10 的影响。

数值对照包括问题 prefill 最后位置，以及相同的 8 个 teacher-forced token 输入后的位置，共 9 个完整词表 logits 向量。之后恢复各自问题后的缓存，再独立 greedy 生成，最多 256 token，沿用原 EOS 和七位数字评分。

运行前门槛：基线与候选均答对、无输出截断，每个被测位置的 logits 相对 L2 差异不超过 **5%**。这里 5% 是保守的数值验收阈值，不是准确率损失或错误概率。

## 已取得的整模型结果

仅执行第一对：16K 预算的 needle/9101，实际 prompt **15011 token**。输入哈希为 `b6a2c2505faa1842c545c6a93453e63b55ef79a08e89ebd9abc432745cfb30b3`。

| 项目 | reference | flash_tiled |
|---|---:|---:|
| 同步整模型 prefill 时间 | 5.212 s | 3.877 s |
| prefill 峰值 allocated | 92.502 GiB | 92.490 GiB |
| prefill 峰值 reserved | 94.006 GiB | 94.111 GiB |
| 正确答案/实际输出 | 3526062 | 3526062 |
| 输出 token 数 | 3 | 3 |
| 停止 token | 163586 | 163586 |
| 输出截断 | 否 | 否 |

候选确实调用了 Flash：累计 294 个 Flash tile、210 个显式 masked tile，跨 7 个 MLA 层及所有 prefill chunks。上传后 GPU 索引约 0.0308 GiB。

这一次 prefill 比值为 **1.344×**。它是首轮门槛样本的一次测量，不是三次重复的稳定速度结论；不能当作 32K/128K 或 1M 加速比。timing 包含 CPU 索引构建，排除模型加载、索引上传、teacher forcing 和生成。`allocated` 微小下降而 `reserved` 上升，不据此宣称显存优化已成立。

## 触发停止的具体原因

- prompt 最后位置的 logits 相对 L2：**2.008%**。
- 9 个位置合在一起的相对 L2：**3.386%**。
- 最大逐位置相对 L2：**5.612%**，出现在零基位置 3（共同 teacher-forced 输入之后），超过预设 5%。
- 最大绝对 logit 差：0.90625。
- 9 个位置的 top-1 token 全部一致；最大 `KL(reference || candidate)` 约 0.00619 nats。
- 实际 greedy 输出 token 完全相同：`[33867, 37771, 17]`，均正确回答并正常停止。

**本次没有观察到答案退步，但触发了数值一致性门槛。** 不能把 5.612% 解读为准确率下降 5.612%；也不能因为这个样本答对就事后放宽门槛继续扩大实验。

第一对结束后 runner 写入 `validation_stopped`，wrapper 正常退出并标记 `STOPPED_GATE`。这是预设控制流程，不是 CUDA 崩溃或 OOM。16K 的 two-hop、后续 32K/128K 以及原 1M 单跳归因均未因此取得新结果。

## 结论和下一项定位工作

候选通过了真实模型装载、这一个输入的显存与任务答案检查，但尚未通过完整阶段的数值/质量验收，**暂不替换默认 reference prefill**。

下一步应固定同一 16K 输入定位差异：参考路径的重复波动、边界块实现、Flash 块输出舍入及跨块合并的贡献。应同时观察中心化 logits、概率分布和任务输出，避免只用一个相对 L2 数值解释模型行为；新的诊断要另立协议，保留本次失败门槛，不覆盖结果。没有执行这些新定位实验。

prefill 算术改变后，即使日后 1M 答案改善，也不能直接当作原失败题根因已定位；原单跳诊断仍需保留输入与前处理条件的可比性。

## 可审计证据与检查

目录：`results/kimi-prefill-model-20261103/`。

- `protocol.json`、`snapshot/`、`source.sha256`：运行前冻结输入生成、门槛、顺序和代码；36 个清单条目哈希已本地核对。
- `events.jsonl`：2 条质量记录、1 条完整配对数值记录、prefill/显存分项和门槛停止事件。
- `summary.json`：重新评分、输入哈希、配对完整性、停止 token、速度比和停止原因均离线复核。
- `environment.txt`、`nvidia-smi.txt`、`state.json`：环境、设备及终态。
- 原始预测、生成 token、teacher-forced top-1 IDs 和数值指标均保留；完整 logits 张量未归档，只保存其 SHA256，不能从哈希重算误差。

12 项 CPU 测试通过（原容量/新 prefill 加门槛测试），另有本地汇总测试覆盖成功、门槛停止和损坏证据拒绝。Python/shell 语法及 diff 检查通过。真实 GPU 运行从 started 到门槛停止约两分钟内完成；没有新增模型下载、量化或其他环境升级。

```bash
python3 analysis/summarize_kimi_prefill_model.py \
  --events results/kimi-prefill-model-20261103/events.jsonl \
  --protocol results/kimi-prefill-model-20261103/protocol.json \
  --output /tmp/kimi-prefill-model-summary.json
```
