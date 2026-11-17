# 128K 截断题的 512-token 复查（2026-11-03）

两种后端均答对并正常结束：reference 367 token，Flash 245 token，EOS 都是 163586，答案都是 7909985。状态 COMPLETE。

固定原题 `131072-two_hop-13005`，实际输入129857 token，SHA256 `60f44037eb34d84d26d2db3debc5569595826abf2dda5326cd09cfb6b4249084`；固定原checkpoint、prefill分块、完整历史absorbed decode，唯一行为参数修改是生成上限256→512。两种后端各独立完整prefill一次，顺序与原题一致（Flash先）。

reference的前256个生成token与原截断运行逐个一致，完整采样logits哈希也相同；它随后继续解释，并在第367个输出token后自然EOS。Flash完整245-token回答及采样logits哈希与原运行完全一致。由此确认本题原失败源于256-token输出上限，reference可以在更高上限内答完，不是找不到访问码。

这不覆盖原32K/128K矩阵在256-token协议下的STOPPED_GATE，也不代表把全套128K矩阵按512上限重新跑过。原矩阵双方答案评分均12/12；本次单题复查补充确认此前唯一截断样本可以正常结束。未重启1M，默认reference保持不变。

任务 `92b27141-bcd4-4be9-9309-1be8b80946c4`。证据位于 `results/kimi-prefill-stop512-20261103/`，保存两份完整回答、输入/协议/源码哈希、环境和摘要。冻结源码校验、与上轮环境比较、答案重评分、生成前缀及logits哈希比较均通过。

复算：

```bash
python3 analysis/summarize_kimi_prefill_stop512.py --run results/kimi-prefill-stop512-20261103 --prior results/kimi-prefill-quality-20261103 --output /tmp/stop512-summary.json
```
