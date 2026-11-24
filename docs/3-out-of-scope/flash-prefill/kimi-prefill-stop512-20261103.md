# Revisiting the truncated 128K answer with a 512-token limit (2026-11-03)

> **Label: OUT OF SCOPE, do not put in the report.** Flash prefill side track (phase 7). The report covers decode only, so prefill is excluded. Kept for history. See the [documentation map](../../README.md) for labels.

Both backends returned the correct answer, 7909985, and stopped at EOS 163586. The reference generated 367 tokens and Flash generated 245. The run finished with status COMPLETE.

The replay used the original `131072-two_hop-13005` question, its 129857-token input (SHA-256 `60f44037eb34d84d26d2db3debc5569595826abf2dda5326cd09cfb6b4249084`), the same checkpoint and prefill tiles, and full-history absorbed decode. Only the generation limit changed, from 256 to 512. Each backend ran a separate full prefill in the original order, Flash first.

The reference reproduced the first 256 generated tokens and the complete sampled-logits hash of its truncated run. It continued the explanation and emitted EOS after output token 367. Flash reproduced its full 245-token answer and sampled-logits hash. The original reference answer hit the 256-token output cap; the model could retrieve the code and finish with the larger allowance.

The original 32K/128K matrix retains its STOPPED_GATE result under the 256-token protocol. Both backends scored 12/12 on answers. Only the one truncated question was revisited under the 512-token limit. The 1M job remained stopped and the reference remained the default.

Task `92b27141-bcd4-4be9-9309-1be8b80946c4`. Evidence is located at `results/kimi-prefill-stop512-20261103/`, containing two complete answers, input/protocol/source code hashes, environment, and summary. Frozen source code checksum verification, comparison with the previous round's environment, re-ranking of answers, and comparison of prefix and logits hashes all passed.

Recalculation:

```bash
python3 analysis/summarize_kimi_prefill_stop512.py --run results/kimi-prefill-stop512-20261103 --prior results/kimi-prefill-quality-20261103 --output /tmp/stop512-summary.json
```
