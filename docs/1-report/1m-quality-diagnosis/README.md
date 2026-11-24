# 1M two-hop diagnosis (phase 6): IN REPORT, limitations

**Use this in the answer-quality limits, as a short paragraph.** Our final quality run found GPU-only decode answering only 3 of 12 two-hop questions at 1M. This earlier diagnosis is the evidence that such misses are not caused by our faster paths:

1. **Not a scoring error.** On October 23, exact full-history decode and fine10 both scored 3/4 at 1M and missed the same two-hop question. The audit confirmed the scorer, the length limit and the facts. Both gave the right person, then stopped before the access code.
2. **Not the question.** Rebuilt token for token and asked with a short context, it was answered correctly 4 of 4 times.
3. **Cause not identified.** The single-hop control that would separate retrieval from composition was cancelled at 307,200 prefill tokens. The misses could come from the model's long-context ability or from the inference path every decode path shares (BF16 absorbed attention, prefill state). **Write "the model or the shared inference path", not "the model".**

Quote only the numbers in the [evidence map](../evidence-map.md#1m-two-hop-diagnosis).

| Read in this order | What it shows |
|---|---|
| [kimi-1m-two-hop-audit-20261102.md](kimi-1m-two-hop-audit-20261102.md) | Offline audit of scoring, length limit and facts |
| [kimi-twohop-diagnostic-20261103.md](kimi-twohop-diagnostic-20261103.md) | Exact input rebuild and the 4/4 short-context control |
| [kimi-singlehop-1m-20261103.md](kimi-singlehop-1m-20261103.md) | The cancelled single-hop control |
