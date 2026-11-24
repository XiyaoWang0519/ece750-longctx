# Recalibrating the repaired Kimi CPU/GPU decode simulator

The simulator compares decode time with identical retrieval budgets on Kimi Linear 48B and the course RTX PRO 6000. Workload boundaries, calibration inputs and acceptance criteria are in the [protocol](PROTOCOL.md). The previously released workload simulator remains available for its archived runtime.

The measured matrix uses 34 configurations at both 32K and 128K, with full and 10% retrieval, varied CPU shares and two movement block sizes. The 512K results come from the prior [same-prefix repair benchmark](../kimi-full-history-range-20261118/README.md). The benchmark records logical KV payload rather than measured PCIe counters.

## Reproduction

From the repository root, after recovering the two evidence archives:

```sh
python3 -m analysis.kimi_repaired_decode_simulator fit \
  --calibration results/kimi-repaired-simulator-20261119/calibration-evidence/measure.jsonl \
  --configs results/kimi-repaired-simulator-20261119/calibration-configs.json \
  --archive512 results/kimi-full-history-range-20261118/evidence/measure.jsonl \
  --output /tmp/kimi-repaired-fit
python3 -m analysis.kimi_repaired_decode_simulator predict \
  --model /tmp/kimi-repaired-fit/model.json --context 65536 --fraction 0.1
```

The evaluation checks the SHA-256 seal from the validation runs and verifies that the runtime, checkpoint and measured configurations match. The raw token IDs and tensor hashes identify the inputs, and the archived logits can be checked against the per-case hashes in the timing logs.
