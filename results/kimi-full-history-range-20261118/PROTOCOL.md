# Paired Kimi full-history decode validation

Use the original 524,288-token training prefix from the November 4 capture, with the exact saved model state and the next 16 teacher-forced tokens. The prefix file is `train-524288.pt` with SHA-256 `295c6e396c7faccc833b74f439f304aa1e4ceb3665bf3bd16b58631e80cf21bd`. Historical timing is in the November 5 six-thread calibration. Restore the same prefix before every trajectory. Reproduce the BF16 index format and cap the reserved index to the prefix plus the timed suffix. Use six threads per team with the original CPU affinities. Run one warm-up and six measured rounds with randomized path order. The whole-model timer includes transfer and calculation and starts after prefix restoration. Prefetch is off in the timing comparison and has separate CUDA correctness tests.

| Question | Paired configurations |
|---|---|
| How much time did position preparation cost? | Old 0% CPU versus range-only 0% CPU. Both use the original partial-attention arithmetic and 4,096-token blocks. |
| What does the existing GPU computation path change? | Range-only 0% versus fixed 0%. Both use 4,096-token blocks. |
| How much does block size matter? | Fixed 0% at 4,096 versus 32,768 tokens per block. |
| Does the range repair help the mixed path? | Old and fixed 25% CPU at 4,096 tokens per block. |
| Does 25% CPU help with the repaired code? | Fixed 0% versus fixed 25% at each block size. Also compare range-only 0% and fixed 25% at 4,096 tokens to use the same per-block attention implementation. |

The old 0% and range-only 0% pair, and the old 25% and fixed 25% pair, require bitwise-identical logits at matched block size. The fixed 0% path must match the existing GPU path bit for bit at both block sizes. Cross-share comparisons record numeric differences separately because the math is grouped differently. The raw timing records retain the logits hashes, memory and logical tensor payload for each trajectory.

Keep this as a targeted benchmark of the new runtime. Reuse the archived simulator and its original acceptance scores for the release it measured. The old fitted latency model does not predict the cost of the new code.
