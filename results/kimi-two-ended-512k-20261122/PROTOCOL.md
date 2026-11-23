# Two-ended CPU/GPU decode at 512K

Written November 22, 2026, before any GPU measurement of this scheduler.

## Question

Can the CPU and GPU find their balance point at run time, where

`CPU compute time = KV transfer time + GPU compute time`,

and does that make decode faster than the GPU-only path?

The CPU claims history tiles from the front and the GPU claims tiles from the back until they meet. No CPU share is configured. Each layer records the tokens each side processed, the resulting share, both finish times and their gap.

## Setup

Use Kimi Linear 48B in BF16, batch one, six CPU threads per team, and the archived 524,288-token prefix `train-524288.pt` with SHA-256 `295c6e396c7faccc833b74f439f304aa1e4ceb3665bf3bd16b58631e80cf21bd`. Run `bench.kimi_expanded_measure` with [configs.json](configs.json), 16 teacher-forced steps, one warm-up and six randomized measured rounds. Run `tests.test_kimi_two_ended` with `KIMI_TEST_CUDA=1` first, because the CUDA streaming path has only been exercised locally with fake stream primitives.

Compare each two-ended path with the GPU-only control of the same retrieval budget, measured in the same process. Timings from different machines are not comparable.

## Pre-registered reading

The [two-ended simulator](../kimi-two-ended-sim-20261122/README.md) uses archived rates near 5.6 CPU tokens/us and 36.8 GPU-path tokens/us at 512K, with about 0.52 ms of fixed overhead per layer. It predicts a balance share near 12.5% and a 6.5% reduction at 512K. The new CPU kernel and overhead are unmeasured, so these are predictions to test.

Update, November 22: the [measured fixed-share run](../kimi-two-ended-sim-20261122/README.md#update-from-the-measured-fixed-share-run) implies about 4.9 CPU tokens/us and 3.7 to 4.6 ms of fixed overhead per layer. With those inputs the expected 512K result is 17% to 22% slower than GPU-only unless the overhead is reduced below about 1 ms per layer.

Correction, November 23: **that 17% to 22% expectation was wrong.** It applied the intercept of the CPU-limited branch to the GPU-limited side. The [overhead probe](../kimi-overhead-probe-20261122/README.md#result) measured two-ended decode at +0.04% and +0.72% against GPU-only, and a fixed penalty of 0.71 ms per layer.

- **Faster:** faster in all six paired rounds, with a median paired reduction above 3%. This is the project's existing practical gate.
- **Small gain:** faster in all six paired rounds, with a median reduction of 3% or less.
- **Tie:** median paired change within ±1%, without being faster in all six rounds.
- **Slower:** median paired change above +1%.

Report every configuration, including slower ones. A CPU tile size chosen from these runs needs a fresh prefix before it is reported as a held-out result.

Two-ended splits vary between runs, so logits are not expected to be bit-identical across repeats. The runner records relative L2 and top-1 agreement against the matched GPU-only reference.
