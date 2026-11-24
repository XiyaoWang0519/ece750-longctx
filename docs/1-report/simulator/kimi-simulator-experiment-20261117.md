# Kimi simulator independent evaluation and slow-step diagnosis

> **Label: IN REPORT (methodology).** Simulator work (phase 9). Report what it found and how it shaped the method, not its speed predictions. Quote only the numbers listed in the [evidence map](../evidence-map.md#simulator-methodology). See the [documentation map](../../README.md) for labels.

**November 17, 2026.** The frozen v5 simulator passed 784 of 792 whole-model decode configurations. It can estimate runtime and screen candidates on the tested hardware, but it missed reproducible slow steps in several low-thread-count configurations near one million tokens. Its ability to resolve a 2%–3% improvement remains unverified.

## Independent evaluation

| Measurement | Coverage | Result |
|---|---:|---|
| Whole-model decode | 792 configurations, 32 steps and 6 repeats each | 784 passed. Eight missed the step-error threshold. |
| Decode configuration selection | 8 candidate groups | All passed. The largest runtime penalty for the predicted choice was 1.08%. |
| Prefill | 134 configurations and 67 backend selections | All passed. The largest selection penalty was 2.46%. |
| Index upload | 5 configurations | All passed. |

For total decode time, the median absolute relative error was 1.269%, the 95th percentile was 4.557%, and the maximum was 10.494%. The step-level criterion required at least 29 of 32 steps in each configuration to fall within 15% of measured time. All eight failures used full history, one or two threads, and a CPU attention share of 0% or 12.5%. One also exceeded the p95 and total-time thresholds. The overall evaluation therefore failed. The measurements cover the RTX PRO 6000 Blackwell Max-Q and Threadripper PRO 9945WX. Cross-request FIFO scheduling, end-to-end time to first token, new hardware and small speedups require separate measurements. [Full results and scope](../../../results/kimi-expanded-20261104/final-independent-v5-20261117/REPORT.md)

Two training-only methods targeted relative speedups. Each predicted the correct direction in 123 of 144 paired comparisons with a measured difference of 2%–3%, matching the baseline refitted within each fold. The comparisons share configurations. Neither candidate qualified for promotion. The independent evaluation used frozen v5. [Grouped training validation](../../../results/kimi-delta-dev-20261115/REPORT.md)

## Steps 23 and 30 on identical input

Of 256 steps across the eight failed configurations, v5 underestimated 49 by more than 15%. Of those, 46 occurred at steps 24–31. The table shows the configuration with the largest step error. It used a 1,048,544-token prefix, one thread, the split backend, serial execution, zero CPU attention share and prefetch disabled. Steps are numbered from one. Measured times are medians over six repeats.

| Decode step | v5 prediction | Measured time | Observation |
|---|---:|---:|---|
| 23 | 1,742 ms | 1,727 ms | Within about 15 ms |
| 24 | 1,742 ms | 2,342 ms | About 0.6 seconds above prediction |
| 30 | 1,742 ms | 2,538 ms | All six repeats took 2,429–2,546 ms |
| 32 | 1,742 ms | 1,834 ms | Latency fell again |

Step 30 took about **810 ms longer** than step 23. On the same input, the expanded backend added about 3 ms and the absorbed backend about 1 ms. At both steps, each of the seven MLA layers selected all 8,192 contiguous blocks. This localizes the observed gap to the split path. The original timer measured the entire step, so individual operator costs require a separate replay. [All 256 predictions and individual measurements](../../../results/kimi-expanded-20261104/posthoc-decode-step-diagnosis-20261117/failed-config-steps.csv)

## Where the extra time went on the original GPU server

The repaired replay (job `67d62940-766d-40b5-a667-b33f6c9dc098`, completed 2026-11-18 04:47:36 UTC) ran one warm-up and six formal 32-step trajectories. All six logits hashes matched the original. Each difference below compares step 30 with step 23 in the same repeat. Positive values mean that step 30 took longer.

| Timing mode | Step 23 mean (ms) | Step 30 mean (ms) | Mean paired difference (ms) | Individual differences (ms) |
|---|---:|---:|---:|---|
| Clean | 1,700.0 | 2,352.9 | +652.8 | +671.2, +531.2, +756.1 |
| Instrumented | 1,713.5 | 2,447.4 | +733.9 | +761.6, +718.7, +721.3 |

In the original acceptance run, the difference between the two six-repeat step medians was 810.4 ms. In this replay the mean within-repeat difference was +652.8 ms with the original timer and +733.9 ms with the segment probes.

Three CPU operations accounted for **730.8 ms (99.6%)** of the 733.9 ms mean paired difference in the instrumented replay. Even with zero CPU attention share, the split backend expanded the selected blocks into about one million token positions, removed duplicates and sorted the positions during two partition checks per MLA layer. Each of these operations took longer at step 30 in all three instrumented repeats.

| Operation | Mean additional time at step 30 | Share of instrumented difference |
|---|---:|---:|
| Sort positions during the two partition checks | 339.5 ms | 46.3% |
| Remove duplicate positions | 203.8 ms | 27.8% |
| Generate and concatenate positions, excluding deduplication | 187.4 ms | 25.5% |
| All remaining work, including attention and final synchronization | 3.1 ms | 0.4% |

These are exclusive host wall times summed across all seven MLA layers. The segment covering tile streaming and partial attention added only 1.2 ms. Device utilization would require separate instrumentation. The original run recorded whole-step times only. This replay locates the slowdown in one configuration and leaves open why such a small change in length affected the CPU operations so sharply. The measurements were used solely for diagnosis.

[Paired timing summary](../../../results/kimi-expanded-20261104/posthoc-decode-step-diagnosis-20261117/hardware-replay/retry3/comparison.json) · [Raw replay events and logits hashes](../../../results/kimi-expanded-20261104/posthoc-decode-step-diagnosis-20261117/hardware-replay/retry3/replay.jsonl) · [Verified evidence archive](../../../results/kimi-expanded-20261104/posthoc-decode-step-diagnosis-20261117/hardware-replay/retry3/evidence.tgz)

## Timing the CPU operations on the original server

On November 17, a single-core replay ran the original CPU implementation with the actual history length for each step, the same full block set and zero CPU attention share. The order of the two lengths was randomized within each of ten paired repeats. Times are milliseconds per layer. The final column is the median of the within-repeat differences.

| CPU operation | Step 23 median | Step 30 median | Median paired difference |
|---|---:|---:|---:|
| Generate, combine and deduplicate positions from blocks | 41.6 | 63.9 | +22.6 |
| Sort positions during the two partition checks, combined | 50.3 | 94.1 | +44.1 |
| Scan contiguous positions | 29.2 | 29.1 | +0.1 |

Changing the array length alone reproduced part of the gap. Partition sorting accounted for 44.1 ms of additional time per layer in isolation. The other model layers were absent from this test. Estimating the share of the original 810 ms requires whole-model timing. [Individual CPU measurements](../../../results/kimi-expanded-20261104/posthoc-decode-step-diagnosis-20261117/hardware-replay/cpu-sort-replay.jsonl)

At 13:18 Toronto time on November 17, the course GPU queue reported job `1c6d61af-c399-4d16-a9dd-7d0ec8917b95` as PENDING, with an outer limit of 1,800 seconds. The prefix passed its SHA-256 check. The replay runs all 32 steps from the same prefix. After one warm-up, it runs three repeats with the original timer and three with additional probes only at steps 23 and 30. It checks the logits of every formal repeat against the original acceptance hash and compares times within each repeat. Residual wall time includes the other layers and final GPU synchronization. The collection script waits for a completion marker before archiving the diagnostic output. The replay has no role in model fitting, threshold selection or acceptance scoring. [Timing implementation](../../../results/kimi-expanded-20261104/posthoc-decode-step-diagnosis-20261117/hardware-replay/diagnose.py) · [Paired analysis](../../../results/kimi-expanded-20261104/posthoc-decode-step-diagnosis-20261117/hardware-replay/summarize.py)

**Replay outcome, November 17.** The course scheduler recorded `FAILURE` for this job at 15:39:15 Toronto time (20:39:15 UTC), with process exit code 1. At the 15:41 check the remote scratch directory was unavailable and the local collection archive was empty. The available records do not identify which command failed or whether the timed steps ran. No whole-model segment timings or replay logits were recovered.

**Recovery and CPU preflight, November 17.** The scheduler enters the submitted working directory before opening the job log. Losing that directory could therefore explain both exit code 1 and the missing log. A CPU-only replay also exposed a separate instrumentation defect: the diagnostic defined a wrapper for `Tensor.unique` but never installed it. An instrumented step would consequently fail its call-count assertion. After installing the wrapper, a server-side preflight at both target history lengths recorded 7 deduplications and 14 partition sorts over seven layers at each length.

The replacement job (`e203a931-9376-4750-b333-d2593a0e0d61`) was submitted at 15:51 Toronto time. The frozen source manifest and original 10,621,716,519-byte prefix passed verification before submission. The job uses the same configuration, 32 steps, six formal repeats, logits hash and 1,800-second limit. A process on the course jump host holds the SSH session while the job is queued and running. It waits for the scheduler’s terminal event, then writes the result and available logs to persistent storage there. Collection and SHA-256 verification were tested using the original failed task record. The replacement was awaiting its start marker at submission. [Original scheduler record](../../../results/kimi-expanded-20261104/posthoc-decode-step-diagnosis-20261117/hardware-replay/original-scheduler.json) · [Evidence collector](../../../results/kimi-expanded-20261104/posthoc-decode-step-diagnosis-20261117/hardware-replay/collect_replay.py)

**Replacement replay outcome, November 17.** The replacement received the GPU, passed the kernel preflight and loaded the frozen model. It exited at 18:14:23 Toronto time during step 23 of the warm-up. The diagnostic attempted to log a timing result that it assigned only on instrumented repeats. The warm-up uses the clean timing path. The archive passed all 13 file SHA-256 checks and contains zero target-step timings and zero completed formal trajectories. There is therefore no paired step difference or replay logits hash from this attempt. The clean path now calls the original timer. A local control-flow test with a stub timer covered all 32 steps of the warm-up and six formal repeats (224 cases). [Scheduler record](../../../results/kimi-expanded-20261104/posthoc-decode-step-diagnosis-20261117/hardware-replay/retry2-failure/scheduler.json) · [Replay events](../../../results/kimi-expanded-20261104/posthoc-decode-step-diagnosis-20261117/hardware-replay/retry2-failure/replay.jsonl) · [Traceback](../../../results/kimi-expanded-20261104/posthoc-decode-step-diagnosis-20261117/hardware-replay/retry2-failure/traceback.txt)

**Third replay submission.** Job `67d62940-766d-40b5-a667-b33f6c9dc098` was submitted at 18:20 Toronto time on November 17 with the same 1,800-second allocation limit. Before submission, the server exercised the diagnostic dispatch for all 224 steps on the CPU. The test used the frozen sample timer with GPU synchronization disabled, a fixed full block list and the real position-generation and partition-check code at the two target lengths. It verified 14 target records across one warm-up, three clean repeats and three instrumented repeats. Every instrumented target recorded 7 deduplications and 14 sorts. The restored prefix matched its archived SHA-256.

A subsequent simulator candidate measured CPU position processing on a new training grid. Its one-thread forecast rises by 414.2 ms from step 23 to step 30. The original independent scores above refer to v5. [Candidate forecast and fresh evaluation protocol](../../../results/kimi-position-correction-v1/REPORT.md)

## Archive and reproduction

The private repository contains the experiment entry points, frozen predictors, training traces for the example, acceptance summaries, failure details and diagnostic measurements. The original server export (about 2.17 GB), five prefix backups (37.63 GB total) and per-run source copies are stored locally. The export SHA-256 is `1a4583333a9751b557f2fe6119064ff7a36d84488ea4973ee06103af6e51bb4f`. Hardware replay requires the matching archived source, prefix and pinned model revision. The audit verified 118 successful run directories and retained failed attempts. The CPU example and acceptance tables are available in the repository. [Workload example](kimi-workload-simulator.md) · [Training-only small-effect study](kimi-delta-simulator.md) · [Archive policy](../../4-archive/repository-archive.md)

A clean checkout of the staged files ran 163 tests on a macOS CPU with Python 3.11 and Torch 2.15.0. Of these, 158 passed and five were skipped. The three-request CPU example reproduced a 48-step decode schedule with a simulated duration of 4,867.03 ms using the bundled training traces and frozen models.

On November 18 the whole-model correction passed the targeted evaluation on a fresh Shakespeare prefix. All eight previously failing configurations met their path criteria. The original one-thread serial configuration predicted a 579.2 ms step-30 increase against 520.2 ms measured. The original 792-configuration evaluation above documents frozen v5. [Repair protocol and independent results](../../../results/kimi-step-repair-v2/REPORT.md)
