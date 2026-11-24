# nebula20 GPU 队列事件记录

> **Label: OUT OF SCOPE, do not put in the report.** Server queue incident record. Operational, not research. See the [documentation map](../../README.md) for labels.

记录时间：2026-11-22 01:28（多伦多时间，EST，UTC-5）。除非另行说明，下文时间都是多伦多时间。

## 后续进展（2026 年 11 月 23 日至 24 日）

- 项目负责人于 11 月 23 日（多伦多时间）收到助教 Yisheng Liu 的回复：教学团队已联系 Group 6，Group 6 已取消其 GPU 任务，Group 1 现在可以使用 nebula20。
- 助教尚未收到系统管理员关于 nebula21 访问权限的答复。
- 我们在 2026 年 11 月 24 日 02:55 UTC 检查时，Group 1 的任务 `ed2b47e5` 正在 nebula20 上运行，并在提交后数秒内开始运行。
- 助教的回复没有说明原因或意图。队列行为的原因仍未确定。

以下内容保留 11 月 22 日记录时的状态。

## 结论

1. **我们已经等了 6 小时 25 分钟，任务还没有开始。** 任务 `3dfd5679` 于 11 月 21 日 19:02:33 提交，截至 11 月 22 日 01:28:05 仍未启动。
2. **7000 秒默认时限目前没有被执行。** group7 的一个任务运行了约 7 小时 3 分钟，group6 当前任务已运行 4 小时 1 分钟以上。
3. **group6 的任务 `895b5f1f` 一边运行，一边以同一 ID 排在等待队列最前面。** 它结束后很可能再运行一次，排在后面的 group7、group1、hr9patel 和 group8 都会继续被推迟。
4. **没有证据显示 group6 恶意占用或手动插队。** 队列行为异常已确认。原因是系统自动重新投递还是人为操作，需要管理员查看 worker 和 Redis 日志。

## 已确认的事实

### 与教学团队的沟通

| 时间 | 事件 | 来源 |
|---|---|---|
| 11 月 17 日 21:53 | 我们在 Piazza 发帖（@37），反映队列延迟 | Piazza 摘要邮件 |
| 11 月 19 日 17:40 | 我们把帖子发给 Tahsin Reza 教授和 Yisheng Liu | Outlook |
| 11 月 19 日 17:53 | Yisheng 回复会检查调度情况，并与系统管理员讨论 | Outlook |
| 11 月 19 日 18:23 | 我们回信致谢 | Outlook |
| 11 月 19 日 20:11 | Reza 教授在 Piazza 回复，让 Yisheng 在无法解决时请 Mike 查看 | Piazza 通知邮件 |
| 11 月 22 日 01:28 | Outlook 中搜索 `nebula20`，没有发现更新的回复 | Outlook |

Outlook 网页版按太平洋时间显示，上表的邮件时间已加 3 小时换算为多伦多时间。11 月 17 日的 21:53 是 Piazza 摘要正文里的时间，未标注时区，这里按多伦多时间记录。

11 月 17 日的帖子还记录了以下内容。这些数字来自当时的帖子，本次没有重新核对原始日志：

- 11 月 13 日至 16 日有 14 次等待超过 2 小时，最长 5 小时 5 分钟。
- 11 月 17 日 17:53，一个 group6 launcher 已运行 8,035 秒。
- 11 月 17 日 21:36，另一个 group6 launcher 已运行 12,133 秒，当时我们排在队列第一位，已等待约 3 小时 16 分钟。
- 当时还看到一个运行超过 18 小时的 group6 Python 进程。
- LEARN 上的课程指南写明每个任务默认时限为 7,000 秒。本次没有重新打开 LEARN 核对。

### 本次任务时间线

| 时间 | 事件 |
|---|---|
| 11 月 19 日 18:18 | AntiGravity 提交 fair-split 512K 任务 `31151bd8`，结果目录位于 `/dev/shm`，没有 keeper |
| 11 月 19 日 21:58 | 该 scratch 目录最后一次变动 |
| 11 月 21 日 18:59 | 检查时只剩 `triton` 缓存目录，没有状态文件、日志或测量结果 |
| 11 月 21 日 18:59:25 | 我们的检查会话退出后，剩余目录也从 `/dev/shm` 消失 |
| 11 月 21 日 19:02:16 | 启动 72 小时 keeper，并验证 SSH 断开后仍然存活 |
| 11 月 21 日 19:02:33 | 提交重跑任务 `3dfd5679` |
| 11 月 21 日 19:08 | 队列为：group7 `c8ef7baf` 运行中，等待 group6 `895b5f1f`、group7 `78ff48df`、group1 `3dfd5679` |
| 11 月 21 日 21:26:19 | `c8ef7baf` 成功结束，`895b5f1f` 同一秒开始运行 |
| 11 月 21 日 22:16 | `895b5f1f` 显示为 worker 已占用，不在等待队列中 |
| 11 月 22 日 01:21 | `895b5f1f` 仍在运行，同时出现在等待队列第一位，标记为 `redelivered=True` |
| 11 月 22 日 01:28 | 状态不变，我们的任务仍未开始 |

### 01:28 的队列

| 位置 | Group | 任务 ID | 状态 |
|---|---|---|---|
| 运行中 | group6 | `895b5f1f` | 已运行 14,506 秒（4 小时 1 分 46 秒） |
| 等待 1 | group6 | `895b5f1f` | 同一任务，`redelivered=True` |
| 等待 2 | group7 | `78ff48df` | 等待中 |
| 等待 3 | **group1** | `3dfd5679` | 等待中 |
| 等待 4 | hr9patel | `5797422e` | 等待中 |
| 等待 5 | group8 | `a9c2e010` | 等待中 |

### 调度器配置

- `/opt/gpu-queue/tasks.py` 设置 `time_limit=7200`、`soft_time_limit=7140`、`task_acks_late=True`，没有设置 Redis 的 `visibility_timeout`。
- worker 以 `--concurrency=1 --pool=solo` 运行。worker PID `3213091` 从 11 月 19 日 01:18 起没有重启。
- `c8ef7baf` 从约 14:23:33 运行到 21:26:19，约 25,366 秒，是 7,000 秒的 3.6 倍。
- `895b5f1f` 在 01:28:05 已运行 14,506 秒，是 7,000 秒的 2.1 倍。
- `gpu-submit` 限制每个用户只能有一个排队任务，但任务一开始运行就释放名额。因此，运行一个任务时再排一个任务符合现有设计。
- Redis 监听 `127.0.0.1:6379`，本次读取不需要密码，服务器上的用户都可能访问。

## 我们的推测

| 推测 | 支持证据 | 反面或缺失证据 | 判断 |
|---|---|---|---|
| Celery/Redis 自动重新投递了长任务 | 带有 `redelivered=True`；开启了 `acks_late`；未配置可见性超时，默认值为 1 小时 | `c8ef7baf` 运行 7 小时，在我们观察期间没有出现同样的重新投递；触发者未知 | 可能性较高，待日志确认 |
| 有人手动修改了队列 | Redis 无密码，技术上可行；任务回到了最前面 | 没有任何直接证据显示有人写入 Redis | 无直接证据 |
| group6 用脚本持续提交任务 | 多次观察到 group6 长时间运行的进程和连续任务 | 没有读取其脚本；连续提交本身不违反 `gpu-submit` 的设计，我们组之前也用过 coordinator | 有可能，符合现有设计 |
| group6 有意长期占用 GPU | 多次长任务，且任务运行时间超过默认时限 | 不知道他们是否获得延期；没有意图证据 | 无证据，待确认 |
| 时限没有生效是因为 `solo` 模式 | 配置的 7200 秒没有终止运行 25,366 秒的任务 | 未在该服务器上单独做复现实验 | 可能性很高 |

## 我们自己的问题

- 上一次结果丢失的直接风险来自我们：任务放在 `/dev/shm`，提交时没有 keeper。服务器默认 `RemoveIPC`，`group1` 未开启 linger，最后一个会话退出时可能清除这些文件。
- `31151bd8` 是否真正完成未知，这次结果丢失与 group6 没有已知关联。
- 11 月 21 日的检查会话退出后，残留的 `triton` 缓存目录也被清除。
- 为了确认排队顺序，我们只读访问了 Redis 队列，只提取了用户名、任务 ID 前缀和投递状态。我们没有修改队列，也没有操作其他组的任务。
- 我们的 `3dfd5679` 也没有设置超时，并且目前没有防重复保护。如果它运行超过可见性超时，也可能被重复执行。

## 需要管理员确认

1. `895b5f1f` 为什么回到等待队列，是否应移除这条重复记录。
2. 11 月 21 日 22:16 至 11 月 22 日 01:21 之间，是谁或什么触发了重新投递。
3. `c8ef7baf` 和 `895b5f1f` 是否有超过 7,000 秒的延期。
4. 是否修复时限执行，例如不再依赖 `solo` 模式下的 Celery 时限。
5. 是否配置足够长的 `visibility_timeout`，并限制 Redis 访问。
6. 截止日期前能否为短任务提供专用时段或优先通道。

## 给 Yisheng 的跟进邮件（已发送）

收件人：Yisheng Liu。抄送：Tahsin Reza。发送时间：11 月 22 日 01:45（多伦多时间，Outlook 显示为 11 月 21 日 22:45 太平洋时间）。

```text
Subject: Re: ECE 750 T39 Group 1: Follow-up on nebula20 GPU queue delays

Hi Yisheng and Professor Reza,

Thank you again for looking into this. We are still blocked by the GPU queue and may need Mike's help, as Professor Reza suggested on Piazza.

Our current job (3dfd5679) was submitted at 7:02 p.m. on Nov. 21 and has now been waiting for more than 6.5 hours without starting. We have made no GPU progress today because the GPU has been continuously occupied by long-running jobs from other groups. Task c8ef7baf (group7) ran for about 7 hours, and task 895b5f1f (group6) started at 9:26 p.m. and has now been running for more than 4 hours. The course guide lists a default limit of about 2 hours per job.

The group6 task also appears a second time at the front of the waiting queue, marked as redelivered, so it may run again when the current run ends. If this was not arranged by the teaching team, then we believe they are exploiting this scheduling system to put their task in front of ours. Could someone check the scheduler logs and remove the duplicate entry?

The time limit also does not appear to be enforced, possibly because the worker uses --pool=solo. If these jobs have approved extensions, please disregard that part.

With our presentation on December 1, would it be possible to remove the duplicate and provide a short-job window before the deadline?

Thank you,
Xiyao Wang
ECE 750, Group 1
```
