# nebula20 GPU queue incident record (English translation)

> **Label: OUT OF SCOPE, do not put in the report.** Server queue incident record. Operational, not research. See the [documentation map](../../README.md) for labels.

Translation of the [original Chinese record](nebula20-gpu-queue-incident-20261122.md), which remains the source. The follow-up email in the original was written and sent in English, so read it there.

Recorded 2026-11-22 01:28 (Toronto time, EST, UTC-5). All times below are Toronto time unless noted.

## Update (November 23 to 24, 2026)

- On November 23 (Toronto time), the project owner received a reply from TA Yisheng Liu: the teaching team contacted Group 6, Group 6 cancelled their GPU work, and Group 1 can use nebula20 now.
- The TA has not yet heard from the system administrator about access to nebula21.
- At our check at 02:55 UTC on November 24, 2026, Group 1's job `ed2b47e5` was running on nebula20. It started within seconds of submission.
- The TA's reply does not state a cause or intent. The cause of the queue behavior was not established.

The sections below keep the record as written on November 22.

## Conclusions

1. **We have waited 6 hours 25 minutes and our job has not started.** Job `3dfd5679` was submitted at 19:02:33 on November 21 and had still not started at 01:28:05 on November 22.
2. **The default 7,000-second limit is not currently being enforced.** One group7 job ran for about 7 hours 3 minutes, and the current group6 job has run for more than 4 hours 1 minute.
3. **group6's job `895b5f1f` is running and also sits at the front of the waiting queue under the same ID.** It will likely run again when it ends, which would further delay group7, group1, hr9patel and group8 behind it.
4. **There is no evidence that group6 maliciously occupied the GPU or manually jumped the queue.** The abnormal queue behavior is confirmed. Whether the cause is automatic redelivery or a manual action requires an administrator to check the worker and Redis logs.

## Confirmed facts

### Communication with the teaching team

| Time | Event | Source |
|---|---|---|
| Nov 17 21:53 | We posted on Piazza (@37) about queue delays | Piazza digest email |
| Nov 19 17:40 | We sent the post to Professor Tahsin Reza and Yisheng Liu | Outlook |
| Nov 19 17:53 | Yisheng replied that they would check the scheduling and discuss it with the system administrator | Outlook |
| Nov 19 18:23 | We replied with thanks | Outlook |
| Nov 19 20:11 | Professor Reza replied on Piazza, asking Yisheng to have Mike look if it could not be resolved | Piazza notification email |
| Nov 22 01:28 | Searching Outlook for `nebula20` found no newer reply | Outlook |

Outlook on the web displays Pacific time, so the email times above have 3 hours added to convert to Toronto time. The 21:53 time on November 17 comes from the Piazza digest body, has no time zone label, and is recorded here as Toronto time.

The November 17 post also recorded the following. These numbers come from that post and were not rechecked against raw logs this time:

- From November 13 to 16 there were 14 waits longer than 2 hours, the longest being 5 hours 5 minutes.
- At 17:53 on November 17, a group6 launcher had been running for 8,035 seconds.
- At 21:36 on November 17, another group6 launcher had been running for 12,133 seconds, while we were first in the queue and had waited about 3 hours 16 minutes.
- A group6 Python process running for more than 18 hours was also seen at the time.
- The course guide on LEARN states a default limit of 7,000 seconds per job. LEARN was not reopened to check this time.

### Timeline of this job

| Time | Event |
|---|---|
| Nov 19 18:18 | AntiGravity submitted fair-split 512K job `31151bd8`, with its results directory in `/dev/shm` and no keeper |
| Nov 19 21:58 | Last change to that scratch directory |
| Nov 21 18:59 | A check found only a `triton` cache directory, with no status file, logs or measurements |
| Nov 21 18:59:25 | After our checking session exited, the remaining directory also disappeared from `/dev/shm` |
| Nov 21 19:02:16 | Started a 72-hour keeper and verified that it survives SSH disconnection |
| Nov 21 19:02:33 | Submitted rerun job `3dfd5679` |
| Nov 21 19:08 | Queue: group7 `c8ef7baf` running; waiting group6 `895b5f1f`, group7 `78ff48df`, group1 `3dfd5679` |
| Nov 21 21:26:19 | `c8ef7baf` ended successfully and `895b5f1f` started in the same second |
| Nov 21 22:16 | `895b5f1f` shown as held by the worker and not in the waiting queue |
| Nov 22 01:21 | `895b5f1f` still running and also first in the waiting queue, marked `redelivered=True` |
| Nov 22 01:28 | State unchanged, and our job still had not started |

### Queue at 01:28

| Position | Group | Job ID | State |
|---|---|---|---|
| Running | group6 | `895b5f1f` | Running for 14,506 seconds (4 h 1 min 46 s) |
| Waiting 1 | group6 | `895b5f1f` | Same job, `redelivered=True` |
| Waiting 2 | group7 | `78ff48df` | Waiting |
| Waiting 3 | **group1** | `3dfd5679` | Waiting |
| Waiting 4 | hr9patel | `5797422e` | Waiting |
| Waiting 5 | group8 | `a9c2e010` | Waiting |

### Scheduler configuration

- `/opt/gpu-queue/tasks.py` sets `time_limit=7200`, `soft_time_limit=7140` and `task_acks_late=True`, and does not set a Redis `visibility_timeout`.
- The worker runs with `--concurrency=1 --pool=solo`. Worker PID `3213091` has not restarted since 01:18 on November 19.
- `c8ef7baf` ran from about 14:23:33 to 21:26:19, about 25,366 seconds, which is 3.6 times 7,000 seconds.
- `895b5f1f` had run for 14,506 seconds at 01:28:05, which is 2.1 times 7,000 seconds.
- `gpu-submit` limits each user to one queued job, but the slot is released as soon as a job starts. Running one job while queuing another therefore fits the existing design.
- Redis listens on `127.0.0.1:6379`. This read required no password, so any user on the server may be able to access it.

## Our hypotheses

| Hypothesis | Supporting evidence | Contrary or missing evidence | Assessment |
|---|---|---|---|
| Celery/Redis automatically redelivered a long job | Marked `redelivered=True`; `acks_late` is on; no visibility timeout is configured, and the default is 1 hour | `c8ef7baf` ran 7 hours with no such redelivery during our observation; the trigger is unknown | Fairly likely, pending logs |
| Someone manually changed the queue | Redis has no password, so it is technically possible; the job returned to the front | No direct evidence of anyone writing to Redis | No direct evidence |
| group6 submits jobs continuously with a script | Long-running group6 processes and consecutive jobs seen repeatedly | We did not read their scripts; consecutive submission does not itself violate the `gpu-submit` design, and our group has also used a coordinator | Possible, and consistent with the design |
| group6 intentionally occupies the GPU long term | Multiple long jobs that exceeded the default limit | We do not know whether they received an extension; no evidence of intent | No evidence, pending confirmation |
| The time limit fails because of `solo` mode | The configured 7,200 seconds did not stop a job that ran 25,366 seconds | Not separately reproduced on this server | Very likely |

## Our own problems

- The direct risk behind the earlier lost result came from us: the job was in `/dev/shm` and had no keeper at submission. The server defaults to `RemoveIPC`, `group1` does not have linger enabled, and these files may be cleared when the last session exits.
- Whether `31151bd8` actually finished is unknown. This lost result has no known connection to group6.
- After the November 21 checking session exited, the leftover `triton` cache directory was also removed.
- To confirm queue order, we read the Redis queue read-only and extracted only usernames, job ID prefixes and delivery state. We did not change the queue or touch other groups' jobs.
- Our `3dfd5679` also has no timeout and currently has no protection against duplicates. If it runs past the visibility timeout, it could also be executed twice.

## Questions for the administrators

1. Why did `895b5f1f` return to the waiting queue, and should this duplicate entry be removed?
2. Between 22:16 on November 21 and 01:21 on November 22, who or what triggered the redelivery?
3. Do `c8ef7baf` and `895b5f1f` have extensions beyond 7,000 seconds?
4. Will the time limit be fixed, for example by no longer relying on Celery limits under `solo` mode?
5. Will a sufficiently long `visibility_timeout` be configured and Redis access restricted?
6. Can a dedicated window or priority lane be provided for short jobs before the deadline?

## Follow-up email to Yisheng (sent)

Sent to Yisheng Liu, copying Tahsin Reza, at 01:45 on November 22 Toronto time (shown in Outlook as 22:45 Pacific on November 21). The full text is in the [original record](nebula20-gpu-queue-incident-20261122.md#给-yisheng-的跟进邮件已发送).
