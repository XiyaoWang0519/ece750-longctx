"""Stream milestones for one already submitted course task."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from uuid import UUID

sys.path.insert(0, '/opt/gpu-queue')
from tasks import run_gpu_job


def events(path):
    if path.is_file():
        with path.open('rb') as file:
            return [json.loads(line) for line in file if line.endswith(b'\n')]
    return []


def main():
    root, task = Path(sys.argv[1]), str(UUID(sys.argv[2]))
    if task not in (root/'submission.txt').read_text():
        raise ValueError('Wrong task')
    old = None
    while True:
        state = run_gpu_job.AsyncResult(task).state
        marker = root/'job.status'
        capture = events(root/'capture.jsonl')
        logs = list(root.glob('measure*.jsonl'))
        samples = [event for log in logs for event in events(log)
                   if event['event']=='trajectory']
        tests = root/'cuda-tests.txt'
        data = dict(task_id=task, queue=state, job_status=marker.read_text().strip() if marker.is_file() else None,
                    completed_prefills=[r['n'] for r in capture if r['event']=='captured'],
                    live_prefill_tokens=max((r['tokens'] for r in capture if r['event']=='prefill_progress'),default=0),
                    recorded_trajectories=len(samples),
                    cuda_passed=tests.is_file() and tests.read_text().strip().endswith('OK'))
        if data != old:
            old = data
            print(json.dumps(dict(checked_at_utc=datetime.now(timezone.utc).isoformat(),**data)),flush=True)
        if state in ('SUCCESS','FAILURE','REVOKED'):
            return
        time.sleep(40)


if __name__ == '__main__':
    main()
