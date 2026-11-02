#!/usr/bin/env python3
"""One-shot pilot orchestration: wait for download, queue short, then queue long.

This process never accesses CUDA. Every model run goes through gpu-submit.
It never retries a submitted job or cancels any group job.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--download-pid', type=int, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    output = repo / 'results/capacity-sequence'
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / 'sequence.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_file = output / 'state.json'
    if state_file.exists():
        raise RuntimeError('Existing sequence state: inspect it; never submit a duplicate sequence')
    state = {'jobs': [], 'real_checkpoint_1M_pass': False}

    def update(status, **fields):
        state.update(state=status, updated_utc=datetime.now(timezone.utc).isoformat(), **fields)
        temporary = state_file.with_suffix('.tmp')
        temporary.write_text(json.dumps(state, indent=2) + '\n')
        temporary.replace(state_file)
        print(json.dumps(state), flush=True)

    def wait_job(stage, lengths):
        runs = output / stage
        runs.mkdir()
        command = ['gpu-submit', 'env',
                   f'KIMI_PYTHON={repo}/.venv/bin/python',
                   f'KIMI_MODEL_DIR={args.model_dir}',
                   f'KIMI_TEXT={repo}/data/war_and_peace.txt',
                   f'KIMI_RUNS_DIR={runs}',
                   'bash', str(repo / 'scripts/kimi_capacity_job.sh'), '--lengths', lengths,
                   '--sdpa-math']
        # Store submission intent first. A crash during submit requires manual
        # inspection; restart cannot submit another copy over this state file.
        update(f'{stage.upper()}_SUBMITTING', command=command)
        result = subprocess.run(command, cwd=repo, capture_output=True, text=True)
        state['jobs'].append({'stage': stage, 'returncode': result.returncode,
                              'stdout': result.stdout, 'stderr': result.stderr})
        if result.returncode:
            raise RuntimeError(f'gpu-submit failed: {result.stdout} {result.stderr}')
        update(f'{stage.upper()}_QUEUED')
        deadline = time.monotonic() + 12 * 3600
        while time.monotonic() < deadline:
            candidates = list(runs.glob('*/status'))
            if len(candidates) > 1:
                raise RuntimeError(f'Ambiguous {stage} runs; inspect before continuing')
            if candidates:
                status_file = candidates[0]
                status = status_file.read_text().strip()
                events_file = status_file.parent / 'events.jsonl'
                if status.startswith('FAILED'):
                    raise RuntimeError(f'{stage}: {status}; see {status_file.parent}')
                if status == 'COMPLETE':
                    events = [json.loads(line) for line in events_file.read_text().splitlines()]
                    completed = [event for event in events if event['event'] == 'probe_complete']
                    if len(completed) != 1 or completed[0]['completed_lengths'] != [int(x) for x in lengths.split(',')]:
                        raise RuntimeError('Missing or mismatched completed probe lengths')
                    update(f'{stage.upper()}_PASSED', last_events=str(events_file),
                           real_checkpoint_1M_pass=completed[0]['real_checkpoint_1M_pass'])
                    return
                if state['state'] != f'{stage.upper()}_RUNNING':
                    update(f'{stage.upper()}_RUNNING', run_directory=str(status_file.parent))
                # Course worker hard limit is 7200 s. Do not infer success or
                # relaunch when an externally killed job leaves a stale status.
                if time.time() - status_file.stat().st_mtime > 7500:
                    raise RuntimeError('Run status stale beyond course time limit; inspect process and queue')
            time.sleep(20)
        raise RuntimeError('Queue wait exceeded 12 h; inspect existing submission, do not duplicate')

    try:
        update('WAITING_FOR_CHECKPOINT')
        deadline = time.monotonic() + 3600
        manifest = args.model_dir / 'capacity_snapshot.json'
        while not manifest.exists():
            os.kill(args.download_pid, 0)
            if time.monotonic() > deadline:
                raise RuntimeError('Checkpoint download has not completed in 1 h')
            time.sleep(15)
        wait_job('short', '4096')
        wait_job('long', '4096,32768,131072,262144,524288,786432,1048576')
        if not state['real_checkpoint_1M_pass']:
            raise RuntimeError('Long probe finished without a real 1M pass')
        update('COMPLETE')
    except Exception as error:
        update('NEEDS_INSPECTION', error=f'{type(error).__name__}: {error}')
        raise


if __name__ == '__main__':
    main()
