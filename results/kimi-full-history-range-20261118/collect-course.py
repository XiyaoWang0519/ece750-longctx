"""Collect the course job's terminal record and small benchmark evidence."""
import hashlib
import json
from pathlib import Path
import sys
import tarfile
from uuid import UUID

sys.path.insert(0, '/opt/gpu-queue')
from tasks import run_gpu_job


def main():
    root = Path(sys.argv[1])
    task_id = str(UUID(sys.argv[2]))
    receipt = root/'submission.txt'
    if task_id not in receipt.read_text():
        raise ValueError('Submission receipt does not contain this task ID')
    job = run_gpu_job.AsyncResult(task_id)
    job.get(propagate=False)
    if job.state not in ('SUCCESS', 'FAILURE', 'REVOKED'):
        raise RuntimeError(f'Unexpected scheduler state {job.state}')
    terminal = {'id': task_id, 'state': job.state, 'ended': str(job.date_done),
                'result': str(job.result)}
    (root/'scheduler.json').write_text(json.dumps(terminal, indent=2) + '\n')

    names = ['scheduler.json', 'submission.txt', 'job.status', 'gpu.txt', 'cpu.txt',
             'cuda-tests.txt', 'measure.txt', 'measure.jsonl', 'source.sha256',
             'source-check.txt', 'prefix.sha256', 'prefix-check.txt']
    names += [log.name for log in root.glob('gpu_job_*.log')]
    evidence = [root/name for name in names if (root/name).is_file()]
    (root/'evidence.sha256').write_text(''.join(
        f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n'
        for path in evidence))
    with tarfile.open(fileobj=sys.stdout.buffer, mode='w|gz') as archive:
        for path in [*evidence, root/'evidence.sha256']:
            archive.add(path, arcname=path.name)


if __name__ == '__main__':
    main()
