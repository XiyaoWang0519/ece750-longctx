"""Archive a finished repair batch after the course scheduler releases it."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
from uuid import UUID

sys.path.insert(0, '/opt/gpu-queue')
from tasks import run_gpu_job

root, stage, task = Path(sys.argv[1]), sys.argv[2], str(UUID(sys.argv[3]))
directory = root / stage
if stage not in ('train-a', 'train-b', 'holdout-a', 'holdout-b'):
    raise ValueError(stage)
if f'Task ID : {task}' not in (directory / 'submission.txt').read_text():
    raise ValueError('Receipt mismatch')
job = run_gpu_job.AsyncResult(task)
job.get(propagate=False)
if job.state not in ('SUCCESS', 'FAILURE', 'REVOKED'):
    raise RuntimeError(job.state)
files = [*directory.glob('*.jsonl'), *directory.glob('gpu_job_*.log'),
         directory/'submission.txt', directory/'source-check.txt', directory/'job.status', root/'source.sha256']
if stage.endswith('-b'):
    files.extend([root/'candidate.json', root/'candidate.sha256'])
if stage == 'holdout-b':
    files.append(root/'evaluation.json')
hashes = {}
with tarfile.open(fileobj=sys.stdout.buffer, mode='w|gz') as archive:
    for path in files:
        if path.is_file():
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            archive.add(path, arcname=path.name, recursive=False)
    extra = {'scheduler.state': job.state+'\n', 'scheduler.json': json.dumps(dict(
        id=task, state=job.state, ended=str(job.date_done), result=str(job.result)))+'\n'}
    for name, value in extra.items():
        hashes[name] = hashlib.sha256(value.encode()).hexdigest()
    extra['results.sha256'] = ''.join(f'{h}  {n}\n' for n,h in sorted(hashes.items()))
    for name, value in extra.items():
        data = value.encode()
        info = tarfile.TarInfo(name)
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
