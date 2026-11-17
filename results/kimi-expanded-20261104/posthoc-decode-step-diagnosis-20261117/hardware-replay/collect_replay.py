"""Wait for one submitted job and stream a small evidence archive to its owner."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
from uuid import UUID

# The course scheduler installs its Python environment and task API here.
sys.path.insert(0, "/opt/gpu-queue")
from tasks import run_gpu_job


def collect(root, task_id):
    task_id = str(UUID(task_id))
    receipt = (root / "submission.txt").read_text()
    if f"Task ID : {task_id}" not in receipt:
        raise ValueError("The staged submission receipt does not match the task")
    job = run_gpu_job.AsyncResult(task_id)
    job.get(propagate=False)
    if job.state not in ("SUCCESS", "FAILURE", "REVOKED"):
        raise RuntimeError(f"Unexpected scheduler state: {job.state}")
    record = {"id": task_id, "state": job.state, "ended": str(job.date_done),
              "result": str(job.result)}
    files = {"scheduler.json": (json.dumps(record, indent=2) + "\n").encode(),
             "submission.txt": receipt.encode()}
    names = ("job.status", "gpu.csv", "replay.jsonl", "replay.stderr",
             "source-check.txt", "source.sha256", "prefix-check.txt",
             "diagnose.py", "run.sh", "schedule-configs.json")
    for name in [*names, *(p.name for p in root.glob("gpu_job_*.log"))]:
        path = root / name
        if path.is_file():
            files[name] = path.read_bytes()
    files["results.sha256"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n"
        for name, data in sorted(files.items())
    ).encode()
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz") as archive:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o600
            archive.addfile(info, io.BytesIO(data))


if __name__ == "__main__":
    collect(Path(sys.argv[1]), sys.argv[2])
