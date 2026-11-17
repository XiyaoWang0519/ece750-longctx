"""Submit explicit profiling jobs one at a time through the course GPU queue.

Runs on the login host, never performs GPU work itself. Stops at the first
failure. The immutable manifest enumerates the source hash and every job.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def run(root,manifest):
    plan=json.loads(manifest.read_text())
    source=root/plan['source']
    assert hashlib.sha256(source.read_bytes()).hexdigest()==plan['source_sha256']
    lock=root/'serial-queue.lock'
    with lock.open('x') as f:json.dump(dict(pid=os.getpid(),manifest=str(manifest),time=time.time()),f)
    try:
        prerequisite=root/plan['prerequisite']/'status'
        deadline=time.monotonic()+plan.get('prerequisite_timeout',18000)
        while True:
            status=prerequisite.read_text().strip()
            if status=='COMPLETE':break
            if status.startswith('FAILED'):raise RuntimeError('prerequisite '+status)
            if time.monotonic()>deadline:raise TimeoutError('prerequisite')
            time.sleep(20)
        for job in plan['jobs']:
            folder=root/job['name'];folder.mkdir()
            subprocess.run(['tar','-xzf',str(source),'-C',str(folder)],check=True)
            command=['gpu-submit','env','KIMI_RUN_DIR='+str(folder)]
            command += [k+'='+str(v).replace('{root}',str(root)) for k,v in job['env'].items()]
            command += ['bash',str(folder/job['script'])]
            submitted=subprocess.run(command,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            (folder/'submission.txt').write_text(submitted.stdout)
            print(json.dumps(dict(event='submitted',job=job['name'],returncode=submitted.returncode,response=submitted.stdout,time=time.time())),flush=True)
            submitted.check_returncode()
            deadline=time.monotonic()+job.get('timeout',21600)
            while True:
                status=(folder/'status').read_text().strip() if (folder/'status').exists() else 'QUEUED'
                if status=='COMPLETE':break
                if status.startswith('FAILED'):raise RuntimeError(job['name']+' '+status)
                if time.monotonic()>deadline:raise TimeoutError(job['name']+' '+status)
                time.sleep(20)
            print(json.dumps(dict(event='complete',job=job['name'],time=time.time())),flush=True)
        print(json.dumps(dict(event='queue_complete',time=time.time())),flush=True)
    finally:lock.unlink()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True);a=p.parse_args();run(a.root,a.manifest)
