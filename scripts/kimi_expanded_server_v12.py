"""Server-owned serial allocations. Immutable measurement children; durable intents.
Run from the frozen source checkout. No SSH or laptop dependency after READY.
"""
import argparse, contextlib, fcntl, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path

def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()
def save(p,v):
 p=Path(p); q=p.with_suffix(p.suffix+'.new');q.write_text(json.dumps(v,indent=2)+'\n');os.replace(q,p)
def state(p):return (p/'status').read_text().strip() if (p/'status').exists() else 'QUEUED'
@contextlib.contextmanager
def idle(root):
 with (root/'pipeline-timing.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);yield

def child_loop(root,folder,budget=6600):
 """Called only by gpu-submit runner; fresh processes, no extra samples."""
 start=time.monotonic();jobs=json.loads((folder/'members.json').read_text());(folder/'status').write_text('RUNNING\n')
 for j in jobs:
  p=root/j['name']
  assert j['runtime_upper_seconds']>0
  if (j['runtime_upper_seconds']>budget) or (j is not jobs[0] and time.monotonic()-start+j['runtime_upper_seconds']>budget):
   (folder/'status').write_text('DEFERRED budget\n');return
  assert not any((p/n).exists() for n in ('status','allocation-started','submission.txt')),p
  env={k:v for k,v in os.environ.items() if not k.startswith('KIMI_')}
  env.update({k:str(v).replace('{root}',str(root)) for k,v in j['env'].items()})
  env.update(KIMI_RUN_DIR=str(p),KIMI_TOKENS=str(root/'hold-artifacts/tokens-hold.pt'))
  (p/'allocation-started').write_text(str(time.time()))
  with (p/'bundle-process.log').open('x') as log:
   rc=subprocess.run(['bash',j['script']],cwd=p,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
  (p/'allocation-finished').write_text(str(time.time()))
  if rc or state(p)!='COMPLETE':
   (p/'status').write_text('FAILED child exit='+str(rc)+'\n');(folder/'status').write_text('FAILED child '+j['name']+'\n');raise SystemExit(rc or 1)
 (folder/'status').write_text('COMPLETE\n')

RUNNER='''#!/bin/bash
set -euo pipefail
cd "${KIMI_RUN_DIR:?}"
trap 'rc=$?; if [ "$rc" -ne 0 ]; then printf "FAILED scheduler exit=%s\\n" "$rc" > status; fi; date +%s > allocation-finished' EXIT
deadline=$((SECONDS+6900))
exec 9>"${KIMI_PIPELINE_ROOT:?}/pipeline-timing.lock"
flock -w 30 9 || exit 73
date +%s > allocation-started
remaining=$((deadline-SECONDS))
timeout --signal=TERM --kill-after=10s "${remaining}s" python3 "${KIMI_SERVER_SCRIPT:?}" child --root "$KIMI_PIPELINE_ROOT" --folder "$KIMI_RUN_DIR"
'''

def controller(root,control):
 plan=json.loads((control/'plan.json').read_text());jobs=plan['jobs'];record=control/'progress.json'
 for name,h in plan['predictor_files'].items():assert digest(root/name)==h
 assert digest(root/plan['source'])==plan['source_sha256']
 lock=(root/'server-v12.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 log=(control/'events.jsonl').open('a',buffering=1)
 def emit(event,**kw):
  log.write(json.dumps(dict(time=time.time(),event=event,**kw))+'\n');log.flush();os.fsync(log.fileno())
 progress=json.loads(record.read_text()) if record.exists() else dict(completed=[],active=plan['adopt'],sequence=0)
 save(record,progress)
 def archive(name,raw=True):
  p=root/name;out={}
  for f in sorted(p.rglob('*')):
   if not f.is_file() or f.is_symlink() or any(x in {'hf','triton','inductor','__pycache__'} for x in f.relative_to(p).parts) or f.name=='archive.sha256.json':continue
   out[str(f.relative_to(p))]=digest(f)
  save(p/'archive.sha256.json',out)
  # Keep independent raw artifacts in RAM; persist small evidence to disk too.
  if raw:
   dest=control/(name+'-audit.json')
   if not dest.exists():
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    subprocess.run([plan['audit_python'],'-m','analysis.audit_kimi_expanded','--runs',str(p),'--output',str(dest)],env=env,check=True)
   assert json.loads(dest.read_text())['status']=='passed'
  emit('archived_and_audited' if raw else 'control_archived',job=name,status=state(p))
 def persist():
  # Small evidence mirror: excludes logits .pt and frozen prefixes; local backups retained.
  disk=Path(plan['disk_mirror']);disk.mkdir(exist_ok=True,parents=True)
  for f in control.glob('*.json*'):shutil.copy2(f,disk/f.name)
 def maintain_resources():
  f=control/'resources.json';resources=json.loads(f.read_text()) if f.exists() else plan['resources']
  changed=False
  for kind,meta in list(resources.items()):
   if meta['started']+meta['duration']-time.time()>21600:continue
   stamp=str(int(time.time()));duration=259200
   if kind=='telemetry':
    output=root/('host-telemetry-server-'+stamp+'.jsonl');stop=root/('host-telemetry-server-'+stamp+'.stop')
    cmd=['taskset','-c','23','python3','-u',str(root/'host-telemetry.py'),'--output',str(output),'--stop-file',str(stop),'--duration',str(duration)]
   else:cmd=['sleep',str(duration)]
   proc=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
   new=dict(pid=proc.pid,started=time.time(),duration=duration)
   if kind=='telemetry':
    new.update(output=str(output),stop_file=str(stop))
    if meta.get('stop_file'):Path(meta['stop_file']).touch()
   # Old keeper may expire naturally; never kill an unverified recycled PID.
   resources[kind]=new;changed=True;emit('resource_renewed',kind=kind,resource=new)
  if changed or not f.exists():save(f,resources)
 def wait_active(active):
  p=root/active['name'];prev=None
  while True:
   maintain_resources()
   s=state(p)
   if (p/'allocation-finished').exists():
    try:
     with idle(root):
      if s=='RUNNING':save(p/'stale-running-recovery.json',dict(original_status=s,time=time.time()));(p/'status').write_text('FAILED stale RUNNING\n');s=state(p)
      if s=='COMPLETE' or s.startswith(('FAILED','DEFERRED')):return s
    except BlockingIOError:pass
   if s!=prev:emit('job_state',job=active['name'],state=s);prev=s
   time.sleep(30)
 emit('server_started',pid=os.getpid(),active=progress['active'])
 while True:
  if progress['active']:
   a=progress['active'];s=wait_active(a)
   with idle(root):
    for child in a['members']:
     q=root/child['name'];cs=state(q)
     if cs=='COMPLETE':
      archive(child['name']);
      if child['name'] not in progress['completed']:progress['completed'].append(child['name'])
     elif (q/'allocation-started').exists():
      save(q/'failure-preserved.json',dict(status=cs,parent_state=s,time=time.time()));archive(child['name'],False)
      # Explicitly stop, never retry an uncertain or numerical failure blindly.
      emit('failure_requires_review',job=child['name']);save(record,progress);persist();return
    archive(a['name'],False);progress['active']=None;save(record,progress);persist()
  # Migration gate: all immutable inputs must be staged and SHA verified before continuation.
  if not (control/'READY.json').exists():
   emit('waiting_for_verified_inputs');time.sleep(30);continue
  assert json.loads((control/'READY.json').read_text())['plan_sha256']==digest(control/'plan.json')
  remaining=[j for j in jobs if j['name'] not in progress['completed']]
  if not remaining:
   emit('measurements_complete_start_final_acceptance');persist()
   subprocess.run([plan['audit_python'],str(control/'final_acceptance.py'),str(root),str(control)],check=True)
   emit('final_acceptance_reports_ready');persist();return
  prefix=remaining[0]['env']['KIMI_PREFIX'];batch=[]
  for j in remaining:
   if j['env']['KIMI_PREFIX']!=prefix:break
   batch.append(j)
  assert all(0<j['runtime_upper_seconds']<=6600 for j in batch)
  with idle(root):
   from prefix_store import stage
   stage(root,Path(prefix).name)
   inv=json.loads((control/'inventory.json').read_text())
   artifact=root/'hold-artifacts'/Path(prefix).name
   assert artifact.stat().st_size==inv[artifact.name]['bytes'] and digest(artifact)==inv[artifact.name]['sha256']
   assert digest(root/plan['source'])==plan['source_sha256']
   for j in batch:
    q=root/j['name']
    original={k:v for k,v in j.items() if k!='runtime_upper_seconds'}
    if q.exists():
     assert not any((q/n).exists() for n in ('status','allocation-started','submission-intent.json')),q
     assert json.loads((q/'schedule-job.json').read_text())==original
    else:
     q.mkdir();subprocess.run(['tar','-xzf',str(root/plan['source']),'-C',str(q)],check=True)
     save(q/'schedule-job.json',original)
     if 'configs'in j:save(q/'schedule-configs.json',j['configs'])
   progress['sequence']+=1;name=f'independent-server-v12-{progress["sequence"]:03}';q=root/name;q.mkdir()
   save(q/'members.json',batch);(q/'runner.sh').write_text(RUNNER)
   a=dict(name=name,members=batch);progress['active']=a;save(record,progress)
   # Intent is written before dispatch. On restart adopt, NEVER re-submit this name.
   env=dict(KIMI_RUN_DIR=str(q),KIMI_PIPELINE_ROOT=str(root),KIMI_SERVER_SCRIPT=str(Path(__file__).resolve()))
   with (q/'submission-intent.json').open('x') as f:json.dump(env,f)
   result=subprocess.run(['gpu-submit','env',*[k+'='+v for k,v in env.items()],'bash','runner.sh'],cwd=q,capture_output=True,text=True)
   (q/'submission.txt').write_text(result.stdout+result.stderr)
   assert result.returncode==0 and 'Task ID :'in result.stdout,result.stdout+result.stderr
   emit('submitted',job=name,response=result.stdout,members=len(batch));persist()

def main():
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['child','controller']);p.add_argument('--root',type=Path,required=True);p.add_argument('--folder',type=Path,required=True);a=p.parse_args()
 if a.mode=='child':child_loop(a.root,a.folder)
 else:controller(a.root,a.folder)
if __name__=='__main__':main()
