"""Sequential same-prefix bundles, one submitted allocation; archive only at idle barriers.
Scheduling only. Frozen source archive, predictors and benchmark are never edited.
A submission intent is durable before gpu-submit; uncertain submissions stop, never retry.
"""
import argparse,hashlib,json,os,shlex,subprocess,sys,tarfile,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.kimi_expanded_holdout_queue import SSH,SCP,configure_transport,remote,sha

BUNDLE_EXEC="import json,os,subprocess,time\nfrom pathlib import Path\nroot=Path(os.environ['KIMI_PIPELINE_ROOT']); here=Path(os.environ['KIMI_RUN_DIR'])\nmembers=json.loads((here/'bundle-members.json').read_text())\n(here/'status').write_text('RUNNING\\n')\nfor job in members:\n p=root/job['name']\n # A started child is never silently restarted, even after an interrupted allocation.\n assert not (p/'status').exists() and not (p/'allocation-started').exists(), str(p)\n env={k:v for k,v in os.environ.items() if not k.startswith('KIMI_')}\n env.update({k:str(v).replace('{root}',str(root)) for k,v in job['env'].items()})\n env.update(KIMI_RUN_DIR=str(p),KIMI_TOKENS=str(root/'hold-artifacts/tokens-hold.pt'))\n (p/'allocation-started').write_text(str(time.time()))\n with (p/'bundle-process.log').open('x') as log:\n  result=subprocess.run(['bash',job['script']],cwd=p,env=env,stdout=log,stderr=subprocess.STDOUT)\n (p/'allocation-finished').write_text(str(time.time()))\n if result.returncode or not (p/'status').exists() or (p/'status').read_text().strip()!='COMPLETE':\n  (p/'status').write_text('FAILED bundle child exit='+str(result.returncode)+'\\n')\n  (here/'status').write_text('FAILED child '+job['name']+'\\n')\n  raise SystemExit(result.returncode or 1)\n(here/'status').write_text('COMPLETE\\n')\n"

RUNNER='''#!/usr/bin/env bash
set -euo pipefail
cd "${KIMI_RUN_DIR:?}"
trap 'rc=$?; if [ "$rc" -ne 0 ]; then printf "FAILED scheduler exit=%s\\n" "$rc" > status; fi; date +%s > allocation-finished' EXIT
deadline=$((SECONDS + 6900))
exec 9>"${KIMI_PIPELINE_ROOT:?}/pipeline-timing.lock"
if ! flock -w 30 9; then printf 'FAILED overlapping allocation\\n' > status; exit 73; fi
if [ -n "${KIMI_PREDECESSOR:-}" ] && [ "$(cat "$KIMI_PREDECESSOR/status")" != COMPLETE ]; then
 printf 'FAILED predecessor incomplete\\n' > status; exit 74
fi
printf '%s\\n' "$(date +%s)" > allocation-started
set +e
remaining=$((deadline - SECONDS))
[ "$remaining" -gt 0 ] || exit 124
timeout --signal=TERM --kill-after=10s "${remaining}s" bash "${KIMI_FROZEN_SCRIPT:?}"
rc=$?
set -e
if [ "$rc" -ne 0 ]; then printf 'FAILED scheduler exit=%s\\n' "$rc" > status; fi
printf '%s\\n' "$(date +%s)" > allocation-finished
exit "$rc"
'''

def prefixes(job):return {Path(v).name for k,v in job['env'].items() if k.startswith('KIMI_PREFIX')}
def pairable(a,b):return prefixes(a)==prefixes(b) and a['script']==b['script']
def run(a):
 p=a.local_root;r=a.remote_root;plan=json.loads(a.manifest.read_text());jobs=plan['jobs'];name0=plan['resume_existing_job']
 assert jobs[0]['name']==name0
 try:os.kill(plan['previous_pid'],0)
 except ProcessLookupError:pass
 else:raise RuntimeError('previous coordinator still exists')
 seal=json.loads((p/'independent-freeze-v5.json').read_text())
 for entry in seal['predictors'].values():assert sha(Path(entry['path']))==entry['sha256']
 partition=json.loads((p/'independent-measure-staged-v11-partition-audit.json').read_text())
 assert sha(a.manifest)==partition['manifest_sha256']
 events=(p/(a.manifest.stem+'-events.jsonl')).open('x')
 def emit(event,**kw):
  row=dict(event=event,time=time.time(),**kw);line=json.dumps(row);events.write(line+'\n');events.flush();os.fsync(events.fileno());print(line,flush=True)
 def status(job):
  return remote("from pathlib import Path\nimport sys,fcntl,json,time\np=Path(sys.argv[1]);s=(p/'status').read_text().strip() if (p/'status').exists() else 'QUEUED'\nif s=='RUNNING' and (p/'allocation-finished').exists():\n with (p.parent/'pipeline-timing.lock').open('a') as f:\n  try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)\n  except BlockingIOError:pass\n  else:\n   (p/'stale-running-recovery.json').write_text(json.dumps(dict(time=time.time(),original_status=s,reason='allocation-finished exists and timing lock idle')))\n   s='FAILED allocation ended with stale RUNNING';(p/'status').write_text(s+'\\n')\nprint(s)\n",r+'/'+job['name']).strip()
 def observe(job):
  try:return status(job)
  except subprocess.CalledProcessError as e:
   if e.returncode!=255:raise
   emit('connection_unavailable',job=job['name']);return 'CONNECTION_UNAVAILABLE'
 def done(s):return s=='COMPLETE' or s.startswith('FAILED')
 def idle_guard(batch):
  # Only call for every submitted member of the pair; no next pair is submitted yet.
  remote('''from pathlib import Path
import sys,json,fcntl
r=Path(sys.argv[1]);names=json.loads(sys.argv[2]);legacy=sys.argv[3]
for n in names:
 p=r/n;s=(p/'status').read_text().strip();assert s=='COMPLETE' or s.startswith('FAILED'),(n,s)
 if n!=legacy:assert (p/'allocation-finished').exists(),n
with (r/'pipeline-timing.lock').open('a') as f:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
''',r,json.dumps([j['name'] for j in batch]),name0)
 def prepare(job):
  # Small control payload only (<4 MiB source); never stages a prefix here.
  remote('''from pathlib import Path
import sys,hashlib,json,subprocess
r=Path(sys.argv[1]);j=json.loads(sys.argv[2]);src=r/sys.argv[3]
assert src.stat().st_size<4*1024*1024
assert hashlib.sha256(src.read_bytes()).hexdigest()==sys.argv[4]
for k,v in j['env'].items():
 if k.startswith('KIMI_PREFIX'):assert Path(v.replace('{root}',str(r))).exists()
p=r/j['name'];p.mkdir();subprocess.run(['tar','-xzf',str(src),'-C',str(p)],check=True)
if 'members' in j:
 for child in j['members']:
  q=r/child['name']
  if q.exists():
   assert not any((q/n).exists() for n in ['submission-intent.json','submission.txt','status','allocation-started']),str(q)
   assert json.loads((q/'schedule-job.json').read_text())==child
   subprocess.run(['sha256sum','-c','source.sha256'],cwd=q,stdout=subprocess.DEVNULL,check=True)
  else:
   q.mkdir();subprocess.run(['tar','-xzf',str(src),'-C',str(q)],check=True)
   (q/'schedule-configs.json').write_text(json.dumps(child['configs'],indent=2)+'\\n')
   (q/'schedule-job.json').write_text(json.dumps(child,indent=2)+'\\n')
 (p/'bundle-members.json').write_text(json.dumps(j['members']))
 (p/'bundle-exec.py').write_text(sys.argv[6])
 (p/'bundle.sh').write_text('#!/usr/bin/env bash\\nset -euo pipefail\\nexec python3 -u bundle-exec.py\\n')
(p/'pipeline-runner.sh').write_text(sys.argv[5])
if 'configs' in j:(p/'schedule-configs.json').write_text(json.dumps(j['configs'],indent=2)+'\\n')
(p/'schedule-job.json').write_text(json.dumps(j,indent=2)+'\\n')
''',r,json.dumps(job),plan['source'],plan['source_sha256'],RUNNER,BUNDLE_EXEC)
  emit('prepared_small_control_files',job=job['name'])
 def submit(job,predecessor=None):
  # No retry of this operation. Intent plus remote submission.txt allow manual adoption.
  emit('submission_intent',job=job['name'],predecessor=predecessor)
  env={k:str(v).replace('{root}',r) for k,v in job['env'].items()}
  env.update(KIMI_RUN_DIR=r+'/'+job['name'],KIMI_TOKENS=r+'/hold-artifacts/tokens-hold.pt',KIMI_PIPELINE_ROOT=r,KIMI_FROZEN_SCRIPT=job['script'],KIMI_PREDECESSOR=r+'/'+predecessor if predecessor else '')
  response=remote('''from pathlib import Path
import sys,json,subprocess
r=Path(sys.argv[1]);name=sys.argv[2];pred=sys.argv[3];env=json.loads(sys.argv[4]);p=r/name
if pred:
 state=(r/pred/'status').read_text().strip()
 if state!='RUNNING':print('NOT_SUBMITTED predecessor '+state);sys.exit(0)
with (p/'submission-intent.json').open('x') as f:json.dump(dict(predecessor=pred,env=env),f)
result=subprocess.run(['gpu-submit','env',*[k+'='+v for k,v in env.items()],'bash','pipeline-runner.sh'],cwd=p,text=True,capture_output=True)
(p/'submission.txt').write_text(result.stdout+result.stderr)
print(result.stdout+result.stderr,end='');sys.exit(result.returncode)
''',r,job['name'],predecessor or '',json.dumps(env))
  if response.startswith('NOT_SUBMITTED'):
   emit('prequeue_race_skipped',job=job['name'],response=response);return False
  assert 'Task ID :' in response,response
  emit('submitted',job=job['name'],response=response,prequeued=bool(predecessor));return True
 def stage(job):
  # Between pairs only. Local immutable artifact check before any eviction.
  inv=json.loads((p/'holdout-artifact-inventory.json').read_text());needed=prefixes(job)
  present=json.loads(remote("from pathlib import Path;import sys,json;print(json.dumps([x.name for x in (Path(sys.argv[1])/'hold-artifacts').glob('hold-*.pt')]))",r))
  for name in set(present)-needed:
   assert sha(p/'hold-artifacts'/name)==inv[name]['sha256']
   remote('''from pathlib import Path
import sys,hashlib
p=Path(sys.argv[1])/'hold-artifacts'/sys.argv[2];h=hashlib.sha256()
with p.open('rb') as f:
 for b in iter(lambda:f.read(1048576),b''):h.update(b)
assert h.hexdigest()==sys.argv[3];p.unlink()
''',r,name,inv[name]['sha256']);emit('prefix_evicted',name=name)
  for name in needed-set(present):
   path=p/'hold-artifacts'/name;assert sha(path)==inv[name]['sha256']
   subprocess.run(SCP+[str(path),SSH[-1]+':'+r+'/hold-artifacts/'+name],check=True)
   remote('''from pathlib import Path
import sys,hashlib
p=Path(sys.argv[1])/'hold-artifacts'/sys.argv[2];h=hashlib.sha256()
with p.open('rb') as f:
 for b in iter(lambda:f.read(1048576),b''):h.update(b)
assert h.hexdigest()==sys.argv[3]
''',r,name,inv[name]['sha256']);emit('prefix_staged',name=name)
 def archive(job):
  for member in job.get('members',[]):
   state=observe(member)
   if state=='RUNNING':
    remote("from pathlib import Path;import sys;p=Path(sys.argv[1]);(p/'status').write_text('FAILED interrupted bundle allocation\\n')",r+'/'+member['name'])
    state='FAILED interrupted bundle allocation'
   if done(state):archive(member)
   else:emit('member_not_started',job=member['name'],state=state)
  name=job['name'];folder=r+'/'+name
  remote('''from pathlib import Path
import sys,json,hashlib
r=Path(sys.argv[1]);out={}
for p in sorted(r.rglob('*')):
 if not p.is_file() or p.is_symlink() or any(s in {'hf','triton','inductor','__pycache__'} for s in p.relative_to(r).parts) or p.name=='archive.sha256.json':continue
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 out[str(p.relative_to(r))]=h.hexdigest()
(r/'archive.sha256.json').write_text(json.dumps(out,indent=2)+'\\n')
''',folder)
  target=p/(name+'.tar.partial')
  with target.open('xb') as f:subprocess.run(SSH+[shlex.join(['tar','-C',r,'--exclude=hf','--exclude=triton','--exclude=inductor','--exclude=__pycache__','-cf','-',name])],stdout=f,check=True)
  with tarfile.open(target) as tf:
   for m in tf.getmembers():assert (m.name==name or m.name.startswith(name+'/')) and '..' not in Path(m.name).parts and not m.issym() and not m.islnk()
   tf.extractall(p,filter='data')
  hashes=json.loads((p/name/'archive.sha256.json').read_text())
  for n,h in hashes.items():assert sha(p/name/n)==h,(name,n)
  target.unlink();emit('archived',job=name,files=len(hashes),status=(p/name/'status').read_text().strip())
  remote('''from pathlib import Path
import sys,json,hashlib
r=Path(sys.argv[1]);hs=json.loads((r/'archive.sha256.json').read_text())
for n,h in hs.items():
 p=r/n
 if p.suffix=='.pt':
  digest=hashlib.sha256()
  with p.open('rb') as f:
   for b in iter(lambda:f.read(1048576),b''):digest.update(b)
  assert digest.hexdigest()==h;p.unlink()
''',folder)
 # Takeover requires stopped/exited old controller and exact old lock ownership.
 remote('''from pathlib import Path
import sys,json,time,fcntl
r=Path(sys.argv[1]);guard=(r/'pipeline-timing.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB);assert not (r/'serial-queue.lock').exists();p=r/'staged-queue.lock';old=json.loads(p.read_text());assert old['manifest']==sys.argv[2]
p.write_text(json.dumps(dict(manifest=sys.argv[3],time=time.time(),resumed_from=old)))
''',r,plan['resume_from_manifest'],str(a.manifest))
 emit('adopted_existing_job',job=name0,manifest_sha256=sha(a.manifest),coordinator_sha256=sha(Path(__file__)))
 index=0
 while index<len(jobs):
  first=jobs[index];second=None  # Bundles already combine same-prefix jobs within one allocation.
  if index>0 or plan.get('fresh_start'):stage(first);prepare(first)
  # No large transfers/hash work from here until all submitted jobs finish.
  if second:prepare(second)
  if index>0 or plan.get('fresh_start'):submit(first)
  submitted=[first];second_submitted=False;states={};deadline=time.monotonic()+172800
  while True:
   assert time.monotonic()<deadline,'bounded pair monitor deadline; preserve tasks and lock'
   state=observe(first)
   if states.get(first['name'])!=state:emit('job_state',job=first['name'],state=state);states[first['name']]=state
   if state=='RUNNING' and second and not second_submitted:
    second_submitted=submit(second,first['name'])
    if second_submitted:submitted.append(second)
   if second_submitted:
    other=observe(second)
    if states.get(second['name'])!=other:emit('job_state',job=second['name'],state=other);states[second['name']]=other
   if all(done(states.get(j['name'],'')) for j in submitted):break
   time.sleep(plan['running_poll_seconds'] if any(s=='RUNNING' for s in states.values()) else plan['queue_poll_seconds'])
  time.sleep(5);idle_guard(submitted);emit('idle_archive_barrier',jobs=[j['name'] for j in submitted])
  for j in submitted:archive(j)
  if any(states[j['name']]!='COMPLETE' for j in submitted):raise RuntimeError('failed pair archived; preserve evidence and stop')
  if second and not second_submitted:
   # Prepared folder exists after a completion race: run it now as a singleton.
   submit(second);deadline=time.monotonic()+172800
   while True:
    state=observe(second);emit('job_state',job=second['name'],state=state)
    if done(state):break
    assert time.monotonic()<deadline
    time.sleep(plan['running_poll_seconds'] if state=='RUNNING' else plan['queue_poll_seconds'])
   time.sleep(5);idle_guard([second]);archive(second)
   assert state=='COMPLETE'
  index+=2 if second else 1
 emit('queue_complete_requires_acceptance_audits')
 remote("from pathlib import Path;import sys,json;p=Path(sys.argv[1])/'staged-queue.lock';assert json.loads(p.read_text())['manifest']==sys.argv[2];p.unlink()",r,str(a.manifest))

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--manifest',type=Path,required=True);parser.add_argument('--local-root',type=Path,required=True);parser.add_argument('--remote-root',required=True);parser.add_argument('--jump-host',required=True);args=parser.parse_args();configure_transport(args.jump_host);run(args)
