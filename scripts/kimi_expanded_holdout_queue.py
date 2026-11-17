"""Independent-holdout coordinator: verified evidence archive, bounded remote state, serial GPU jobs."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import tarfile
import time

SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=12','-o','StrictHostKeyChecking=yes','-o','IdentitiesOnly=yes',
     '-i',str(Path.home()/'.ssh/id_ed25519_uwaterloo_ece621'),'group1@ece-nebula20.eng.uwaterloo.ca']
SCP=['scp',*SSH[1:-1]]
EXCLUDED={'hf','triton','inductor','__pycache__'}


def configure_transport(jump_host):
    if jump_host:
        assert '-J' not in SSH, 'transport already configured'
        SSH[-1:-1]=['-J',jump_host]
        SCP[:]=['scp',*SSH[1:-1]]


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()


def remote(code,*args,python='python3'):
    return subprocess.check_output(SSH+[shlex.join([python,'-c',code,*map(str,args)])],text=True)


def copy(source,target):subprocess.run(SCP+[source,target],check=True)


def run(a):
    root=a.remote_root;local=a.local_root;plan=json.loads(a.manifest.read_text());local.mkdir(exist_ok=True)
    eventfile=local/(a.manifest.stem+'-events.jsonl')
    with eventfile.open('x') as log:
        def emit(event,**fields):
            row=dict(event=event,time=time.time(),**fields);line=json.dumps(row)
            log.write(line+'\n');log.flush();print(line,flush=True)
        def status(name):
            return remote('from pathlib import Path;import sys;p=Path(sys.argv[1])/sys.argv[2]/"status";print(p.read_text().strip() if p.exists() else "QUEUED")',root,name).strip()
        def wait_status(name,timeout):
            deadline=time.monotonic()+timeout
            previous_state=None
            while time.monotonic()<deadline:
                state="CONNECTION_UNAVAILABLE"
                try:
                    state=status(name)
                    if state!=previous_state:
                        emit('job_state',job=name,state=state);previous_state=state
                    if state=='COMPLETE' or state.startswith('FAILED'):return state
                except subprocess.CalledProcessError as exc:
                    # Only the read-only status query is safe to retry after a
                    # lost response. Never retry gpu-submit or other mutations.
                    if exc.returncode!=255:raise
                    emit('status_connection_retry',job=name)
                time.sleep(plan.get('queue_poll_seconds',1800) if state in ('QUEUED','CONNECTION_UNAVAILABLE') else plan.get('running_poll_seconds',30))
            raise TimeoutError(name+' status deadline')
        resumed=plan.get('resume_existing_job')
        if resumed:
            assert plan['jobs'][0]['name']==resumed
            assert plan.get('previous_coordinator_confirmed_exited') is True
            remote('''from pathlib import Path
import sys,json,time
r=Path(sys.argv[1]);assert not (r/'serial-queue.lock').exists()
p=r/'staged-queue.lock';old=json.loads(p.read_text())
assert old['manifest']==sys.argv[3]
p.write_text(json.dumps(dict(manifest=sys.argv[2],time=time.time(),resumed_from=old)))''',root,str(a.manifest),plan['resume_from_manifest'])
        else:
            remote('from pathlib import Path;import sys,json,time;r=Path(sys.argv[1]);assert not (r/"serial-queue.lock").exists();f=(r/"staged-queue.lock").open("x");json.dump(dict(manifest=sys.argv[2],time=time.time()),f);f.close()',root,str(a.manifest))
        try:
            emit('started',manifest_sha256=sha(a.manifest),coordinator_sha256=sha(Path(__file__)))
            if resumed:
                emit('adopted_existing_job',job=resumed)
                # Finish clean timing before hashing or transferring snapshots.
                wait_status(resumed,plan['jobs'][0].get('timeout',21600))
            else:
                state=wait_status(plan['prerequisite'],plan.get('prerequisite_timeout',21600))
                if state!='COMPLETE':raise RuntimeError('prerequisite '+state)
            # All newly captured states must be locally durable before eviction.
            inventory=json.loads(remote('''from pathlib import Path
import hashlib,json,sys
r=Path(sys.argv[1]);out={}
for p in sorted((r/'hold-artifacts').glob('hold-*.pt')):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 out[p.name]=dict(sha256=h.hexdigest(),bytes=p.stat().st_size)
print(json.dumps(out))''',root))
            saved_inventory=local/'holdout-artifact-inventory.json'
            if saved_inventory.exists():
                prior=json.loads(saved_inventory.read_text())
                assert all(k not in prior or prior[k]==v for k,v in inventory.items())
                inventory={**prior,**inventory}
            artifacts=local/'hold-artifacts';artifacts.mkdir(exist_ok=True)
            for name,meta in inventory.items():
                path=artifacts/name
                if not path.exists():
                    part=artifacts/(name+'.partial');copy(SSH[-1]+':'+root+'/hold-artifacts/'+name,str(part))
                    assert sha(part)==meta['sha256'];part.rename(path)
                assert path.stat().st_size==meta['bytes'] and sha(path)==meta['sha256'],name
                emit('artifact_verified',name=name,**meta)
            (local/'holdout-artifact-inventory.json').write_text(json.dumps(inventory,indent=2)+'\n')
            token_name='tokens-hold.pt'
            token_meta=json.loads(remote("""from pathlib import Path
import torch,sys,hashlib,json
r=Path(sys.argv[1])/'hold-artifacts';target=r/'tokens-hold.pt'
if not target.exists():
 p=max(r.glob('hold-*.pt'),key=lambda p:int(p.stem.split('-')[-1]))
 state=torch.load(p,mmap=True,weights_only=True)
 torch.save(state['ids'].clone(),target)
print(json.dumps(dict(sha256=hashlib.sha256(target.read_bytes()).hexdigest(),bytes=target.stat().st_size)))""",root,python='/home/group1/ece750-kimi-capacity/.venv/bin/python'))
            token_local=artifacts/token_name
            if not token_local.exists():copy(SSH[-1]+':'+root+'/hold-artifacts/'+token_name,str(token_local))
            assert sha(token_local)==token_meta['sha256']
            emit('token_stream_verified',name=token_name,**token_meta)
            for job in plan['jobs']:
                name=job['name'];folder=root+'/'+name
                env={k:str(v).replace('{root}',root) for k,v in job['env'].items()}
                env['KIMI_TOKENS']=root+'/hold-artifacts/'+token_name
                needed={Path(v).name for k,v in env.items() if k.startswith('KIMI_PREFIX')}
                # Only evict known immutable snapshots with both matching copies.
                present=json.loads(remote('from pathlib import Path;import sys,json;print(json.dumps([p.name for p in (Path(sys.argv[1])/"hold-artifacts").glob("hold-*.pt")]))',root))
                for old in set(present)-needed:
                    assert old in inventory and sha(artifacts/old)==inventory[old]['sha256']
                    remote('''from pathlib import Path
import sys,hashlib
p=Path(sys.argv[1])/'hold-artifacts'/sys.argv[2];h=hashlib.sha256()
with p.open('rb') as f:
 for b in iter(lambda:f.read(1048576),b''):h.update(b)
assert h.hexdigest()==sys.argv[3];p.unlink()''',root,old,inventory[old]['sha256'])
                    emit('remote_artifact_evicted',name=old,verified_local_sha256=inventory[old]['sha256'])
                for item in needed-set(present):
                    assert sha(artifacts/item)==inventory[item]['sha256']
                    copy(str(artifacts/item),SSH[-1]+':'+root+'/hold-artifacts/'+item)
                    remote('''from pathlib import Path
import sys,hashlib
p=Path(sys.argv[1])/'hold-artifacts'/sys.argv[2];h=hashlib.sha256()
with p.open('rb') as f:
 for b in iter(lambda:f.read(1048576),b''):h.update(b)
assert h.hexdigest()==sys.argv[3]''',root,item,inventory[item]['sha256'])
                if name!=resumed:
                    remote('''from pathlib import Path
import sys,hashlib,subprocess
r=Path(sys.argv[1]);source=r/sys.argv[2];assert hashlib.sha256(source.read_bytes()).hexdigest()==sys.argv[3]
f=r/sys.argv[4];f.mkdir();subprocess.run(['tar','-xzf',str(source),'-C',str(f)],check=True)''',root,plan['source'],plan['source_sha256'],name)
                    command=['gpu-submit','env','KIMI_RUN_DIR='+folder,*[k+'='+v for k,v in env.items()],'bash',folder+'/'+job['script']]
                    submission=subprocess.check_output(SSH+['cd '+shlex.quote(folder)+' && '+shlex.join(command)],text=True)
                    remote('from pathlib import Path;import sys;(Path(sys.argv[1])/"submission.txt").write_text(sys.argv[2])',folder,submission)
                    emit('submitted',job=name,response=submission)
                state=wait_status(name,job.get('timeout',21600))
                time.sleep(5)
                # No next GPU task starts until transfer and SHA audit finish.
                audit_code='''from pathlib import Path
import sys,json,hashlib
r=Path(sys.argv[1]);out={}
for p in sorted(r.rglob('*')):
 if not p.is_file() or p.is_symlink() or any(s in {'hf','triton','inductor','__pycache__'} for s in p.relative_to(r).parts):continue
 if p.name=='archive.sha256.json':continue
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 out[str(p.relative_to(r))]=h.hexdigest()
(r/'archive.sha256.json').write_text(json.dumps(out,indent=2)+'\\n')
print(len(out))'''
                remote(audit_code,folder)
                archive=local/(name+'.tar.partial')
                tarcmd=['tar','-C',root,'--exclude=hf','--exclude=triton','--exclude=inductor','--exclude=__pycache__','-cf','-',name]
                with archive.open('xb') as f:subprocess.run(SSH+[shlex.join(tarcmd)],stdout=f,check=True)
                with tarfile.open(archive) as tf:
                    for member in tf.getmembers():
                        assert member.name==name or member.name.startswith(name+'/')
                        assert '..' not in Path(member.name).parts and not member.issym() and not member.islnk()
                    tf.extractall(local,filter='data')
                hashes=json.loads((local/name/'archive.sha256.json').read_text())
                for filename,digest in hashes.items():assert sha(local/name/filename)==digest,filename
                archive.unlink();emit('archived',job=name,status=state,files=len(hashes))
                # Large raw outputs are now protected by a verified local copy.
                remote('''from pathlib import Path
import sys,json,hashlib
r=Path(sys.argv[1]);hashes=json.loads((r/'archive.sha256.json').read_text())
for name,digest in hashes.items():
 p=r/name
 if p.suffix!='.pt':continue
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 assert h.hexdigest()==digest;p.unlink()''',folder)
                if state!='COMPLETE':raise RuntimeError(name+' '+state)
            emit('queue_complete')
        finally:
            remote('from pathlib import Path;import sys;(Path(sys.argv[1])/"staged-queue.lock").unlink()',root)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--local-root',type=Path,required=True);p.add_argument('--remote-root',required=True)
    p.add_argument('--jump-host');a=p.parse_args();configure_transport(a.jump_host)
    run(a)
