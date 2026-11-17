"""Lossless byte chunk storage; all restoration occurs outside GPU allocations."""
import hashlib,json,os,struct,subprocess,zipfile,fcntl,time,argparse
from pathlib import Path
CHUNK=4<<20
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(CHUNK),b''):h.update(b)
 return h.hexdigest()
def save(p,x):
 q=p.with_suffix(p.suffix+'.new');q.write_text(json.dumps(x,indent=2)+'\n');os.replace(q,p)
def segments(p):
 bounds={0,p.stat().st_size}
 with zipfile.ZipFile(p) as z,p.open('rb') as f:
  for v in z.infolist():
   assert v.compress_type==0
   f.seek(v.header_offset); header=f.read(30); a,b=struct.unpack_from('<HH',header,26)
   start=v.header_offset+30+a+b;bounds.update([start,start+v.file_size])
 b=sorted(bounds)
 for a,z in zip(b,b[1:]):
  while a<z:
   size=min(CHUNK,z-a);yield a,size;a+=size

def read_chunk(store,h):
 p=store/'chunks'/h
 out=subprocess.run(['zstd','-q','-d','-c',str(p)],capture_output=True,check=True).stdout
 assert hashlib.sha256(out).hexdigest()==h
 return out

def verify(store,m,output=None):
 h=hashlib.sha256();size=0
 for key,n in m['chunks']:
  b=read_chunk(store,key);assert len(b)==n;h.update(b);size+=n
  if output:output.write(b)
 assert size==m['bytes'] and h.hexdigest()==m['sha256']

def build(root):
 store=root/'prefix-store';store.mkdir(exist_ok=True);(store/'chunks').mkdir(exist_ok=True)
 inv=json.loads((root/'server-v12/inventory.json').read_text());manifest={}
 with (root/'pipeline-timing.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for p in sorted((root/'hold-artifacts').glob('hold-*.pt'),reverse=True):
   assert sha(p)==inv[p.name]['sha256'];chunks=[]
   with p.open('rb') as f:
    for offset,n in segments(p):
     f.seek(offset);b=f.read(n);assert len(b)==n;key=hashlib.sha256(b).hexdigest();dest=store/'chunks'/key
     if not dest.exists():
      tmp=dest.with_suffix('.new')
      with tmp.open('wb') as out:subprocess.run(['zstd','-q','-3','-c'],input=b,stdout=out,check=True)
      os.replace(tmp,dest)
     chunks.append([key,n])
   m=dict(bytes=p.stat().st_size,sha256=inv[p.name]['sha256'],chunks=chunks);verify(store,m);manifest[p.name]=m
   save(store/'manifest.json',manifest);print(json.dumps(dict(event='verified',file=p.name,time=time.time())),flush=True)
  assert set(manifest)=={k for k in inv if k.startswith('hold-')}
  save(store/'verified.json',dict(time=time.time(),manifest_sha256=sha(store/'manifest.json'),files=len(manifest),compressed_bytes=sum(x.stat().st_size for x in (store/'chunks').iterdir())))
  print('BUILD_COMPLETE',flush=True)

def stage(root,name):
 store=root/'prefix-store'; seal=json.loads((store/'verified.json').read_text());assert sha(store/'manifest.json')==seal['manifest_sha256'];m=json.loads((store/'manifest.json').read_text());assert name in m
 # Caller holds timing lock and guarantees no measurement is active.
 target=root/'hold-artifacts'/name
 if not target.exists():
  tmp=target.with_suffix('.restoring')
  with tmp.open('wb') as f:verify(store,m[name],f)
  os.replace(tmp,target)
 assert sha(target)==m[name]['sha256']
 for other in m:
  p=root/'hold-artifacts'/other
  if other!=name and p.exists():
   assert sha(p)==m[other]['sha256'];p.unlink()
 return target
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('root',type=Path);args=a.parse_args();build(args.root)
