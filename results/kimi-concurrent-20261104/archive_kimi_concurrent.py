"""Export owned experiment evidence after jobs stop; never include runtime caches."""
import argparse
import hashlib
from pathlib import Path
import tarfile


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def archive(root,output,omit_known_training_prefixes=False):
    paths=[]
    for p in sorted(root.rglob('*')):
        if not p.is_file() or p.is_symlink():continue
        rel=p.relative_to(root)
        if any(x in ('hf','triton','inductor','__pycache__') for x in rel.parts):continue
        if p.name=='remote-evidence.sha256' or p.name.endswith('.tar.gz'):continue
        if p.suffix not in ('.py','.sh','.md','.json','.jsonl','.txt','.csv','.sha256','.pt','.log') and p.name!='status' and not p.name.endswith('.json.gz'):continue
        paths.append(p)
    manifest=root/'remote-evidence.sha256'
    manifest.write_text(''.join(f'{sha(p)}  {p.relative_to(root)}\n' for p in paths))
    omitted=[p for p in paths if omit_known_training_prefixes and p.parent.name=='artifacts'
             and p.name in ('train4k-prefix.pt','train16k-prefix.pt','train32k-prefix.pt','train128k-prefix.pt')]
    with tarfile.open(output,'w:gz',compresslevel=1) as t:
        for p in paths+[manifest]:
            if p not in omitted:t.add(p,arcname=str(p.relative_to(root)),recursive=False)
    return dict(files=len(paths),uncompressed_bytes=sum(p.stat().st_size() for p in paths),
                omitted_known_files=[str(p.relative_to(root)) for p in omitted],
                archive_bytes=output.stat().st_size(),manifest_sha256=sha(manifest),archive_sha256=sha(output))


if __name__=='__main__':
    import json
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--omit-known-training-prefixes',action='store_true')
    a=p.parse_args();print(json.dumps(archive(a.root,a.output,a.omit_known_training_prefixes)))
