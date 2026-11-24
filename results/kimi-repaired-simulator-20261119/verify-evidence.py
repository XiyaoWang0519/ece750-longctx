"""Cross-check recorded input and raw logits hashes against the timing records."""
import argparse
from array import array
import hashlib
import json
from pathlib import Path
import sys

import torch


def read_events(path):
    with path.open() as handle:
        rows = [json.loads(line) for line in handle]
    if rows[0]['event'] != 'started' or rows[-1]['event'] != 'complete':
        raise ValueError(f'Incomplete log {path}')
    return rows


def tensor_hash(tensor):
    t = tensor.detach().cpu().contiguous()
    header = str((str(t.dtype),list(t.shape))).encode()
    return hashlib.sha256(header+t.view(torch.uint8).numpy().tobytes()).hexdigest()


def verify(folder):
    capture = read_events(folder/'capture.jsonl')
    prefixes = {Path(r['path']).stem:r for r in capture if r['event']=='captured'}
    datasets = {}
    for log in sorted(folder.glob('measure*.jsonl')):
        rows = read_events(log)
        for row in rows:
            if row['event'] == 'workload':
                name = row['workload']
                number = row['n']
                input_data = json.loads((folder/f'{name}-tokens.json').read_text())
                ids = input_data['ids']
                count = number + rows[0]['args']['steps']
                if len(ids)!=1 or len(ids[0])!=count or number!=input_data['context_tokens']:
                    raise ValueError(f'Wrong token count for {name}')
                encoded = array('q',ids[0])
                if sys.byteorder != 'little':
                    encoded.byteswap()
                header = str(('torch.int64',[1,count])).encode()
                sha = hashlib.sha256(header+encoded.tobytes()).hexdigest()
                if sha != row['source_tensor_hashes']['/ids'] or sha != input_data['ids_sha256']:
                    raise ValueError(f'Token hash mismatch for {name}')
                datasets[name] = dict(n=number,token_sha256=sha,prefix_sha256=prefixes[name]['sha256'])
        for name in {r['workload'] for r in rows if r['event']=='trajectory'}:
            expected = {}
            measured = [r for r in rows if r['event']=='trajectory' and r['workload']==name]
            for row in measured:
                key = row['config']['name']
                sha = row['logits_sha256']
                if expected.setdefault(key,sha) != sha:
                    raise ValueError(f'Logits drift for {name}/{key}')
            saved = torch.load(folder/f'{name}-t6-logits.pt', weights_only=True, mmap=True)
            if {key:tensor_hash(t) for key,t in saved.items()} != expected:
                raise ValueError(f'Saved logits for {name} disagree with the raw timing records')
            datasets[name].update(paths=len(expected),formal_trajectories=len(measured),
                                  formal_steps=sum(len(r['samples']) for r in measured))
    if not datasets or set(datasets)!=set(prefixes):
        raise ValueError('Incomplete input coverage')
    return dict(status='passed',datasets=datasets,verifier_torch=torch.__version__)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    a=parser.parse_args()
    print(json.dumps(verify(a.folder),indent=2))
