"""Resumable packed/cache ablation; one subprocess per speed repeat or paired task evaluation.

Formal matrix: 12 configs x 3 speed repeats, 12 configs x 2 accuracy tasks x 25 samples.
Preflight writes separate files, and only a successful full 32K forward sets its passed marker.
"""
import argparse
import collections
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
RESULTS = ROOT / 'results' / 'results.jsonl'
MODEL = 'Qwen/Qwen3.5-2B'
SOURCE_HASH = None


def state(label):
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
    Path('results/stage2.status').write_text(f'{stamp} {label}\n')
    print(f'{stamp} {label}', flush=True)


def configs():
    out = [(m, []) for m in ('b1', 'b2', 'b3')]
    for budget in (.01, .05, .10):
        for name, storage, capacity in (('indexed', 'indexed', 0), ('packed', 'packed', 0), ('cached', 'packed', 2048)):
            out.append((f'{name}-{budget}', ['--method', 'cluster_centroid', '--budget', str(budget),
                        '--storage', storage, '--cache-tokens', str(capacity)]))
    return [(name, ['--method', name] if not args else args) for name, args in out]


class ResourceBusy(RuntimeError):
    """A different user's compute context appeared; defer without accepting measurements."""


def require_idle_gpu():
    result = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
                            capture_output=True, text=True, check=True, timeout=30)
    pids = [int(line.strip()) for line in result.stdout.splitlines() if line.strip().isdigit()]
    if pids:
        state('WAITING_FOR_GPU')
        raise ResourceBusy(f'GPU occupied by {len(pids)} compute process(es)')


def invoke(label, argv, result_file=RESULTS):
    log = Path('results/logs') / f'{label}.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, ECE750_RESULTS=str(result_file))
    cpu_only = argv[0] in ('tests/test_baselines.py', 'tests/test_retrieval.py', 'tests/test_packed_retrieval.py', 'tests/test_cache_runner.py')
    if cpu_only:
        env['CUDA_VISIBLE_DEVICES'] = ''
    else:
        require_idle_gpu()
    with log.open('w') as f:
        print('RUN', label, flush=True)
        result = subprocess.run([sys.executable, *argv], env=env, stdout=f, stderr=subprocess.STDOUT,
                                check=False, timeout=7200)
    # Child has exited. Any remaining compute context belongs to another workload.
    # A successful but contended attempt also stays outside accepted receipts.
    if not cpu_only:
        require_idle_gpu()
    if result.returncode:
        raise subprocess.CalledProcessError(result.returncode, result.args)


def read_rows(path=RESULTS):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def run_check(label, argv):
    path = ROOT / 'results' / f'{label}.jsonl'
    # A fresh probe per subprocess, isolated from formal records and old partial probes.
    if path.exists():
        path.unlink()
    invoke(label, argv, path)
    return read_rows(path)


def ensure_data():
    for task in ('niah_multikey', 'qa'):
        path = Path(f'accuracy/data/Qwen__Qwen3.5-2B/{task}_32768.jsonl')
        if not path.exists():
            invoke(f'generate-{task}', ['accuracy/ruler_lite.py', 'gen', '--model', MODEL,
                   '--lengths', '32768', '--tasks', task, '--n', '25'])
        samples = [json.loads(x) for x in path.read_text().splitlines()]
        assert len(samples) >= 25
        assert len({s['id'] for s in samples[:25]}) == 25


def preflight():
    state('GPU_PREFLIGHT')
    for script in ('tests/test_baselines.py', 'tests/test_retrieval.py', 'tests/test_packed_retrieval.py',
                   'tests/test_cache_runner.py', 'tests/test_retrieval_cuda.py'):
        invoke(Path(script).stem, [script], ROOT/'results/preflight-unused.jsonl')
    rows = run_check('preflight-gdn', ['bench/check_gdn.py'])
    assert rows[-1].get('fused_gdn'), rows[-1]
    ensure_data()
    # Run actual 2B/32K speed paths including immutable-host packing and persistent GPU cache.
    for name, storage, capacity in (('indexed','indexed',0),('packed','packed',0),('cached','packed',2048)):
        rows = run_check(f'preflight-speed-{name}', ['bench/run_decode.py', '--model', MODEL,
            '--context', '32768', '--decode', '4', '--method', 'cluster_centroid', '--budget', '.01',
            '--storage', storage, '--cache-tokens', str(capacity)])
        assert len(rows)==1 and rows[0].get('ms_per_token',0)>0 and not rows[0].get('oom')
        state('ACCURACY_PREFLIGHT')
        rows = run_check(f'preflight-accuracy-{name}', ['accuracy/ruler_lite.py','eval','--model',MODEL,
            '--lengths','32768','--tasks','niah_multikey','qa','--limit','1','--method','cluster_centroid',
            '--budget','.01','--storage',storage,'--cache-tokens',str(capacity)])
        assert len(rows)==2 and all(r['n']==1 for r in rows)
    Path('results/preflight.passed').write_text(datetime.datetime.now(datetime.timezone.utc).isoformat()+'\n')
    Path('results/preflight-source.sha256').write_text(SOURCE_HASH+'\n')
    state('PREFLIGHT_PASSED')


def formal_speed(name, args, rep):
    label=f'speed-{name}-r{rep}'
    stamp = Path('results/completed') / f'{label}.json'
    if stamp.exists():
        assert json.loads(stamp.read_text()).get('source_hash') == SOURCE_HASH, 'source changed; use a new run directory'
        return
    before=len(read_rows())
    invoke(label, ['bench/run_decode.py','--model',MODEL,'--context','32768',*args])
    rows=read_rows()[before:]
    assert len(rows)==1 and rows[0].get('ms_per_token',0)>0 and not rows[0].get('oom') and not rows[0].get('error')
    stamp.parent.mkdir(parents=True,exist_ok=True)
    stamp.write_text(json.dumps({'record':rows[0], 'result_row':before, 'source_hash':SOURCE_HASH})+'\n')
    Path('results/formal.started').write_text(datetime.datetime.now(datetime.timezone.utc).isoformat()+'\n')


def formal_accuracy(name,args):
    method_args = ['--method','dense'] if name=='b1' else args
    for task in ('niah_multikey','qa'):
        label=f'accuracy-{name}-{task}'
        stamp=Path('results/completed')/f'{label}.json'
        if stamp.exists():
            assert json.loads(stamp.read_text()).get('source_hash') == SOURCE_HASH, 'source changed; use a new run directory'
            continue
        before=len(read_rows())
        invoke(label, ['accuracy/ruler_lite.py','eval','--model',MODEL,'--lengths','32768',
                      '--tasks',task,'--limit','25',*method_args])
        rows=read_rows()[before:]
        assert len(rows)==1 and rows[0]['n']==25 and 0<=rows[0]['score']<=100
        stamp.parent.mkdir(parents=True,exist_ok=True)
        stamp.write_text(json.dumps({'record':rows[0], 'result_row':before, 'source_hash':SOURCE_HASH})+'\n')


def main():
    global SOURCE_HASH
    manifest=Path('source-manifest.json')
    if manifest.exists():
        for name,digest in json.loads(manifest.read_text()).items():
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest, f'source mismatch: {name}'
        SOURCE_HASH=hashlib.sha256(manifest.read_bytes()).hexdigest()
    else:
        raise RuntimeError('run requires an immutable source-manifest.json')
    Path('results').mkdir(exist_ok=True)
    # The launcher admits this process only on an idle GPU. The subprocesses run serially.
    if not Path('results/preflight.passed').exists():
        preflight()
    assert Path('results/preflight-source.sha256').read_text().strip()==SOURCE_HASH
    state('EVALUATING')
    for rep in range(1,4):
        for name,args in configs():
            formal_speed(name,args,rep)
    for name,args in configs():
        formal_accuracy(name,args)
    stamps=list(Path('results/completed').glob('*.json'))
    assert len(stamps)==60, len(stamps)
    committed=[json.loads(p.read_text())['record'] for p in stamps]
    assert sum(r['bench']=='decode' for r in committed)==36
    assert sum(r['bench']=='ruler' for r in committed)==24
    # results.jsonl is the append-only audit trail; completed/*.json defines accepted attempts.
    Path('results/accepted-results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in committed))
    state('COMPLETED')


if __name__=='__main__':
    try:
        main()
    except ResourceBusy as exc:
        print(f'RESOURCE_CONTENTION: {exc}', flush=True)
        sys.exit(75)
