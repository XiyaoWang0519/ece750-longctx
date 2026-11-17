"""Seal candidates before independent measurements and audit that chronology."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.kimi_expanded_simulator import sha
from analysis.kimi_sim_predict import read


def freeze(predictors):
    entries = {}
    finished = []
    for kind, path in predictors.items():
        model = json.loads(path.read_text())
        for item in model['training']:
            source = Path(item['path'])
            assert sha(source) == item['sha256'], source
            rows = read(source)
            assert rows[0]['args']['dataset'] == 'train'
            assert rows[-1]['event'] == 'complete', source
            finished.append(rows[-1]['time'])
        for source, digest in model['source_sha256'].items():
            assert sha(Path(source)) == digest, source
        entries[kind] = dict(path=str(path.resolve()), sha256=sha(path),
                             validation_plan=model['validation_plan'],
                             training=model['training'])
    now = time.time()
    assert finished and max(finished) < now
    return dict(frozen_at=now, latest_training_finished=max(finished), predictors=entries)


def audit(manifest, runs):
    seal = json.loads(manifest.read_text())
    results = []
    seen = set()
    for folder in runs:
        kind = 'decode' if (folder/'measure.jsonl').exists() else 'prefill'
        entry = seal['predictors'][kind]
        predictor = Path(entry['path'])
        assert sha(predictor) == entry['sha256'], predictor
        model = json.loads(predictor.read_text())
        assert model['validation_plan'] == entry['validation_plan']
        assert model['training'] == entry['training']
        for item in entry['training']:
            assert sha(Path(item['path'])) == item['sha256']
        path = folder/('measure.jsonl' if kind == 'decode' else 'prefill.jsonl')
        rows = read(path)
        assert rows[-1]['event'] == 'complete'
        start = rows[0]
        assert start['args']['dataset'] == 'holdout'
        assert start['predictor_sha256'] == entry['sha256']
        assert seal['latest_training_finished'] < seal['frozen_at'] < start['time']
        assert str(path.resolve()) not in seen, 'duplicate independent run'
        seen.add(str(path.resolve()))
        results.append(dict(path=str(path), sha256=sha(path), kind=kind,
                            started=start['time'], finished=rows[-1]['time']))
    assert results and {r['kind'] for r in results} == set(seal['predictors'])
    return dict(status='passed', freeze_sha256=sha(manifest), runs=results,
                scope='freeze chronology and immutable training/predictors; accuracy and raw integrity gated separately')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['freeze', 'audit'])
    p.add_argument('--decode', type=Path)
    p.add_argument('--prefill', type=Path)
    p.add_argument('--manifest', type=Path)
    p.add_argument('--runs', type=Path, nargs='+')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.action == 'freeze':
        assert a.decode and a.prefill
        result = freeze(dict(decode=a.decode, prefill=a.prefill))
    else:
        assert a.manifest and a.runs
        result = audit(a.manifest, a.runs)
    with a.output.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
