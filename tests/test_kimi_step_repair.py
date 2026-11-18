import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from analysis.kimi_workload_simulator import ROOT, TrainingModels

PROTOCOL = ROOT / 'results/kimi-step-repair-v2'
spec = importlib.util.spec_from_file_location('step_costs', PROTOCOL / 'step_costs.py')
costs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(costs)


class WholeStepRepairTests(unittest.TestCase):
    def test_freeze_simulate_and_score_separate_inputs(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp, patch.object(costs, 'BASE', Path(tmp)):
            root = Path(tmp)
            for part in costs.PARTS:
                shutil.copy(PROTOCOL / f'{part}.json', root)
            self.create_runs(root, 'train', None)
            model = costs.freeze()
            path = root / 'candidate.json'
            path.write_text(json.dumps(model))
            bundle = json.loads((ROOT / 'examples/kimi-workload/models-v1.json').read_text())
            bundle['whole_step_profile'] = dict(path=str(path.relative_to(ROOT)), sha256=costs.sha(path))
            sim = TrainingModels(bundle)
            for key, row in model['paths'].items():
                threads, name = key.split('/', 1)
                ops, _, _ = sim.decode_operations(dict(config_name=name, full_history_tokens=1048544,
                                                         threads=int(threads), steps=32))
                self.assertEqual([op.p50_ms for op in ops], row['p50_ms'])
            self.create_runs(root, 'holdout', costs.sha(path))
            self.assertTrue(costs.score()['scoped_pass'])
            holdout = root / 'holdout-a' / 'a1.jsonl'
            original = holdout.read_text()
            holdout.write_text(original.replace('"ms": 130', '"ms": 330'))
            with self.assertRaises(ValueError):
                costs.score()  # Totals and raw measurements no longer agree.
            holdout.write_text(original)
            # A duplicated complete run must never count twice.
            with holdout.open('a') as handle:
                handle.write(original)
            with self.assertRaises(ValueError):
                costs.score()

    @staticmethod
    def create_runs(root, dataset, seal):
        for part in costs.PARTS:
            directory = root / f'{dataset}-{part[0]}'
            directory.mkdir(exist_ok=True)
            if part == 'a1':
                capture = [dict(event='input', corpus_sha256=costs.HOLD_TEXT if dataset == 'holdout' else 'train',
                                token_sha256=dataset, total_tokens=costs.PREFIX+32),
                           dict(event='captured', n=costs.PREFIX, sha256=dataset), dict(event='complete')]
                (directory / 'capture.jsonl').write_text('\n'.join(map(json.dumps, capture)))
            configs = root / f'{part}.json'
            rows = [dict(event='started', args=dict(dataset=dataset, threads=int(part[1]), steps=32, repeats=6),
                         predictor_sha256=seal, configs_sha256=costs.sha(configs))]
            for config in json.loads(configs.read_text()):
                fields = dict(n=costs.PREFIX, workload=f'{dataset}-{costs.PREFIX}', config=config)
                values = [130 if i == 29 else 100 for i in range(32)]
                for rep in range(6):
                    rows.append(dict(event='trajectory', **fields, repeat=rep, logits_sha256='abc',
                                     samples=[{'ms': v} for v in values], total_ms=sum(values)))
                if config['execution'] == 'concurrent' or config['prefetch']:
                    rows.append(dict(event='numeric_reference', **fields, comparison={'bit_equal': True}))
            rows.append(dict(event='complete'))
            (directory / f'{part}.jsonl').write_text('\n'.join(map(json.dumps, rows))+'\n')
