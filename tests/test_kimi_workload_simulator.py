import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from analysis.kimi_workload_simulator import (
    LAYERS, Operation, RequestPlan, TrainingModels, chrome_trace, digest,
    prefill_chunks, replay, simulate,
)


def op(ms, phase='decode'):
    return Operation(phase, ms, ms*2, {})


class SchedulingTests(unittest.TestCase):
    def test_fifo_arrivals_ties_idle_and_conservation(self):
        plans = [RequestPlan('b', 5, (op(4),), {}),
                 RequestPlan('a', 0, (op(2, 'prefill'), op(1, 'index_upload'), op(7)), {}),
                 RequestPlan('c', 5, (op(3),), {}),
                 RequestPlan('d', 30, (op(2),), {})]
        out = replay(plans)
        self.assertEqual([r['id'] for r in out['requests']], ['a', 'b', 'c', 'd'])
        self.assertEqual([r['queue_wait_ms'] for r in out['requests']], [0, 5, 9, 0])
        self.assertEqual(out['summary']['busy_ms'], 19)
        self.assertEqual(out['summary']['idle_ms'], 13)
        self.assertEqual(out['summary']['elapsed_ms'], 32)
        self.assertEqual(out['requests'][0]['time_to_first_decode_completion_ms'], 10)
        self.assertTrue(all(a['end_ms'] <= b['start_ms'] for a, b in zip(out['events'], out['events'][1:])))
        self.assertEqual(chrome_trace(out)['traceEvents'][0]['dur'], 2000)
        # Marginal p95 is never summed into a purported request percentile.
        self.assertNotIn('p95_ms', out['requests'][0])

    def test_invalid_costs_and_requests(self):
        for ms in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError): op(ms)
        with self.assertRaises(ValueError): replay([])
        p = RequestPlan('same', 0, (op(1),), {})
        with self.assertRaises(ValueError): replay([p, p])
        with self.assertRaises(ValueError): replay([RequestPlan('bad', -1, (op(1),), {})])

    def test_prefill_partition(self):
        for n in (32, 64, 511, 512, 513, 1025, 4096, 1048544):
            chunks = prefill_chunks(n, 512)
            self.assertEqual(sum(chunks), n)
            self.assertTrue(all(32 <= q <= 512 for q in chunks))
        self.assertEqual(prefill_chunks(513, 512), [481, 32])
        with self.assertRaises(ValueError): prefill_chunks(33, 32)
        with self.assertRaises(ValueError): prefill_chunks(512, 513)


class TrainingBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = dict(name='split', backend='split', fraction=1., share=.5,
                           execution='concurrent', prefetch=True, key_tile=4096)
        self.rows = [dict(event='started', args=dict(dataset='train', threads=4, steps=2)),
                     dict(event='baseline_trace', workload='train64', n=64, fraction=1.,
                          selections=[dict(step=s, layer=l, blocks=[0]) for s in range(2) for l in sorted(LAYERS)]),
                     dict(event='trajectory', workload='train64', config=self.config,
                          samples=[dict(ms=9999)], total_ms=9999), dict(event='complete')]
        self.prefill_rows = [dict(event='started', args=dict(dataset='train')),
                            dict(event='index_upload_sample', workload='train64', n=64,
                                 capacity=512, payload_bytes=4096, timing=dict(ms=9999)), dict(event='complete')]
        (self.root/'source.py').write_text('# synthetic fixture\n')
        provenance = dict(source_sha256={'source.py': digest((self.root/'source.py').read_bytes())},
                          hardware={'GPU UUID': 'fixture'}, kernel_sha256={'kernel': 'fixture'})
        def model(cost, width):
            return dict(kind='geometry', minimum_history=0, maximum_history=4096,
                        p50=[cost]+[0]*(width-1), p95=[cost*2]+[0]*(width-1))
        self.decode = dict(provenance, models={'4/split/1.0/concurrent/True/4096': model(10, 17)})
        self.prefill = dict(provenance, models={'reference': model(2, 11)}, index_upload_model=model(3, 2))
        self.seal()
        self.scenario = dict(schema_version=1, scheduler='fifo', requests=[
            dict(id='a', arrival_ms=0, decode=dict(trace='decode.jsonl', workload='train64', config_name='split', steps=2),
                 initialization=dict(mode='prefill', backend='reference', capacity=512,
                                     upload=dict(trace='prefill.jsonl', workload='train64'))),
            dict(id='b', arrival_ms=1, decode=dict(trace='decode.jsonl', workload='train64', config_name='split', steps=1),
                 initialization=dict(mode='prepared_prefix'))])

    def seal(self):
        for name, rows, model in [('decode', self.rows, self.decode), ('prefill', self.prefill_rows, self.prefill)]:
            path = self.root/f'{name}.jsonl'
            path.write_text('\n'.join(json.dumps(r) for r in rows)+'\n')
            model['training'] = [dict(path=path.name, sha256=digest(path.read_bytes()))]
            (self.root/f'{name}.json').write_text(json.dumps(model))
        self.bundle = dict(schema_version=1, **{name: dict(path=f'{name}.json',
            sha256=digest((self.root/f'{name}.json').read_bytes())) for name in ('decode', 'prefill')})

    def run_sim(self, scenario=None):
        return simulate(self.bundle, scenario or self.scenario, self.root)

    def test_composition_and_no_timing_leak(self):
        a = self.run_sim()
        self.assertEqual(a['requests'][0]['service_ms'], 25)
        self.assertEqual(a['requests'][1]['queue_wait_ms'], 24)
        self.assertEqual(a['summary']['elapsed_ms'], 35)
        self.assertFalse(a['recommendations_enabled'])
        self.rows[2]['samples'] = [{'ms': -1e99}]
        self.rows[2]['total_ms'] = 'unusable measurement'
        self.prefill_rows[1]['timing'] = {'ms': 'must not read'}
        self.seal()
        b = self.run_sim()
        self.assertEqual(a['events'], b['events'])
        self.assertEqual(a['summary'], b['summary'])

    def test_unregistered_path_rejected_before_open(self):
        models = TrainingModels(self.bundle, self.root)
        with patch.object(Path, 'read_bytes', side_effect=AssertionError('must not read')):
            with self.assertRaisesRegex(ValueError, 'registered'):
                models.training_rows('independent/measure.jsonl', 'decode')

    def test_holdout_even_if_registered_rejected(self):
        self.rows[0]['args']['dataset'] = 'holdout'
        self.seal()
        with self.assertRaisesRegex(ValueError, 'train dataset'): self.run_sim()

    def test_mixed_dataset_rejected(self):
        self.rows[1]['dataset'] = 'holdout'
        self.seal()
        with self.assertRaisesRegex(ValueError, 'Mixed'): self.run_sim()

    def test_model_source_and_input_tamper(self):
        for name in ('decode.json', 'source.py', 'decode.jsonl'):
            path = self.root/name
            original = path.read_bytes()
            path.write_bytes(original+b' ')
            with self.assertRaises(ValueError): self.run_sim()
            path.write_bytes(original)

    def test_duplicate_layers_missing_steps_and_overrun(self):
        original = copy.deepcopy(self.rows)
        self.rows[1]['selections'][1]['layer'] = self.rows[1]['selections'][0]['layer']
        self.seal()
        with self.assertRaisesRegex(ValueError, 'distinct'): self.run_sim()
        self.rows = copy.deepcopy(original)
        self.rows[1]['selections'] = self.rows[1]['selections'][:7]
        self.seal()
        with self.assertRaisesRegex(ValueError, 'Incomplete'): self.run_sim()
        self.rows = original
        self.seal()
        self.scenario['requests'][0]['decode']['steps'] = 3
        with self.assertRaisesRegex(ValueError, 'captured'): self.run_sim()

    def test_unknown_policy_config_and_capacity(self):
        s = copy.deepcopy(self.scenario);s['scheduler'] = 'round_robin'
        with self.assertRaises(ValueError): self.run_sim(s)
        s = copy.deepcopy(self.scenario);s['requests'][0]['decode']['config_name'] = 'invented'
        with self.assertRaises(ValueError): self.run_sim(s)
        s = copy.deepcopy(self.scenario);s['requests'][0]['initialization']['capacity'] = 4096
        with self.assertRaisesRegex(ValueError, 'Upload'): self.run_sim(s)
        s = copy.deepcopy(self.scenario);s['requests'][0]['arrival_ms'] = float('nan')
        with self.assertRaises(ValueError): self.run_sim(s)
        s = copy.deepcopy(self.scenario);s['requests'][0]['decode']['trace'] = '../outside.jsonl'
        with self.assertRaisesRegex(ValueError, 'inside repository'): self.run_sim(s)


if __name__ == '__main__':
    unittest.main()
