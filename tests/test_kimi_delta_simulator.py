import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from analysis import kimi_delta_simulator as d


def row(n=20,share=0.,prefetch=False,execution='serial',source='a',scale=1.):
    cost=100*scale*(1+share)*(.98 if prefetch else 1)*(.9 if execution=='concurrent' else 1)
    return dict(source=source,workload=f'train{n}',n=n,threads=4,steps=16,median=cost,repeats=[cost]*6,x=[1,n/4096,share]+[0]*14,
                config=dict(name=f'{share}/{prefetch}/{execution}',backend='split',fraction=1.,share=share,
                            execution=execution,prefetch=prefetch,key_tile=4096))


def fixture():
    return [row(n,s,p,e) for n in (10,20,30,40,50) for s in (0.,.5,1.) for p in (False,True) for e in ('serial','concurrent')]


class RelativeModelTests(unittest.TestCase):
    def test_within_capture_contrast_cancels_source_scale(self):
        rows=fixture(); other=copy.deepcopy(rows)
        for p in other:
            scale=13 if p['n']<=30 else .02
            p['median']*=scale;p['repeats']=[x*scale for x in p['repeats']]
        a=d.fit(rows);b=d.fit(other)
        for p in d.pairs(rows):
            self.assertAlmostEqual(d.predict(a,'delta_linear',p),d.predict(b,'delta_linear',p),places=10)

    def test_reverse_ratio_uses_changed_denominator(self):
        fit=d.fit(fixture());p=next(p for p in d.pairs(fixture()) if p['axis']=='prefetch')
        reverse=dict(p,a=p['b'],b=p['a'])
        self.assertAlmostEqual(d.predict(fit,'delta_linear',p),.02)
        self.assertAlmostEqual(d.predict(fit,'delta_linear',reverse),1-1/.98)

    def test_connected_share_contrasts_and_disconnected_rejection(self):
        rows=[row(20,s,source=source) for source,ss in [('a',(0.,.5)),('b',(.5,1.))] for s in ss]
        pair=dict(axis='share',a=row(20,0.),b=row(20,1.))
        self.assertAlmostEqual(d.predict(d.fit(rows),'delta_linear',pair),-1.)
        disconnected=[row(20,s,source=source) for source,ss in [('a',(0.,.25)),('b',(.75,1.))] for s in ss]
        self.assertIsNone(d.predict(d.fit(disconnected),'delta_linear',pair))

    def test_outside_support_and_multiple_changes_rejected(self):
        fit=d.fit(fixture());p=dict(axis='prefetch',a=row(9),b=row(9,prefetch=True))
        self.assertIsNone(d.predict(fit,'delta_linear',p))
        p=dict(axis='prefetch',a=row(20),b=row(20,share=.5,prefetch=True))
        with self.assertRaises(ValueError):d.predict(fit,'delta_linear',p)

    def test_whole_group_exclusion_and_no_outer_label_leak(self):
        rows=fixture()+[row(30,.5,source='duplicate_capture')]
        train=d.partition(rows,[('n',30)])
        self.assertFalse(any(p['n']==30 for p in train))
        self.assertFalse(any(p['config']['share']==.5 for p in d.partition(rows,[('share',.5)])))
        original=d.selection(rows,[('n',30)],{})
        changed=copy.deepcopy(rows)
        for p in changed:
            if p['n']==30:p['median']*=1e6
        self.assertEqual(original,d.selection(changed,[('n',30)],{}))

    def test_small_gain_abstains_when_empirical_band_overlaps_zero(self):
        fitted=d.fit(fixture());model=dict(schema_version=1,status='training_only_candidate_requires_new_independent_validation',
          surfaces=d.serializable(fitted),selection={a:dict(method='delta_linear',empirical_error_band=.03) for a in d.AXES})
        a=row()['config'];b=row(prefetch=True)['config'];a.pop('name');b.pop('name')
        result=d.compare(model,dict(n=20,threads=4,baseline=a,candidate=b))
        self.assertAlmostEqual(result['predicted_time_reduction'],.02)
        self.assertEqual(result['resolution'],'unresolved');self.assertFalse(result['recommendations_enabled'])

    def test_positive_empirical_direction_is_not_a_resolution_claim(self):
        model=dict(schema_version=1,status='training_only_candidate_requires_new_independent_validation',
          surfaces=d.serializable(d.fit(fixture())),selection={a:dict(method='delta_linear',empirical_error_band=.001) for a in d.AXES})
        a=row()['config'];b=row(prefetch=True)['config'];a.pop('name');b.pop('name')
        result=d.compare(model,dict(n=20,threads=4,baseline=a,candidate=b))
        self.assertEqual(result['empirical_direction'],'candidate_faster')
        self.assertEqual(result['resolution'],'unresolved')
        self.assertTrue(result['requires_new_independent_validation'])

    def test_joint_geometry_is_refitted_without_outer_targets(self):
        rows=fixture();changed=copy.deepcopy(rows)
        for p in changed:
            if p['n']==30:p['median']*=1000
        a=d.fit(d.partition(rows,[('n',30)]));b=d.fit(d.partition(changed,[('n',30)]))
        pair=next(p for p in d.pairs(rows) if p['axis']=='prefetch' and p['a']['n']==30)
        for method in ('joint_geometry_0','joint_geometry_1','joint_geometry_4'):
            self.assertAlmostEqual(d.predict(a,method,pair),d.predict(b,method,pair))

    def test_geometry_query_blocks_unregistered_trace_before_open(self):
        model=dict(training=[dict(path='allowed.jsonl',sha256='unused')])
        with patch.object(Path,'read_bytes',side_effect=AssertionError('must reject before open')):
            with self.assertRaisesRegex(ValueError,'registered'):
                d.query_features(model,dict(trace='independent.jsonl',workload='held'),Path('/private/tmp'))


class TrainingIsolationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)

    def write_model(self,dataset='train'):
        rows=[dict(event='started',args=dict(dataset=dataset,steps=16,repeats=1,threads=4)),
              dict(event='baseline_trace',workload='x',n=20,fraction=1.,selections=[dict(step=i,layer=j,blocks=[0]) for i in range(16) for j in range(7)]),
              dict(event='trajectory',workload='x',n=20,config=row()['config'],repeat=0,total_ms=16.,samples=[{'ms':1.}]*16),
              dict(event='complete')]
        data='\n'.join(json.dumps(r) for r in rows).encode();(self.root/'train.jsonl').write_bytes(data)
        model=dict(source_sha256={},training=[dict(path='train.jsonl',sha256=d.sha(data))])
        raw=json.dumps(model).encode();(self.root/'model.json').write_bytes(raw)
        return d.sha(raw)

    def test_only_registered_input_opened(self):
        seal=self.write_model();(self.root/'independent.jsonl').write_text('must never be read')
        original=Path.read_bytes;opened=[]
        def read(path):opened.append(path.name);return original(path)
        with patch.object(Path,'read_bytes',read):
            rows,_=d.load_training(self.root,'model.json',seal)
        self.assertEqual(len(rows),1);self.assertNotIn('independent.jsonl',opened)

    def test_holdout_and_hash_change_rejected(self):
        seal=self.write_model('holdout')
        with self.assertRaisesRegex(ValueError,'Independent'):d.load_training(self.root,'model.json',seal)
        seal=self.write_model();(self.root/'train.jsonl').write_text('altered')
        with self.assertRaisesRegex(ValueError,'Training SHA'):d.load_training(self.root,'model.json',seal)


if __name__=='__main__':unittest.main()
