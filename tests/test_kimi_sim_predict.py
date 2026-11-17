import unittest
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from analysis.kimi_sim_predict import fit_positive, predict, block_geometry, evaluate


class PredictorTests(unittest.TestCase):
    def test_positive_linear_cost_on_unseen_length(self):
        points=[dict(x=[1,0,0,0,n,0,n,0,n],p50=2+n,samples=[2+n]*6,dataset='train',n=n)
                for n in (4,16)]
        model=fit_positive(points)
        self.assertTrue(all(v>=0 for v in model['coefficients']))
        prediction,_=predict(model,dict(x=[1,0,0,0,8,0,8,0,8],n=8))
        self.assertAlmostEqual(prediction,10,places=3)
        with self.assertRaises(ValueError):predict(model,dict(n=128,x=points[0]['x']))

    def test_cannot_fit_holdout(self):
        with self.assertRaises(AssertionError):
            fit_positive([dict(dataset='holdout')])

    def test_counterfactual_partition_merges_adjacent_blocks_and_clips_tail(self):
        g=block_geometry([0,1,3],15,.5,block=4,tile=4)
        self.assertEqual(g,dict(selected=11,mixed=1,cpu_tokens=5,cpu_runs=1,cpu_tiles=2,
                                gpu_tokens=6,gpu_runs=2,gpu_tiles=2))

    def test_interpolation_boundaries_and_no_extrapolation(self):
        model=dict(fit='selected_token_interpolation',points=[dict(tokens=8192,p50=1.,p95=1.2),
            dict(tokens=8193,p50=1.4,p95=1.6),dict(tokens=10240,p50=1.8,p95=2.)])
        self.assertEqual(predict(model,dict(selected_tokens=8193)),(1.4,1.6))
        self.assertEqual(predict(model,dict(selected_tokens=8192)),(1.,1.2))
        with self.assertRaises(ValueError):predict(model,dict(selected_tokens=10241))

    def test_component_ranking_does_not_pool_different_selection_fractions(self):
        rows=[dict(event='started',args={})];models={}
        for fraction,n,costs in [(.1,10,[1.,.95,.9]),(1.,100,[10.,11.,20.])]:
            samples={};geometries={}
            for share,cost in zip((0.,.25,1.),costs):
                variant=f'packed_serial/{share}'
                samples[variant]=[dict(ms=cost)]*6
                geometries[str(share)]=block_geometry(list(range(n)),n,share,block=1)
                models[f'{variant}/f{fraction}']=dict(fit='selected_token_interpolation',points=[dict(tokens=n,p50=cost,p95=cost)])
            rows.append(dict(event='case',artifact=f'f{fraction}.pt',workload='hold',dataset='holdout',
                             n=100,fraction=fraction,samples=samples,geometries=geometries))
        rows.append(dict(event='complete'))
        frozen=dict(kind='replay',models=models,thresholds=dict(p50=.1,p95=.2,step_median=.15,
                     step_pass_fraction=.9,regret=.05,total_p50=.1))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'run.jsonl';path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            model=Path(d)/'model.json';model.write_text(json.dumps(frozen))
            result=evaluate(SimpleNamespace(input=path,predictor=model,baseline_geometry=False))
        self.assertEqual(result['status'],'passed_scoped_validation')
        self.assertEqual(len(result['summaries']),6)
        self.assertEqual(len(result['ranking']),2)
        self.assertEqual({r['chosen'] for r in result['ranking']},{'packed_serial/0.0','packed_serial/1.0'})

if __name__=='__main__':unittest.main()
