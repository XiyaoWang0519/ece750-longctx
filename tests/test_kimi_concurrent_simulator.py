import unittest
import json
from pathlib import Path
import tempfile

import analysis.kimi_concurrent_simulator as simulator
from analysis.kimi_concurrent_simulator import fit_model,prediction,points


class ConcurrentPredictorTests(unittest.TestCase):
    def test_profiler_process_cannot_be_accepted_as_clean_training(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'calibrate.jsonl'
            path.write_text('\n'.join(json.dumps(r) for r in [
                dict(event='started',torch_version='test',cuda='test',wait_policy='PASSIVE',
                     parallel_info='four threads',affinity={'1':[0,1,2,3]},
                     args={'mode':'calibrate'}),dict(event='complete')]))
            with self.assertRaisesRegex(AssertionError,'profiler process'):
                simulator.fit(path)

    def test_unseen_share_and_length_interpolate_and_outside_rejects(self):
        pp=[]
        for n in (4096,16384):
            for share in (0.,.5,1.):
                value=80+n/4096+20*share
                pp.append(dict(n=n,share=share,dataset='train',samples=[value,value]))
        model=fit_model(pp,'surface')
        target=dict(n=8192,share=.375,fraction=1.)
        self.assertEqual(prediction(model,target),(89.5,89.5))
        for bad in (dict(target,n=32768),dict(target,share=1.1),dict(target,fraction=.5)):
            with self.assertRaises(ValueError):prediction(model,bad)
        with self.assertRaises(AssertionError):fit_model([dict(pp[0],dataset='holdout')],'surface')

    def test_counterfactual_geometry_never_reads_target_blocks(self):
        base=dict(event='diagnostic',workload='w',variant='1.0/0.0/serial',n=4096,dataset='train',
                  selections=[dict(step=0,layer=i,blocks=[0,4,32]) for i in range(7)])
        # Target uses deliberately incompatible selections, which must not
        # supply the prediction features for the counterfactual share.
        target=dict(base,variant='1.0/0.375/concurrent',selections=[])
        trajectory=dict(event='trajectory',workload='w',variant=target['variant'],samples=[dict(ms=90)])
        p=points([base,target,trajectory])[0]
        self.assertGreater(p['x'][4],0)
        target['selections']=[dict(step=0,blocks=[99999])]
        self.assertEqual(points([base,target,trajectory])[0]['x'],p['x'])

    def test_simulation_ignores_candidate_measurements_and_gates_choices(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'trace.jsonl';model_path=root/'predictor.json'
            for name in simulator.KERNELS:
                p=root/name;p.parent.mkdir(exist_ok=True);p.write_text('fixture')
            (root/'gpu-before.txt').write_text('GPU UUID : fixture-uuid\nProduct Name : fixture-gpu\n')
            (root/'cpu.txt').write_text('Model name: fixture-cpu\n')
            rows=[dict(event='started',torch_version='test',cuda='test',wait_policy='PASSIVE',
                       args={'mode':'validate','profile_after_workload':False},
                       parallel_info='four threads',affinity={'1':[0,1,2,3]}),
                  dict(event='diagnostic',workload='w',variant='1.0/0.0/serial',n=4096,
                       selections=[dict(step=0,layer=i,blocks=[0,4,32]) for i in range(7)]),
                  dict(event='trajectory',workload='w',variant='1.0/0.375/concurrent',samples=[dict(ms=999999)]),
                  dict(event='complete')]
            source.write_text('\n'.join(json.dumps(r) for r in rows))
            surface=fit_model([dict(n=n,share=s,dataset='train',samples=[90+s*10])
                               for n in (4096,16384) for s in (0.,1.)],'surface')
            frozen=dict(models={'1.0/serial':surface,'1.0/concurrent':surface},
                        simulator_source_sha256=simulator.digest(Path(simulator.__file__)),
                        kernel_sha256=simulator.fingerprint(source),hardware=simulator.hardware_signature(source),
                        runtime=simulator.context(rows))
            model_path.write_text(json.dumps(frozen))
            first=simulator.simulate(source,model_path,[.375])
            rows[2]['samples'][0]['ms']=.001
            source.write_text('\n'.join(json.dumps(r) for r in rows))
            self.assertEqual(first,simulator.simulate(source,model_path,[.375]))
            self.assertFalse(first['recommendations_enabled']);self.assertEqual(first['chosen'],[])


if __name__=='__main__':unittest.main()
