import json
from pathlib import Path
import tempfile
import unittest
from analysis import kimi_expanded_simulator as sim


class ExpandedSimulatorTests(unittest.TestCase):
    def test_frozen_holdout_gate_completeness_and_no_target_timing_leak(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            def config(share):
                return dict(name=f'share{share}',backend='split',fraction=1.,share=share,
                            execution='serial',prefetch=False,key_tile=4096)
            def data(name,lengths,shares,dataset,seal=None):
                folder=root/name;folder.mkdir()
                for filename in sim.KERNELS:
                    p=folder/filename;p.parent.mkdir(exist_ok=True);p.write_text('# fixture\n')
                (folder/'bench').mkdir();(folder/'bench/kimi_expanded_measure.py').write_text('# fixture\n')
                (folder/'gpu-before.txt').write_text('GPU UUID: fixture\nProduct Name: fixture\n')
                (folder/'cpu.txt').write_text('Model name: fixture\n')
                rows=[dict(event='started',args=dict(threads=4,dataset=dataset,steps=2,repeats=6),torch_version='fixture',cuda='fixture',
                           parallel_info='four',predictor_sha256=seal)]
                for n in lengths:
                    workload=f'w{n}'
                    selections=[dict(step=step,layer=layer,blocks=list(range(n//128))) for step in range(2) for layer in range(7)]
                    rows.append(dict(event='baseline_trace',workload=workload,n=n,fraction=1.,selections=selections))
                    for share in shares:
                        value=80+n/8192+20*share
                        for repeat in range(6):
                            xs=[dict(ms=value),dict(ms=value)]
                            rows.append(dict(event='trajectory',workload=workload,n=n,config=config(share),repeat=repeat,
                                             samples=xs,total_ms=2*value))
                rows.append(dict(event='complete'));path=folder/'data.jsonl'
                path.write_text('\n'.join(json.dumps(r) for r in rows)+'\n');return path
            train=data('train',[4096,16384,65536],[0.,.5,1.],'train')
            plan=root/'plan.json';plan.write_text(json.dumps(dict(workloads={'w32768':32768},configs_by_threads={'4':[config(.25),config(.75)]},steps=2,repeats=6)))
            frozen=sim.fit([train],plan);predictor=root/'predictor.json';predictor.write_text(json.dumps(frozen))
            hold=data('hold',[32768],[.25,.75],'holdout',sim.sha(predictor))
            gate=sim.evaluate([hold],predictor);self.assertEqual(gate['status'],'passed')
            gatepath=root/'gate.json';gatepath.write_text(json.dumps(gate))
            a=sim.simulate(hold,predictor,[config(.25),config(.75)],[4],gatepath)
            self.assertEqual(a,sim.simulate(hold,predictor,validation=gatepath))
            rows=[json.loads(x) for x in hold.read_text().splitlines()]
            baseline=[r for r in rows if r['event']!='trajectory']
            hold.write_text('\n'.join(json.dumps(r) for r in baseline)+'\n')
            b=sim.simulate(hold,predictor,[config(.25),config(.75)],[4],gatepath)
            self.assertEqual(a,b)
            self.assertTrue(a['recommendations_enabled'])
            incomplete=[r for r in rows if r['event']!='trajectory' or r['config']['share']==.25]
            hold.write_text('\n'.join(json.dumps(r) for r in incomplete)+'\n')
            with self.assertRaisesRegex(AssertionError,'incomplete'):sim.evaluate([hold],predictor)
