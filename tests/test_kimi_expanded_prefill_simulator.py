import json
from pathlib import Path
import tempfile
import unittest
from analysis import kimi_expanded_prefill_simulator as sim
from analysis.kimi_expanded_simulator import KERNELS


class PrefillSimulatorTests(unittest.TestCase):
    def test_upload_cache_transition_predicts_unseen_payload(self):
        def cost(payload):return 1+payload/1e8+max(0,payload-64*2**20)/5e6
        points=[sim.upload_point(n,n,n*1024,[cost(n*1024)]*6)
                for n in (4096,32768,65536,131072,262144,524288)]
        model,cv=sim.fit_upload(points)
        self.assertEqual(model['payload_hinge_bytes'],64*2**20)
        p=sim.upload_point(98304,98304,98304*1024)
        actual=sim.predict_upload(model,p)
        self.assertLess(abs(actual[0]/cost(p['payload_bytes'])-1),.01)
        self.assertLess(cv['max_normalized_error'],.01)

    def test_independent_prefill_and_upload_gate_rejects_missing_stage(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            def data(name,lengths,queries,dataset,seal=None):
                folder=root/name;folder.mkdir()
                for filename in KERNELS:
                    p=folder/filename;p.parent.mkdir(exist_ok=True);p.write_text('# fixture\n')
                (folder/'bench').mkdir();(folder/'bench/kimi_expanded_prefill.py').write_text('# fixture\n')
                (folder/'gpu-before.txt').write_text('GPU UUID: fixture\nProduct Name: fixture\n')
                (folder/'cpu.txt').write_text('Model name: fixture\n')
                rows=[dict(event='started',args=dict(dataset=dataset),torch_version='fixture',cuda='fixture',
                           parallel_info='four',predictor_sha256=seal)]
                for n in lengths:
                    for q in queries:
                        for backend in ('reference','flash_tiled'):
                            value=(20+100*n/1048576+q/16)*(1 if backend=='reference' else .8)
                            for repeat in range(6):
                                rows.append(dict(event='prefill_sample',workload=f'w{n}',n=n,query_tokens=q,
                                                 backend=backend,capacity=n+max(queries),repeat=repeat,timing=dict(ms=value)))
                    payload=(n+max(queries))*2048
                    for repeat in range(6):
                        rows.append(dict(event='index_upload_sample',workload=f'w{n}',n=n,capacity=n+max(queries),
                                         payload_bytes=payload,repeat=repeat,timing=dict(ms=1+payload/1e8)))
                rows.append(dict(event='complete'));path=folder/'data.jsonl'
                path.write_text('\n'.join(json.dumps(r) for r in rows)+'\n');return path
            train=data('train',[4096,32768,262144],[32,128,256,512],'train')
            plan=root/'plan.json';plan.write_text(json.dumps(dict(repeats=6,
                cases=[['w65536',65536,q,b] for q in (96,384) for b in ('reference','flash_tiled')],
                capacity_by_workload={'w65536':65920},index_upload_cases=[['w65536',65536,65920]])))
            frozen=sim.fit([train],plan);predictor=root/'predictor.json';predictor.write_text(json.dumps(frozen))
            hold=data('hold',[65536],[96,384],'holdout',sim.sha(predictor))
            self.assertEqual(sim.evaluate([hold],predictor)['status'],'passed')
            rows=[json.loads(x) for x in hold.read_text().splitlines()]
            hold.write_text('\n'.join(json.dumps(r) for r in rows if r['event']!='index_upload_sample')+'\n')
            with self.assertRaisesRegex(AssertionError,'index upload'):sim.evaluate([hold],predictor)
