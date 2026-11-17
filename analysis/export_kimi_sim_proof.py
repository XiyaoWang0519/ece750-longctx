"""Export explicit simulator eligibility and auditable validation tables."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def export(root):
    def load(name):return json.loads((root/name).read_text())
    long=load('model-long-validation-v2.json');short=load('model-short-regression-v2.json')
    components=load('replay-validation-isolated-v4-audited.json');audit=load('audit.json')
    assert long['status']==short['status']=='passed_scoped_validation'
    assert audit['numerics']['all_replays_bit_equal'] and audit['long_numerics']['all_replays_bit_equal']
    assert all(r['status']=='COMPLETE' for r in audit['sources'])
    contract=dict(schema_version=1,status='ready_for_scoped_performance_simulator',
        hardware='ece-nebula20: Threadripper PRO9945WX / RTX PRO6000 Blackwell Max-Q96GB',
        model_revision='Kimi Linear48B-A3B-Instruct e1df551a447157d4658b573f9a695d57658590e9',
        real_model=dict(predictor='model-predictor-joint-v2.json',backend='serial split adapter',
            prefix_tokens=[4096,131072],batch=1,decode_steps_validated=16,cpu_shares=[0.,.25,1.],selector_fractions=[.1,1.],
            calibration_prefixes=[4096,16384,32768,131072],blind_validation_prefixes=[65536],
            earlier_blind_and_joint_regression_prefixes=[8192,12288],
            input='per-step GPU-baseline selected block IDs for seven MLA layers; repartition for each CPU share',
            timing_scope='synchronized model forward including selector/KV append/all layers; reset/load/tokenization/argmax excluded',
            weights_resident=True,short_convolution='PyTorch reference fallback',
            cpu_affinity_allowed_cores=list(range(24)),
            semantics='CPU share concerns selected MLA attention only; model weights/KDA remain on GPU',
            gates=['model-long-validation-v2.json','model-short-regression-v2.json']),
        components=dict(predictor='replay-predictor-isolated-v4.json',eligibility=components['variant_gates'],
            complete_operation_gates=components['operation_gates'],
            runtime=dict(wait_policy='PASSIVE',order='blocked repeated path',main_cpu_cores=[0,1,2,3],
                         worker_cpu_cores=[6,7,8,9],cpu_compute_core_budget=8,intraop_threads_per_pool=4,
                         interop_threads=1,gil_interval_seconds=.005),
            full_history_range=[4097,16400],dtype='BF16 stored / FP32 MLA compute',heads=32,rank=512,shared_dim=64,
            cpu_shares=[0.,.25,1.],selector_fractions=[.1,1.],model_weights_resident=False,
            packed_scope='gather/transfers/attention/merge; excludes selection/query absorption/final value projection',
            adapter_scope='contiguous-run split including absorption/final projection; excludes selector/current append',
            calibrated_shapes_note='derived training prefixes cover tile boundaries/working-set bends; new tensors/process are held out',
            rejection_rule='reject any variant with pass_=false, missing interpolation bracket, or mismatched runtime/kernel/device/shape'),
        prohibitions=['do not use standalone component costs as additive resident-model costs without validation',
            'do not use controlled PASSIVE/blocked costs for default or arbitrary interleaved execution',
            'do not infer concurrent whole-model performance: integration remains serial',
            'no1M,other hardware/model/dtype,batching,prefill pipeline,per-layer adaptive policy or rare-tail extrapolation',
            'performance simulation does not predict answer quality,EOS,MoE routing or selected blocks'],
        retained_failures=['replay-validation-v1.json','replay-validation-isolated-v4-audited.json'],
        evidence=dict(audit='audit.json',protocol='docs/kimi-simulator-proof-protocol-20261103.md',
                      raw_tensor_directories=['artifacts','artifacts-long'],
                      manifest='evidence.sha256',clean_samples=sum(r['clean_samples'] for r in audit['coverage'])))
    contract['predictor_sha256']={name:hashlib.sha256((root/name).read_bytes()).hexdigest()
                                 for name in ('model-predictor-joint-v2.json','replay-predictor-isolated-v4.json')}
    with (root/'simulator-inputs.json').open('x') as f:json.dump(contract,f,indent=2);f.write('\n')
    rows=[]
    for run,data in [('long_blind',long),('short_regression',short)]:
        for r in data['summaries']:
            rows.append(dict(scope='resident_model',run=run,workload=r['workload'],variant=r['variant'],dataset=r['dataset'],
                measured_p50_ms=r['measured_p50'],predicted_p50_ms=r['predicted_p50'],p50_relative_error=r['p50_error'],
                measured_p95_ms=r['measured_p95'],predicted_p95_ms=r['predicted_p95'],p95_relative_error=r['p95_error']))
    for p in components['predictions']:
        if 'rejected' in p:continue
        rows.append(dict(scope='isolated_component',run='isolated_validation',workload=p['artifact'],variant=p['variant'],dataset=p['dataset'],
                measured_p50_ms=p['p50'],predicted_p50_ms=p['predicted_p50'],p50_relative_error=p['p50_error'],
                measured_p95_ms=p['p95'],predicted_p95_ms=p['predicted_p95'],p95_relative_error=p['p95_error']))
    with (root/'validation-table.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return contract

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();export(a.root)

if __name__=='__main__':main()
