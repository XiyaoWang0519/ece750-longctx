"""Export the validated concurrent-path contract and every held-out decision."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def export(root,predictor_name='predictor-v1.json',validation_name='validation-v1.json',trace_run='validation-r1'):
    predictor=root/predictor_name;validation=root/validation_name
    model=json.loads(predictor.read_text());gate=json.loads(validation.read_text());audit=json.loads((root/'audit.json').read_text())
    assert gate['predictor_sha256']==hashlib.sha256(predictor.read_bytes()).hexdigest()
    complete=all(r['status']=='COMPLETE' for r in audit['sources'])
    overlap=all(r['overlapping_layers']>0 if r['execution']=='concurrent' else r['overlapping_layers']==0
                for r in audit['overlap'])
    ready=gate['status']=='passed_independent_validation' and complete and overlap
    raw=root/trace_run/'validate.jsonl'
    assert hashlib.sha256(raw.read_bytes()).hexdigest()==gate['input_sha256']
    rows=[json.loads(x) for x in raw.read_text().splitlines()]
    baseline=[rows[0],dict(event='derived_baseline_trace',source_sha256=gate['input_sha256'],
                          retained='only GPU0/serial diagnostic selection traces; no trajectory timings')]
    baseline.extend(r for r in rows if r['event']=='diagnostic' and r['variant'].endswith('/0.0/serial'))
    baseline.append(rows[-1])
    baseline_path=root/trace_run/'baseline-only.jsonl'
    with baseline_path.open('x') as f:
        for row in baseline:f.write(json.dumps(row)+'\n')
    contract=dict(schema_version=1,status='validated_resident_concurrent_fixed_share_simulator' if ready else 'not_accepted',
                  predictor=predictor_name,validation=validation_name,predictor_sha256=gate['predictor_sha256'],
                  accepted_training_sha256=model['training_sha256'],
                  additional_training_inputs=model.get('additional_training_inputs',[]),
                  domain=model['domain'],hardware=model['hardware'],runtime=model['runtime'],
                  kernel_sha256=model['kernel_sha256'],simulator_source_sha256=model['simulator_source_sha256'],
                  calibration=dict(prefixes=[4096,16384,32768,131072],shares=[0,.25,.5,.75,1],steps=16),
                  training_refinement=dict(fraction=1.,execution='concurrent',additional_shares=[.1,.2,.3,.4],
                                           baseline_repeat='full/share0/serial; fresh process'),
                  independent_validation=dict(prefixes=gate['fresh_lengths'],new_shares=gate['fresh_shares'],steps=32,
                      paths=len(gate['summaries']),max_p50_error=gate['max_p50_error'],max_p95_error=gate['max_p95_error'],
                      max_total_error=gate['max_total_error'],max_regret=gate['max_regret']),
                  eligibility=[dict(workload=r['workload'],fraction=r['fraction'],share=r['share'],execution=r['execution'],passed=r['pass_'])
                               for r in gate['summaries']],
                  input='GPU baseline per-layer selected blocks; candidate timing/selection/routes not consumed',
                  baseline_only_example=str(baseline_path.relative_to(root)),
                  timing='synchronized complete model forward; includes selection/current KV append/all layers; excludes restore/load/tokenization/argmax',
                  semantics='CPU share assigns selected MLA attention; weights and KDA stay on GPU',
                  execution='persistent CPU worker overlaps GPU partition inside each MLA layer, joined before merge/projection',
                  model_class='empirical measured-path surfaces/geometry; coefficients are not independently identified hardware stage costs',
                  excluded_timing_runs={'calibration-r1':'profiler invoked between workloads; later clean windows retain overhead'},
                  retained_unaccepted_candidates=['predictor-v1.json','predictor-v2.json'],
                  profiler_carryover_evidence='profiler-residue-summary.json',
                  exclusions=['1M or other lengths outside4K–128K','more than32 decode steps without further validation',
                              'other hardware/software/kernel/runtime/selector fractions','cross-layer prefetch or arbitrary DAGs',
                              'default absorbed/selected kernels instead of the measured split path',
                              'per-layer adaptive share','batching or serving queues','prefill or answer quality prediction'],
                  evidence=dict(audit='audit.json',protocol='docs/kimi-concurrent-protocol-20261104.md',
                                manifest='evidence.sha256',raw_tensors='artifacts plus per-run *-logits.pt',
                                actual_device_overlap_verified=overlap))
    with (root/'simulator-inputs.json').open('x') as f:json.dump(contract,f,indent=2);f.write('\n')
    for filename,rows in [('validation-table.csv',gate['summaries']),('decision-table.csv',gate['ranking'])]:
        with (root/filename).open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return contract


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    p.add_argument('--predictor',default='predictor-v1.json');p.add_argument('--validation',default='validation-v1.json')
    p.add_argument('--trace-run',default='validation-r1')
    a=p.parse_args();export(a.root,a.predictor,a.validation,a.trace_run)
