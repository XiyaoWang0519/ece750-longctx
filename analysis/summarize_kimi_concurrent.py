"""Summarize fixed independent gates and measured choices; does not fit a model."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics


def summarize(root):
    gate_path=root/'validation-v3.json'
    gate=json.loads(gate_path.read_text())
    raw_path=root/'validation-r1/validate.jsonl'
    assert hashlib.sha256(raw_path.read_bytes()).hexdigest()==gate['input_sha256']
    rows=[json.loads(line) for line in raw_path.read_text().splitlines()]
    groups=defaultdict(list)
    for row in gate['summaries']:groups[(row['workload'],row['fraction'])].append(row)
    comparisons=[]
    for (workload,fraction),group in sorted(groups.items()):
        lookup={(r['share'],r['execution']):r for r in group}
        best_serial=min((r for r in group if r['execution']=='serial'),key=lambda r:r['measured_p50'])
        best_concurrent=min((r for r in group if r['execution']=='concurrent'),key=lambda r:r['measured_p50'])
        best_mixed=min((r for r in group if r['execution']=='concurrent' and 0<r['share']<1),key=lambda r:r['measured_p50'])
        base=lookup[(0.,'serial')];cpu=lookup[(1.,'serial')]
        choices={k:dict(variant=v['variant'],p50_ms=v['measured_p50'],p95_ms=v['measured_p95'])
                 for k,v in [('gpu0_serial',base),('cpu1_serial',cpu),('best_serial',best_serial),
                             ('best_concurrent',best_concurrent),('best_mixed_concurrent',best_mixed)]}
        comparisons.append(dict(workload=workload,fraction=fraction,choices=choices,
                                gpu0_over_best_concurrent=base['measured_p50']/best_concurrent['measured_p50'],
                                best_serial_over_best_concurrent=best_serial['measured_p50']/best_concurrent['measured_p50'],
                                best_endpoint_over_best_mixed=min(base['measured_p50'],cpu['measured_p50'])/best_mixed['measured_p50']))
    repeat_spreads=[]
    for row in gate['summaries']:
        medians=[statistics.median(s['ms'] for s in r['samples']) for r in rows
                 if r['event']=='trajectory' and r['workload']==row['workload'] and r['variant']==row['variant']]
        assert len(medians)==6
        repeat_spreads.append(dict(workload=row['workload'],variant=row['variant'],p50s=medians,
                                   relative_range=max(medians)/min(medians)-1))
    return dict(status=gate['status'],validation_sha256=hashlib.sha256(gate_path.read_bytes()).hexdigest(),
                paths=len(gate['summaries']),passed_paths=sum(r['pass_'] for r in gate['summaries']),
                decisions=len(gate['ranking']),passed_decisions=sum(r['pass_'] for r in gate['ranking']),
                exact_best_decisions=sum(r['chosen']==r['best'] for r in gate['ranking']),
                max_errors={key:gate[key] for key in ('max_p50_error','max_p95_error','max_total_error','max_regret')},
                min_step_pass_fraction=min(r['step_pass_fraction'] for r in gate['summaries']),
                comparison=comparisons,repeat_spreads=repeat_spreads,
                note='Descriptive comparison on the held-out matrix; GPU0 uses the same split algorithm, not the default absorbed/selected kernel.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=summarize(a.root)
    with a.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
