"""Summarize the fixed-input local probes and independent full-model factorial."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

PAIRS=[('lse_lse','max_lse'),('lse_lse','lse_max'),('max_lse','max_max'),('lse_max','max_max')]

def summarize(root,with_tensors=False):
    events=[json.loads(x) for x in (root/'events.jsonl').read_text().splitlines()]
    assert events[-1]['event']=='experiment_complete'
    quality={r['backend']:r for r in events if r['event']=='quality'}
    probes=[r for r in events if r['event']=='fixed_input_probe']
    assert len(quality)==6 and len(probes)==35
    assert len({(r['layer'],r['start']) for r in probes})==35
    comparisons={r['backend']:r for r in events if r['event']=='comparison'}
    result={'status':'COMPLETE','quality':quality,'comparisons_to_reference':comparisons,
            'probes':probes,'probe_count':len(probes),'local_maxima':{},
            'all_answers_correct':all(r['correct'] for r in quality.values()),
            'all_normal_stops':all(not r['hit_output_limit'] for r in quality.values()),
            'scope':'One 15011-token case; 35 fixed-input layer/chunk probes; six independent prefills. Not a quality acceptance or speed benchmark.'}
    for a,b in PAIRS:
        name=a+' -> '+b
        result['local_maxima'][name]={dtype:{metric:max(r['comparisons'][name][dtype][metric] for r in probes)
          for metric in ('relative_l2','max_abs','changed_fraction')} for dtype in ('fp32','bf16')}
    long_probes=[r for r in probes if r['start']>=4096]
    result['local_long_prefix_maxima']={}
    for a,b in PAIRS:
        name=a+' -> '+b
        result['local_long_prefix_maxima'][name]={dtype:{metric:max(r['comparisons'][name][dtype][metric] for r in long_probes)
          for metric in ('relative_l2','max_abs','changed_fraction')} for dtype in ('fp32','bf16')}
    if with_tensors:
        import torch
        from bench.kimi_prefill_drift import compare_logits
        vectors={name:torch.load(root/(name+'-logits.pt'),weights_only=True) for name in quality}
        result['full_model_factorial_pairs']={a+' -> '+b:compare_logits(vectors[a],vectors[b]) for a,b in PAIRS}
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--with-tensors',action='store_true')
    a=p.parse_args();a.output.write_text(json.dumps(summarize(a.run,a.with_tensors),indent=2)+'\n')
