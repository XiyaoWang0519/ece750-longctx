"""Check the 512-token retry against the frozen 256-token run."""
import argparse,json,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
rs=[json.loads(x) for x in (a.run/'events.jsonl').read_text().splitlines()]
old=[json.loads(x) for x in (a.prior/'events.jsonl').read_text().splitlines()]
assert rs[-1]['event'] in ('experiment_complete','validation_stopped')
q=[r for r in rs if r['event']=='quality'];assert len(q)==2
protocol=json.loads((a.run/'protocol.json').read_text());assert protocol['max_new_tokens']==512
assert rs[0]['protocol_sha256']==hashlib.sha256((a.run/'protocol.json').read_bytes()).hexdigest()
result={'terminal':rs[-1], 'backends':{}, 'original_256_gate_unchanged':True}
for row in q:
 prior=next(r for r in old if r['event']=='quality' and r['case_id']==row['case_id'] and r['backend']==row['backend'])
 assert row['prompt_sha256']==prior['prompt_sha256']
 same_logits=row['teacher_logit_sha256']==prior['teacher_logit_sha256']
 same_prefix=row['generated_ids'][:len(prior['generated_ids'])]==prior['generated_ids']
 result['backends'][row['backend']]={'quality':row,'teacher_logits_identical_to_prior':same_logits,'prior_generation_is_exact_prefix':same_prefix,'prior_tokens':prior['generated_tokens'],'prior_capped':prior['hit_output_limit']}
a.output.write_text(json.dumps(result,indent=2)+'\n')
