import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--events',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();rs=[json.loads(x) for x in a.events.read_text().splitlines()]
assert rs[-1]['event'] in ('experiment_complete','validation_stopped')
s={'terminal':rs[-1],'stages':{}}
for length in [32768,131072]:
 q=[r for r in rs if r['event']=='quality' and r['context_budget']==length]
 pairs=[r for r in rs if r['event']=='pair_complete' and r['context_budget']==length]
 if not q: continue
 assert len(q)==24 and len(pairs)==12
 s['stages'][str(length)]={'pairs':len(pairs),'backends':{b:{'correct':sum(r['correct'] for r in q if r['backend']==b),'total':12} for b in ['reference','flash_tiled']},'gate_pass':all(r['gate_pass'] for r in pairs),'pairs_detail':pairs,'quality':q}
a.output.write_text(json.dumps(s,indent=2)+'\n')
