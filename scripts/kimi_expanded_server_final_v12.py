"""Final CPU gates, original frozen predictors and thresholds, relocated evidence paths."""
import json,sys,hashlib,os
from pathlib import Path
root=Path(sys.argv[1]);control=Path(sys.argv[2]);workspace=control/'workspace';os.chdir(workspace);sys.path.insert(0,str(workspace))
from analysis.kimi_expanded_simulator import evaluate as decode,sha
from analysis.kimi_expanded_prefill_simulator import evaluate as prefill
from analysis.kimi_sim_predict import read
seal=json.loads((control/'independent-freeze-v5.json').read_text());historical=json.loads((control/'historical-audited.json').read_text());plan=json.loads((control/'plan.json').read_text());progress=json.loads((control/'progress.json').read_text())
assert set(progress['completed'])=={j['name'] for j in plan['jobs']}
runs=[]
for r in historical:
 folder=workspace/r['folder'];assert sha(folder/'measure.jsonl')==r['data_sha256'];runs.append(folder)
for name in progress['completed']:
 folder=root/name;report=json.loads((control/(name+'-audit.json')).read_text());assert report['status']=='passed';r=report['runs'][0]
 file=folder/('measure.jsonl' if (folder/'measure.jsonl').exists() else 'prefill.jsonl');assert sha(file)==r['data_sha256'];runs.append(folder)
assert len(runs)==len(set(runs))
for kind,entry in seal['predictors'].items():
 predictor=root/Path(entry['path']).name;assert sha(predictor)==entry['sha256'];model=json.loads(predictor.read_text());assert model['training']==entry['training'] and model['validation_plan']==entry['validation_plan']
 for item in entry['training']:assert sha(workspace/item['path'])==item['sha256']
 for name,h in model['source_sha256'].items():assert sha(workspace/name)==h
for folder in runs:
 kind='decode' if (folder/'measure.jsonl').exists() else 'prefill';file=folder/('measure.jsonl' if kind=='decode' else 'prefill.jsonl');rows=read(file);assert rows[-1]['event']=='complete';assert rows[0]['predictor_sha256']==seal['predictors'][kind]['sha256'];assert seal['latest_training_finished']<seal['frozen_at']<rows[0]['time']
reports={}
for kind,fn,filename in [('decode',decode,'measure.jsonl'),('prefill',prefill,'prefill.jsonl')]:
 result=fn([d/filename for d in runs if (d/filename).exists()],root/Path(seal['predictors'][kind]['path']).name)
 with (control/('final-'+kind+'-acceptance.json')).open('x') as f:json.dump(result,f,indent=2)
 reports[kind]=result['status']
with (control/'final-freeze-audit.json').open('x') as f:json.dump(dict(status='passed',freeze_sha256=sha(control/'independent-freeze-v5.json'),runs=[str(x) for x in runs],relocation='predictor basenames under root; relative training paths under workspace; original seal unmodified'),f,indent=2)
with (control/'final-summary.json').open('x') as f:json.dump(dict(reports=reports,all_passed=all(v=='passed' for v in reports.values()),scope='Frozen measured matrix only; failed gates preserved, no holdout tuning',cleanup_pending=True),f,indent=2)
