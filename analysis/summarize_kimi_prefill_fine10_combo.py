"""Validate and aggregate the 128K combined-path experiment."""
import argparse,hashlib,json,statistics
from pathlib import Path
from collections import Counter
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from accuracy.kimi_protocol import score_code

def summarize(root):
    rs=[json.loads(x) for x in (root/'events.jsonl').read_text().splitlines()]
    protocol=json.loads((root/'protocol.json').read_text())
    assert rs[-1]['event'] in ('experiment_complete','validation_stopped')
    assert rs[0]['protocol_sha256']==hashlib.sha256((root/'protocol.json').read_bytes()).hexdigest()
    for line in (root/'source.sha256').read_text().splitlines():
        digest,name=line.split('  ',1)
        assert hashlib.sha256((root/'snapshot'/name).read_bytes()).hexdigest()==digest
    q=[x for x in rs if x['event']=='quality'];pairs=[x for x in rs if x['event']=='pair_complete']
    assert len(q)==24 and len(pairs)==12
    assert len({(x['case_id'],x['backend']) for x in q})==24
    cases={c['id']:c for c in protocol['cases']}
    assert Counter(x['case_id'] for x in q)==Counter({c:2 for c in cases})
    for row in q:
        assert row['prompt_sha256']==cases[row['case_id']]['prompt_sha256']
        for k,v in score_code(row['prediction'],row['answer']).items():assert row[k]==v
        assert row['total_seconds']>=sum(row[k] for k in ('prefill_seconds','setup_seconds','decode_seconds'))
        if row['backend']=='flash_tiled':
            t=row['traffic'];assert row['decode_policy']=='fine10' and t['layer_decodes']==7*row['generated_tokens']
            assert 0<t['selected_tokens']<t['full_history_tokens'] and t['kv_h2d_bytes']>0
            assert row['prefill_counters']['flash_tiles']>0
    def stats(vals):return {'median':statistics.median(vals),'min':min(vals),'max':max(vals)}
    result={'terminal':rs[-1],'source_protocol_scoring_verified':True,'arms':{},
            'paired_total_speedup':stats([r['total_speedup'] for r in pairs]),
            'identical_generations':sum(r['generated_ids_identical'] for r in pairs)}
    for b in ('reference','flash_tiled'):
        rows=[r for r in q if r['backend']==b]
        arm={'correct':sum(r['correct'] for r in rows),'normal_stop':sum(not r['hit_output_limit'] for r in rows),
             'peak_allocated_gib':max(r['decode_memory']['peak_allocated_bytes'] for r in rows)/2**30,
             'peak_reserved_gib':max(r['decode_memory']['peak_reserved_bytes'] for r in rows)/2**30}
        for k in ('prefill_seconds','setup_seconds','decode_seconds','total_seconds','generated_tokens'):arm[k]=stats([r[k] for r in rows])
        if b=='flash_tiled':arm['kv_payload_fraction_of_same_history_full']=sum(r['traffic']['kv_h2d_bytes'] for r in rows)/sum(r['traffic']['full_kv_h2d_bytes'] for r in rows)
        result['arms'][b]=arm
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.write_text(json.dumps(summarize(a.run),indent=2)+'\n')
