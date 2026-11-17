"""Export measured summary rows; holdout stays reserved, no simulator fitting."""
import argparse,csv,json
from pathlib import Path


def export(root,output):
    audit=json.loads((root/'audit.json').read_text())
    repeat={(json.dumps(r['config'],sort_keys=True),r['variant']):r['relative_difference'] for r in audit['cross_process_comparisons']}
    fields=['source','event','operation','history','selected_tokens','run_count','block','fraction','threads','cache','affinity','n','p50_ms','p95_ms','min_ms','max_ms','use']
    paths=[root/'run-r1'/f'{n}.jsonl' for n in ['base-a','base-b','holdout','resident']]+[root/n/'resident.jsonl' for n in ['resident-repeat','resident-repeat-v2']]
    with output.open('x',newline='') as f:
        writer=csv.DictWriter(f,fields);writer.writeheader()
        for path in paths:
            for r in map(json.loads,path.read_text().splitlines()):
                if r['event'] not in ('case','components'):continue
                cfg=r['config']
                for op,summary in r['summaries'].items():
                    use='measured_only'
                    if path.stem=='holdout':use='reserved_holdout_do_not_fit'
                    elif path.stem in ('base-a','base-b') and r['event']=='case':
                        use='repeat_p50_within10pct' if repeat[(json.dumps(cfg,sort_keys=True),op)]<=.1 else 'repeat_p50_unstable'
                    writer.writerow(dict(source=str(path.relative_to(root)),event=r['event'],operation=op,**cfg,
                                         selected_tokens=r['geometry']['selected_tokens'],run_count=r['geometry']['run_count'],**summary,use=use))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();export(a.root,a.output)
