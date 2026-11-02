import json
from pathlib import Path
import tempfile
import unittest
from analysis.summarize_kimi_selective import summarize


class GateTests(unittest.TestCase):
    def fixture(self):
        rows=[{'event':'started','args':{'confirm_1m':False,'repeats':3,'samples':12}},
              {'event':'loaded','stop_ids':[7]}]
        for n in (32768,131072):
            for mode in ('teacher_forced','greedy'):
                for rep in range(3):
                    for policy in ('full','block50','block25','block10'):
                        speed=1.2 if policy=='block25' else 1.
                        rows.append({'event':'performance','context_budget':n,'mode':mode,'repeat':rep,
                                     'policy':policy,'prefix_sha256':'same','tokens_per_second':speed*10,
                                     'latency_ms':{'mean':100/speed},'index_bytes':123,
                                     'traffic':{'kv_h2d_bytes':25 if policy=='block25' else 100,'full_kv_h2d_bytes':100}})
            for task in ('needle','two_hop'):
                for sample in range(12):
                    for policy in ('full','block50','block25','block10'):
                        rows.append({'event':'quality','context_budget':n,'task':task,'sample':sample,'policy':policy,
                                     'prompt_sha256':f'{n}/{task}/{sample}','selector_uses_answer':False,'full_scan_oracle':False,
                                     'generated_ids':[3],'generated_tokens':1,'stop_id':7,'correct':True,
                                     'strict_answer_only':True,'hit_output_limit':False})
        return rows+[{'event':'experiment_complete'}]

    def evaluate(self,rows):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp);(run/'events.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
            (run/'status').write_text('COMPLETE\n')
            return summarize(run)['conditional_1m_gate']

    def test_success_requires_repeated_speed_payload_and_paired_quality(self):
        self.assertEqual(self.evaluate(self.fixture())['winner'],'block25')
        rows=self.fixture()
        next(x for x in rows if x['event']=='quality' and x['policy']=='block25')['correct']=False
        self.assertFalse(self.evaluate(rows)['pass'])

    def test_missing_cell_or_bad_stop_cannot_pass(self):
        rows=self.fixture();rows.pop(2)
        self.assertFalse(self.evaluate(rows)['pass'])
        rows=self.fixture()
        next(x for x in rows if x['event']=='quality' and x['policy']=='block25')['stop_id']=None
        self.assertFalse(self.evaluate(rows)['pass'])


if __name__=='__main__':unittest.main()
