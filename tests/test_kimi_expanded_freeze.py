import json
from pathlib import Path
import tempfile
import time
import unittest
from analysis.kimi_expanded_freeze import freeze, audit, sha


class FreezeTest(unittest.TestCase):
    def test_rejects_early_holdout_and_training_tamper(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            training = root/'training.jsonl'
            training.write_text(json.dumps(dict(event='started',args=dict(dataset='train'))) + '\n' +
                                json.dumps(dict(event='complete', time=time.time()-10)) + '\n')
            predictor = root/'predictor.json'
            predictor.write_text(json.dumps(dict(training=[dict(path=str(training), sha256=sha(training))],
                                                source_sha256={}, validation_plan={'steps':32})))
            seal = freeze({'decode':predictor})
            manifest = root/'freeze.json'
            manifest.write_text(json.dumps(seal))
            run = root/'holdout'
            run.mkdir()
            def write(start):
                (run/'measure.jsonl').write_text(json.dumps(dict(event='started',args=dict(dataset='holdout'),
                    predictor_sha256=sha(predictor), time=start)) + '\n' +
                    json.dumps(dict(event='complete', time=start+1)) + '\n')
            write(seal['frozen_at']+1)
            self.assertEqual(audit(manifest,[run])['status'], 'passed')
            write(seal['frozen_at']-1)
            with self.assertRaises(AssertionError):audit(manifest,[run])
            write(seal['frozen_at']+1)
            training.write_text(training.read_text()+'\n')
            with self.assertRaises(AssertionError):audit(manifest,[run])


if __name__ == '__main__':unittest.main()
