import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from scripts import kimi_expanded_staged_queue, kimi_expanded_holdout_queue


class ResumeQueueTests(unittest.TestCase):
    def test_jump_host_applies_to_both_status_and_archive_transport(self):
        for queue in (kimi_expanded_staged_queue,kimi_expanded_holdout_queue):
            with patch.object(queue,'SSH',list(queue.SSH)),patch.object(queue,'SCP',list(queue.SCP)):
                target=queue.SSH[-1]
                queue.configure_transport('campus.example')
                self.assertEqual(queue.SSH[-3:],['-J','campus.example',target])
                self.assertEqual(queue.SCP,['scp',*queue.SSH[1:-1]])
                with self.assertRaisesRegex(AssertionError,'already configured'):
                    queue.configure_transport('other.example')

    def test_lost_status_response_is_retried_before_artifact_io(self):
        for queue in (kimi_expanded_staged_queue,kimi_expanded_holdout_queue):
            with self.subTest(coordinator=queue.__name__):self.check_resume(queue)

    def check_resume(self,queue):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            manifest=root/'resume.json'
            manifest.write_text(json.dumps(dict(
                resume_existing_job='existing',previous_coordinator_confirmed_exited=True,
                resume_from_manifest='old.json',jobs=[dict(name='existing')])) )
            statuses=iter([subprocess.CalledProcessError(255,['ssh']), 'QUEUED', 'RUNNING', 'COMPLETE'])
            seen=[]
            def remote(code,*args,**kwargs):
                if 'status' in code and 'QUEUED' in code:
                    result=next(statuses);seen.append('status')
                    if isinstance(result,Exception):raise result
                    return result
                if "glob(" in code:
                    namespace='hold' if queue is kimi_expanded_holdout_queue else 'train'
                    self.assertIn(f"glob('{namespace}-*.pt')",code)
                    self.assertIn("'hold-artifacts'" if namespace=='hold' else "'artifacts'",code)
                    seen.append('inventory')
                    raise RuntimeError('stop before artifact IO')
                seen.append('lock')
                return ''
            args=SimpleNamespace(remote_root='/remote',local_root=root,manifest=manifest)
            with patch.object(queue,'remote',side_effect=remote),patch.object(queue.time,'sleep') as sleeps,patch.object(queue.subprocess,'check_output') as submit:
                with self.assertRaisesRegex(RuntimeError,'stop before artifact IO'):queue.run(args)
                submit.assert_not_called()
                self.assertEqual([call.args[0] for call in sleeps.call_args_list],[1800,1800,30])
            self.assertEqual(seen,['lock','status','status','status','status','inventory','lock'])
            events=[json.loads(x)['event'] for x in (root/'resume-events.jsonl').read_text().splitlines()]
            self.assertEqual(events,['started','adopted_existing_job','status_connection_retry','job_state','job_state','job_state'])


if __name__=='__main__':unittest.main()
