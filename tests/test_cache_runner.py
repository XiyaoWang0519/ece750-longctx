"""Resource contention must never be accepted as a formal speed/accuracy result."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

root=Path(__file__).resolve().parent.parent
spec=importlib.util.spec_from_file_location('cache_runner',root/'scripts/stage2_cache_compare.py')
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)


class AdmissionTests(unittest.TestCase):
    def test_foreign_context_defers(self):
        with patch.object(runner.subprocess,'run',return_value=SimpleNamespace(stdout='12345\n')), patch.object(runner,'state') as state:
            with self.assertRaises(runner.ResourceBusy):runner.require_idle_gpu()
            state.assert_called_once_with('WAITING_FOR_GPU')

    def test_busy_precheck_does_not_launch(self):
        with tempfile.TemporaryDirectory() as d, patch.object(runner,'ROOT',Path(d)), patch.object(runner,'require_idle_gpu',side_effect=runner.ResourceBusy()), patch.object(runner.subprocess,'run') as run:
            # Test cwd-local logs inside temporary storage, without touching run results.
            import os
            previous=os.getcwd();os.chdir(d)
            try:
                with self.assertRaises(runner.ResourceBusy):runner.invoke('probe',['bench/run_decode.py'])
            finally:os.chdir(previous)
            run.assert_not_called()

    def test_oom_with_foreign_context_is_requeued(self):
        with tempfile.TemporaryDirectory() as d, patch.object(runner,'require_idle_gpu',side_effect=[None,runner.ResourceBusy()]), patch.object(runner.subprocess,'run',return_value=SimpleNamespace(returncode=1,args=['cuda-test'])):
            import os
            previous=os.getcwd();os.chdir(d)
            try:
                with self.assertRaises(runner.ResourceBusy):runner.invoke('probe',['tests/test_retrieval_cuda.py'])
            finally:os.chdir(previous)

    def test_true_failure_stays_failure(self):
        with tempfile.TemporaryDirectory() as d, patch.object(runner,'require_idle_gpu'), patch.object(runner.subprocess,'run',return_value=SimpleNamespace(returncode=1,args=['cuda-test'])):
            import os
            previous=os.getcwd();os.chdir(d)
            try:
                with self.assertRaises(runner.subprocess.CalledProcessError):runner.invoke('probe',['tests/test_retrieval_cuda.py'])
            finally:os.chdir(previous)


if __name__=='__main__':unittest.main()
