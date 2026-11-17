import os
import copy
import threading
import unittest
from unittest.mock import patch

import torch

from tests.test_kimi_split import SplitTests
from kvoffload.kimi_split import SplitCPUWorker, split_decode
from kvoffload.kimi_capacity import KimiCapacityOffload
from transformers.cache_utils import DynamicCache


class ConcurrentSplitTests(unittest.TestCase):
    setUp = SplitTests.setUp
    fixture = SplitTests.fixture

    @torch.inference_mode()
    def test_adapter_advances_real_cache_and_closes_worker(self):
        ids=torch.randint(3,self.model.config.vocab_size,(1,31))
        adapter=KimiCapacityOffload(self.model,31,query_tile=5,key_tile=7,
                                    decode_backend='split',decode_key_tile=3,split_cpu_share=.375)
        try:
            cache=DynamicCache(config=self.model.config)
            self.model(ids[:,:28],past_key_values=cache,use_cache=True,
                       position_ids=torch.arange(28)[None],
                       attention_mask={'full_attention':None,'linear_attention':None})
            saved=copy.deepcopy(cache);outputs=[]
            for execution in ('serial','concurrent'):
                adapter.split_execution=execution;cache=copy.deepcopy(saved)
                for store in adapter.stores.values():store.length=28
                logits=[]
                for i in range(28,31):
                    logits.append(self.model(ids[:,i:i+1],past_key_values=cache,use_cache=True,
                        position_ids=torch.tensor([[i]]),
                        attention_mask={'full_attention':None,'linear_attention':None}).logits)
                outputs.append(torch.cat(logits,1))
                self.assertEqual(adapter.length,31)
            torch.testing.assert_close(*outputs,atol=0,rtol=0)
            self.assertIsNotNone(adapter.split_worker)
        finally:adapter.close()
        self.assertIsNone(adapter.split_worker)

    @torch.inference_mode()
    def test_worker_matches_serial_and_runs_on_distinct_thread(self):
        module, store, query = self.fixture()
        for device in ['cpu'] + (['cuda'] if os.environ.get('KIMI_TEST_CUDA') == '1' else []):
            module = module.to(device); query = query.to(device)
            worker = SplitCPUWorker(threads=1)
            try:
                self.assertNotEqual(worker.thread_id, threading.get_native_id())
                self.assertFalse(worker.submit(torch.is_grad_enabled).result())
                for positions in (torch.arange(29), torch.tensor([0, 1, 6, 8, 9, 28])):
                    for share in (0., .125, .375, .625, .875, 1.):
                        expected = split_decode(module, query, store, 3, share,
                                                selected_positions=positions)
                        actual = split_decode(module, query, store, 3, share,
                                              selected_positions=positions, cpu_worker=worker)
                        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            finally:
                worker.close()

    @torch.inference_mode()
    def test_gpu_failure_drains_worker_before_return(self):
        module, store, query = self.fixture()
        worker = SplitCPUWorker(threads=1)
        finished = threading.Event()
        def fake(q, *args):
            if threading.get_native_id() == worker.thread_id:
                finished.set()
                return torch.zeros_like(q), torch.zeros(q.shape[:-1])
            raise RuntimeError('simulated device failure')
        try:
            with patch('kvoffload.kimi_split._partition_partial', side_effect=fake):
                with self.assertRaisesRegex(RuntimeError, 'device failure'):
                    split_decode(module, query, store, 3, .5, cpu_worker=worker)
            self.assertTrue(finished.is_set())
        finally:
            worker.close()


if __name__ == '__main__':
    unittest.main()
