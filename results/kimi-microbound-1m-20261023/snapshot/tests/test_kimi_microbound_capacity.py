import unittest
import torch
from test_kimi_selective import SelectiveTests
from kvoffload.kimi_microbound import MicroBoundSelector
from kvoffload.kimi_microbound_capacity import CapacityMicroBoundSelector
from kvoffload.kimi_capacity import CpuLatents


class CapacityIndexTests(SelectiveTests):
    @torch.inference_mode()
    def test_prefill_partial_microblocks_and_promoted_selection_equal_original(self):
        m=self.m;c=torch.randn(1,1,39,m.kv_lora_rank);s=torch.randn(1,1,39,m.qk_rope_head_dim)
        store=CpuLatents(40,m.kv_lora_rank,m.qk_rope_head_dim,c.dtype)
        old=MicroBoundSelector(40,block_size=4,micro_size=2,fraction=.3,sink_blocks=1,recent_blocks=1)
        new=CapacityMicroBoundSelector(40,block_size=4,micro_size=2,fraction=.3,sink_blocks=1,recent_blocks=1)
        for a,z in ((0,1),(1,7),(7,24),(24,37)):
            store.append(c[:,:,a:z],s[:,:,a:z]);old.observe(m,store,c[:,:,a:z],s[:,:,a:z],a);new.observe(m,store,c[:,:,a:z],s[:,:,a:z],a)
        for k in ('lo','hi'):torch.testing.assert_close(new.cpu_states[m.layer_idx][k],old.micro.states[m.layer_idx][k],rtol=0,atol=0)
        new.promote('cpu');q=torch.randn(1,m.num_heads,1,m.qk_head_dim)
        self.assertEqual(old.select_blocks(m,q,store),new.select_blocks(m,q,store))
        store.append(c[:,:,37:39],s[:,:,37:39]);new.observe(m,store,c[:,:,37:39],s[:,:,37:39],37)
        new.restore_device_index();store.length=37
        self.assertEqual(old.select_blocks(m,q,store),new.select_blocks(m,q,store))
        new.reset_cpu_prefix(24);store.length=24
        store.append(c[:,:,24:37],s[:,:,24:37]);new.observe(m,store,c[:,:,24:37],s[:,:,24:37],24)
        new.promote('cpu')
        self.assertEqual(old.select_blocks(m,q,store),new.select_blocks(m,q,store))
        self.assertFalse(new.states)  # no coarse allocation
