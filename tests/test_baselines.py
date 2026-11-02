import sys, copy, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from transformers import Qwen3_5ForCausalLM
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from kvoffload.baselines import offload_full_attention, offloaded_cache, set_decode_mode, STATS, full_attention_layers
from cpu_gdn import force_cpu_gdn
force_cpu_gdn()
torch.manual_seed(0)
cfg = Qwen3_5TextConfig(vocab_size=500, hidden_size=128, intermediate_size=256, num_hidden_layers=8,
    num_attention_heads=8, num_key_value_heads=2, head_dim=32, linear_num_key_heads=2, linear_num_value_heads=4,
    linear_key_head_dim=32, linear_value_head_dim=32)
cfg._attn_implementation = "sdpa"
print(cfg.layer_types)
model = Qwen3_5ForCausalLM(cfg).eval()
ids = torch.randint(0, 500, (1, 300))
@torch.inference_mode()
def run(mode, offload_prefill=False):
    cache = offloaded_cache(model) if offload_prefill else None
    for s in range(0, 300, 128):
        out = model(input_ids=ids[:, s:s+128], past_key_values=cache, use_cache=True); cache = out.past_key_values
    if offload_prefill: set_decode_mode(model, cache, mode)
    elif mode != "b1": print(mode, "offloaded layers", offload_full_attention(model, cache, mode))
    nxt = out.logits[:, -1:].argmax(-1); logits=[]
    for _ in range(6):
        out = model(input_ids=nxt, past_key_values=cache, use_cache=True); logits.append(out.logits[0,-1]); nxt = out.logits[:, -1:].argmax(-1)
    for m in model.modules(): 
        if hasattr(m, "_cpu_attn"): m._cpu_attn=False
    return torch.stack(logits)
r1=run("b1"); r2=run("b2"); r3=run("b3")
assert (r1-r2).abs().max() < 1e-4 and (r1-r3).abs().max() < 1e-4, "B2/B3 differ from B1"
p2=run("b2", offload_prefill=True); p3=run("b3", offload_prefill=True)
assert (r1-p2).abs().max() < 1e-4 and (r1-p3).abs().max() < 1e-4, "offloaded prefill differs from B1"
print("offloaded prefill: b2 maxdiff", (r1-p2).abs().max().item(), "b3 maxdiff", (r1-p3).abs().max().item())
print("b2 maxdiff", (r1-r2).abs().max().item(), "b3 maxdiff", (r1-r3).abs().max().item(), dict(STATS))

# blockwise prefill attention (used for long offloaded prefills) equals sdpa with repeated KV + causal mask
import kvoffload.baselines as B
q = torch.randn(1, 8, 70, 32); k = torch.randn(1, 2, 300, 32); v = torch.randn(1, 2, 300, 32)
mask = torch.ones(70, 300, dtype=torch.bool).tril(300 - 70)
ref = torch.nn.functional.scaled_dot_product_attention(q, k.repeat_interleave(4, 1), v.repeat_interleave(4, 1),
                                                       attn_mask=mask).transpose(1, 2)
got = B.blockwise_prefill_attention(q, k, v, 32 ** -0.5, block=64)
assert (ref - got).abs().max() < 1e-4, (ref - got).abs().max()
B.BLOCKWISE_MIN_KEYS = 100
pb = run("b2", offload_prefill=True)
B.BLOCKWISE_MIN_KEYS = None
assert (r1 - pb).abs().max() < 1e-4, "blockwise prefill differs from B1"
print("blockwise prefill maxdiff", (ref - got).abs().max().item(), "model", (r1 - pb).abs().max().item())
