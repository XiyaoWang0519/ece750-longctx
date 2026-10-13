import sys, copy, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from transformers import Qwen3_5ForCausalLM
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from kvoffload.baselines import offload_full_attention, STATS, full_attention_layers
torch.manual_seed(0)
cfg = Qwen3_5TextConfig(vocab_size=500, hidden_size=128, intermediate_size=256, num_hidden_layers=8,
    num_attention_heads=8, num_key_value_heads=2, head_dim=32, linear_num_key_heads=2, linear_num_value_heads=4,
    linear_key_head_dim=32, linear_value_head_dim=32)
cfg._attn_implementation = "sdpa"
print(cfg.layer_types)
model = Qwen3_5ForCausalLM(cfg).eval()
ids = torch.randint(0, 500, (1, 300))
@torch.inference_mode()
def run(mode):
    cache=None
    for s in range(0, 300, 128):
        out = model(input_ids=ids[:, s:s+128], past_key_values=cache, use_cache=True); cache = out.past_key_values
    if mode != "b1": print(mode, "offloaded layers", offload_full_attention(model, cache, mode))
    nxt = out.logits[:, -1:].argmax(-1); logits=[]
    for _ in range(6):
        out = model(input_ids=nxt, past_key_values=cache, use_cache=True); logits.append(out.logits[0,-1]); nxt = out.logits[:, -1:].argmax(-1)
    for m in model.modules(): 
        if hasattr(m, "_cpu_attn"): m._cpu_attn=False
    return torch.stack(logits)
r1=run("b1"); r2=run("b2"); r3=run("b3")
assert (r1-r2).abs().max() < 1e-4 and (r1-r3).abs().max() < 1e-4, "B2/B3 differ from B1"
print("b2 maxdiff", (r1-r2).abs().max().item(), "b3 maxdiff", (r1-r3).abs().max().item(), dict(STATS))
