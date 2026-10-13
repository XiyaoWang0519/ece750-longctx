"""Do the fused GDN kernels (flash-linear-attention, causal-conv1d) run on this GPU (Turing, sm_75)?

Runs prefill + a few decode steps of a small random Qwen3.5 on the GPU and reports which GDN functions
fell back to the reference PyTorch implementation (Transformers logs a warning for each fallback).
The real speed effect shows up in run_decode.py: compare B1 against the proposal's Table II, which was
measured with the reference implementation.

    python bench/check_gdn.py
"""
import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.common import write_result  # noqa: E402


class Grab(logging.Handler):
    def __init__(self):
        super().__init__()
        self.msgs = []

    def emit(self, record):
        self.msgs.append(record.getMessage())


def main():
    from transformers import Qwen3_5ForCausalLM
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    grab = Grab()
    logging.getLogger("transformers").addHandler(grab)

    res = {}
    for mod in ("fla", "causal_conv1d"):
        try:
            __import__(mod)
            res[f"import_{mod}"] = "ok"
        except Exception as e:  # noqa: BLE001
            res[f"import_{mod}"] = f"{type(e).__name__}: {e}"[:200]

    cfg = Qwen3_5TextConfig(vocab_size=1000, hidden_size=512, intermediate_size=1024, num_hidden_layers=4,
                            num_attention_heads=8, num_key_value_heads=2, head_dim=64)
    model = Qwen3_5ForCausalLM(cfg).to("cuda", torch.float16).eval()
    ids = torch.randint(0, 1000, (1, 4096), device="cuda")
    try:
        with torch.inference_mode():
            out = model(input_ids=ids, use_cache=True)
            nxt = out.logits[:, -1:].argmax(-1)
            for _ in range(4):
                out = model(input_ids=nxt, past_key_values=out.past_key_values, use_cache=True)
                nxt = out.logits[:, -1:].argmax(-1)
        torch.cuda.synchronize()
        res["forward"] = "ok"
    except Exception as e:  # noqa: BLE001
        res["forward"] = f"{type(e).__name__}: {e}"[:300]

    fallbacks = sorted({m.split("`")[1] for m in grab.msgs if "falling back" in m and "`" in m})
    res["fallback_to_reference"] = fallbacks
    res["fused_gdn"] = res["forward"] == "ok" and not fallbacks
    write_result({"bench": "gdn_kernel", "gpu_cc": ".".join(map(str, torch.cuda.get_device_capability())), **res})


if __name__ == "__main__":
    main()
