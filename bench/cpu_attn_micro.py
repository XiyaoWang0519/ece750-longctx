"""CPU decode-attention microbenchmark (Stage 1 de-risk item, Jason's stream B).

Turns the estimated "CPU attention" column of the fallback research into a measurement: one
full-attention layer, batch 1, one query token, keys/values resident in CPU memory. Time includes
sending q to the CPU and the output back to the GPU when a GPU is present.

    python bench/cpu_attn_micro.py --threads 10                       # Qwen3.5-2B shape, retrieval budgets
    python bench/cpu_attn_micro.py --keys 32768 65536 131072          # full-context B3 per layer
    python bench/cpu_attn_micro.py --hq 16 --hkv 4 --tag 9b           # 9B shape (check config!)

Head counts: take them from the model config (num_attention_heads / num_key_value_heads / head_dim of
the full-attention layers). Defaults below are placeholders for 2B: 2 KV heads x 256 dim is from our
measurements; the query-head count must be checked.
"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.common import write_result  # noqa: E402
from kvoffload.cpu_attention import cpu_decode_attention, merge_partial  # noqa: E402


def time_once(q_dev, k, v, dev):
    if dev == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = cpu_decode_attention(q_dev, k, v)
    out = out.to(dev, torch.float16, non_blocking=(dev == "cuda"))
    if dev == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3


def check_correctness(hq, hkv, d):
    torch.manual_seed(0)
    q = torch.randn(hq, d)
    k, v = torch.randn(hkv, 1000, d), torch.randn(hkv, 1000, d)
    full = cpu_decode_attention(q, k, v)
    a, la = cpu_decode_attention(q, k[:, :400], v[:, :400], return_lse=True)
    b, lb = cpu_decode_attention(q, k[:, 400:], v[:, 400:], return_lse=True)
    merged, _ = merge_partial(a, la, b, lb)
    kr = k.repeat_interleave(hq // hkv, 0)
    vr = v.repeat_interleave(hq // hkv, 0)
    ref = torch.softmax((q[:, None] @ kr.transpose(1, 2)).squeeze(1) / d**0.5, -1)[:, None] @ vr
    assert torch.allclose(full, ref.squeeze(1), atol=1e-5), "attention mismatch"
    assert torch.allclose(full, merged, atol=1e-5), "partial merge mismatch"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hq", type=int, default=8)
    p.add_argument("--hkv", type=int, default=2)
    p.add_argument("--d", type=int, default=256)
    p.add_argument("--keys", type=int, nargs="+", default=[1310, 6553])  # 1% / 5% of 128K
    p.add_argument("--threads", type=int, default=10)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--layers", type=int, default=6, help="full-attention layers per token (2B: 6, 9B: 8)")
    p.add_argument("--tag", default="2b")
    a = p.parse_args()

    torch.set_num_threads(a.threads)
    check_correctness(a.hq, a.hkv, a.d)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    q = torch.randn(a.hq, a.d, dtype=torch.float16, device=dev)

    for n in a.keys:
        for kv_dtype in (torch.float32, torch.float16):
            k = torch.randn(a.hkv, n, a.d).to(kv_dtype)
            v = torch.randn(a.hkv, n, a.d).to(kv_dtype)
            for _ in range(5):
                time_once(q, k, v, dev)
            ts = sorted(time_once(q, k, v, dev) for _ in range(a.iters))
            med = ts[len(ts) // 2]
            kv_bytes = 2 * k.numel() * k.element_size()
            write_result({
                "bench": "cpu_attn_micro", "model": a.tag, "keys": n, "kv_dtype": str(kv_dtype).split(".")[-1],
                "threads": a.threads, "hq": a.hq, "hkv": a.hkv, "d": a.d, "includes_pcie_roundtrip": dev == "cuda",
                "ms_per_layer_median": round(med, 3), "ms_per_layer_p90": round(ts[int(0.9 * len(ts))], 3),
                "ms_per_token_all_layers": round(med * a.layers, 3),
                "effective_GBps": round(kv_bytes / (med / 1e3) / 1e9, 1),
            })


if __name__ == "__main__":
    main()
