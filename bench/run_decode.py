"""End-to-end decode benchmark: chunked prefill of War and Peace to a target context, then N greedy
decode steps, timed per token. Writes one JSON line per (model, context, method).

    python bench/run_decode.py --model Qwen/Qwen3.5-2B --context 32768 65536 131072 --method b1

Methods
  b1  all KV on GPU (works now; this is the reference everything else is compared to)
  b2  full-attention KV in pinned CPU memory, copied in full to the GPU every step
  b3  full-attention layers computed on the CPU in FP32 (kvoffload/cpu_attention.py)
B2/B3 prefill on the GPU exactly like B1, then move the full-attention KV to the CPU (kvoffload/baselines.py).
Their decode outputs match B1 on a small random Qwen3.5 (tests/test_baselines.py).

If the first GPU run disagrees with the proposal's Table II (B1, 2B at 128K = 132 ms/token), compare
with the loading / prefill code of the pipeline that produced that table.
"""
import argparse
import gc
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.common import Timer, peak_vram_gib, write_result  # noqa: E402
import kvoffload.baselines as B  # noqa: E402
from kvoffload.baselines import (STATS, full_attention_layers, offload_full_attention,  # noqa: E402
                                 offloaded_cache, set_decode_mode)

from kvoffload.retrieval import (add_retrieval_args, config_from_args, config_record,
                                 install_retrieval, reset_retrieval)

TEXT = Path(__file__).resolve().parent.parent / "data" / "war_and_peace.txt"


def load_model(name, quant=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    kw = dict(dtype=torch.float16, device_map="cuda", attn_implementation="sdpa")
    if quant == "nf4":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(name, **kw).eval()
    return tok, model


@torch.inference_mode()
def _run(model, ids, chunk, n_decode, method, offload_prefill=False, retrieval_config=None):
    t = Timer()
    if offload_prefill and method not in ("b2", "b3"):
        raise ValueError("offloaded prefill is supported only for b2/b3")
    cache = offloaded_cache(model) if offload_prefill else None
    STATS.clear()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for s in range(0, ids.shape[1], chunk):
        out = model(input_ids=ids[:, s:s + chunk], past_key_values=cache, use_cache=True,
                          logits_to_keep=1)  # full-vocab logits for a whole chunk are ~1 GiB on 9B
        cache = out.past_key_values
    torch.cuda.synchronize()
    ttft_ms = (time.perf_counter() - t0) * 1e3
    peak_prefill = peak_vram_gib()

    prefill_stats = {f"prefill_{k}_ms": round(v, 1) for k, v in STATS.items()}
    setup_start = time.perf_counter()
    if method in ("cluster", "cluster_centroid"):
        install_retrieval(model, cache, method, retrieval_config)
    elif offload_prefill:
        set_decode_mode(model, cache, method)
    elif method != "b1":
        offload_full_attention(model, cache, method)

    torch.cuda.synchronize()
    setup_ms = (time.perf_counter() - setup_start) * 1000
    peak_setup = peak_vram_gib()
    torch.cuda.reset_peak_memory_stats()
    nxt = out.logits[:, -1:].argmax(-1)
    parts = []
    for _ in range(n_decode):
        STATS.clear()
        with t("decode_step"):
            out = model(input_ids=nxt, past_key_values=cache, use_cache=True)
            nxt = out.logits[:, -1:].argmax(-1)
        parts.append(dict(STATS))
    parts = parts[2:] or parts
    breakdown = {(k if k.endswith(("_bytes", "_keys", "_tokens", "_clusters")) else f"{k}_ms"): round(sum(p.get(k, 0) for p in parts) / len(parts), 2) for k in set().union(*parts)}
    if breakdown.get("available_keys", 0):
        breakdown["selected_keys_pct"] = round(100 * breakdown["selected_keys"] / breakdown["available_keys"], 3)
    if breakdown.get("cache_request_tokens", 0):
        breakdown["cache_hit_tokens_pct"] = round(100 * breakdown.get("cache_hit_tokens", 0) / breakdown["cache_request_tokens"], 3)
    reset_retrieval(model)
    del cache, out
    for m in model.modules():  # undo the B3 flag so the next context starts clean
        if hasattr(m, "_cpu_attn"):
            m._cpu_attn = False
    return {"ttft_ms": round(ttft_ms, 1), "decode_setup_ms": round(setup_ms, 1),
            "prefill_plus_setup_ms": round(ttft_ms + setup_ms, 1),
            "peak_vram_setup_gib": round(peak_setup, 3), "peak_vram_prefill_gib": round(peak_prefill, 3),
            "peak_vram_decode_gib": round(peak_vram_gib(), 3), **prefill_stats, **breakdown,
            **{k: round(v, 2) for k, v in t.summary(skip_first=2).items()}}


def run(*args, **kwargs):
    model = args[0] if args else kwargs["model"]
    reset_retrieval(model)
    try:
        return _run(*args, **kwargs)
    finally:
        reset_retrieval(model)
        for module in model.modules():
            if hasattr(module, "_cpu_attn"):
                module._cpu_attn = False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.5-2B")
    p.add_argument("--context", type=int, nargs="+", default=[32768])
    p.add_argument("--method", default="b1", choices=["b1", "b2", "b3", "cluster", "cluster_centroid"])
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--decode", type=int, default=32)
    p.add_argument("--quant", choices=["nf4"], default=None)
    p.add_argument("--offload-prefill", action="store_true",
                   help="keep full-attention KV on the CPU during prefill too (needed for 9B at 32K+)")
    p.add_argument("--blockwise-min-keys", type=int, default=None,
                   help="prefill chunks attending to more keys than this use blockwise GQA attention "
                        "(no K/V repeat per query head; needed for 9B at 128K)")
    add_retrieval_args(p)
    a = p.parse_args()
    retrieval_config = config_from_args(a)
    if a.decode < 1 or a.chunk < 1:
        p.error("decode and chunk must be positive")
    B.BLOCKWISE_MIN_KEYS = a.blockwise_min_keys

    torch.manual_seed(0)
    if not TEXT.exists():
        sys.exit("run data/get_text.sh first")
    tok, model = load_model(a.model, a.quant)
    print("full-attention layers:", full_attention_layers(model))
    all_ids = tok(TEXT.read_text(), return_tensors="pt").input_ids
    weights_gib = round(torch.cuda.memory_allocated() / 2**30, 3)
    for L in a.context:
        reps = -(-L // all_ids.shape[1])
        ids = all_ids.repeat(1, reps)[:, :L].cuda()  # repeat the novel if it is shorter than L
        base = {"bench": "decode", "model": a.model, "quant": a.quant, "context": L, "method": a.method,
                "offload_prefill": a.offload_prefill, "blockwise_min_keys": a.blockwise_min_keys,
                "chunk": a.chunk, "n_decode": a.decode, "weights_vram_gib": weights_gib,
                **(config_record(retrieval_config) if a.method.startswith("cluster") else {})}
        try:
            res = run(model, ids, a.chunk, a.decode, a.method, a.offload_prefill, retrieval_config)
            res["ms_per_token"] = res.pop("decode_step_ms")
            write_result({**base, **res})
        except torch.cuda.OutOfMemoryError as e:  # record it: "longest context that fits" is a metric
            write_result({**base, "oom": True, "error": str(e).splitlines()[0][:200]})
        del ids
        gc.collect()  # drop the cache held by an OOM traceback before the next context
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
