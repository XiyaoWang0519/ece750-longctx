"""How much attention mass do the top k-means clusters cover? (early Stage 2 prototype)

1. dump: prefill War and Peace to L tokens, decode T greedy steps, and save the keys of every
   full-attention layer plus the decode queries (post-norm, post-RoPE, exactly what attention sees).
2. analyze: per layer and KV head, run k-means on the keys (average cluster size c), score clusters by
   q . centroid, take the best clusters until a budget of keys (1% / 5%) is reached, and report the
   share of the exact attention mass those keys hold. The oracle (top keys by true score at the same
   budget) is the upper bound; the proposal measured 80.6-92.2% (1%) and 90.7-97.4% (5%) at 128K.

    python analysis/kmeans_coverage.py dump --context 32768
    python analysis/kmeans_coverage.py analyze --dump results/dumps/kv_32768.pt
"""
import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def cmd_dump(a):
    import kvoffload.baselines as B
    from bench.run_decode import TEXT, load_model
    tok, model = load_model(a.model)
    ids = tok(TEXT.read_text(), return_tensors="pt").input_ids
    ids = ids.repeat(1, -(-a.context // ids.shape[1]))[:, :a.context].to(model.device)
    cache = None
    with torch.inference_mode():
        for s in range(0, ids.shape[1], a.chunk):
            out = model(input_ids=ids[:, s:s + a.chunk], past_key_values=cache, use_cache=True,
                              logits_to_keep=1)  # full-vocab logits for a whole chunk are ~1 GiB on 9B
            cache = out.past_key_values
        B.CAPTURE = []
        nxt = out.logits[:, -1:].argmax(-1)
        for _ in range(a.steps):
            out = model(input_ids=nxt, past_key_values=cache, use_cache=True)
            nxt = out.logits[:, -1:].argmax(-1)
    layers = B.full_attention_layers(model)
    qs = {i: torch.stack([q for li, q in B.CAPTURE if li == i]) for i in layers}  # [T, Hq, d]
    B.CAPTURE = None
    # keys as seen at the first decode step (the prompt only), fp16 to keep the file small
    keys = {i: cache.layers[i].keys[0, :, :a.context].half().cpu() for i in layers}  # [Hkv, L, d]
    scale = next(m.scaling for m in model.modules() if hasattr(m, "k_norm"))
    out_path = Path(a.out or ROOT / "results" / "dumps" / f"kv_{a.context}.pt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": a.model, "context": a.context, "scale": scale, "queries": qs, "keys": keys}, out_path)
    print("saved", out_path)


def kmeans(x, k, iters, seed=0, metric="l2"):
    """Lloyd k-means on rows of x [n, d]; returns (centroids [k, d], assignment [n]).
    metric="l2": plain Euclidean. metric="cos": spherical k-means (assign by cosine to unit centroids), which
    groups keys by direction, closer to what q . k ranks on. The returned centroids are always the mean of the
    raw keys in each cluster, since that is what the query is scored against."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.nn.functional.normalize(x, dim=-1) if metric == "cos" else x
    cent = z[torch.randperm(z.shape[0], generator=g)[:k].to(x.device)].clone()
    for _ in range(iters):
        if metric == "cos":
            assign = torch.cat([(zc @ cent.T).argmax(1) for zc in z.split(16384)])
        else:
            assign = torch.cat([torch.cdist(zc, cent).argmin(1) for zc in z.split(16384)])
        sums = torch.zeros_like(cent).index_add_(0, assign, z)
        cnt = torch.bincount(assign, minlength=k).unsqueeze(1)
        new = sums / cnt.clamp(min=1)
        if metric == "cos":
            new = torch.nn.functional.normalize(new, dim=-1)
        cent = torch.where(cnt == 0, cent, new)  # keep empty clusters where they were
    cnt = torch.bincount(assign, minlength=k).unsqueeze(1)
    raw = torch.zeros(k, x.shape[1], device=x.device, dtype=x.dtype).index_add_(0, assign, x) / cnt.clamp(min=1)
    return raw, assign


def coverage(q, keys, scale, cent, assign, budget, fixed=None):
    """q [g, d] queries sharing one KV head; keys [n, d]; assign [n] (-1 for keys outside the clustering).
    fixed [n] bool: keys always kept (attention sinks and the recent window); they count against the budget.
    Returns (cluster coverage, oracle coverage, fraction of keys actually taken). Whole clusters are taken,
    so the cluster method can use slightly more keys than the budget; the oracle uses exactly the budget."""
    p = torch.softmax((q @ keys.T) * scale, dim=-1)  # [g, n]
    n_budget = max(1, int(budget * keys.shape[0]))
    if fixed is None:
        fixed = torch.zeros(keys.shape[0], dtype=torch.bool, device=keys.device)
    n_left = n_budget - int(fixed.sum())
    sizes = torch.bincount(assign[assign >= 0], minlength=cent.shape[0])
    cov, ora, used = [], [], []
    for gi in range(q.shape[0]):
        order = torch.argsort(q[gi] @ cent.T, descending=True)
        take = order[: int((torch.cumsum(sizes[order], 0) < n_left).sum()) + 1] if n_left > 0 else order[:0]
        chosen = torch.isin(assign, take) | fixed
        cov.append(p[gi, chosen].sum().item())
        used.append(chosen.float().mean().item())
        ora.append(torch.topk(p[gi], n_budget).values.sum().item())
    return sum(cov) / len(cov), sum(ora) / len(ora), sum(used) / len(used)


def cmd_analyze(a):
    from bench.common import write_result
    d = torch.load(a.dump)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for layer, k_all in d["keys"].items():
        q_all = d["queries"][layer].to(dev)  # [T, Hq, d]
        hkv = k_all.shape[0]
        g = q_all.shape[1] // hkv
        for c in a.cluster_size:
            res = {b: [] for b in a.budgets}
            for h in range(hkv):
                keys = k_all[h].float().to(dev)
                n = keys.shape[0]
                fixed = torch.zeros(n, dtype=torch.bool, device=dev)
                fixed[:a.sink] = True
                if a.recent:
                    fixed[n - a.recent:] = True
                mid = (~fixed).nonzero().squeeze(1)
                cent, sub = kmeans(keys[mid], max(1, mid.numel() // c), a.iters, metric=a.metric)
                assign = torch.full((n,), -1, dtype=torch.long, device=dev)
                assign[mid] = sub
                for t in range(q_all.shape[0]):
                    q = q_all[t, h * g:(h + 1) * g]
                    for b in a.budgets:
                        res[b].append(coverage(q, keys, d["scale"], cent, assign, b, fixed))
            for b, vals in res.items():
                write_result({"bench": "kmeans_coverage", "model": d["model"], "context": d["context"],
                              "layer": layer, "cluster_size": c, "budget": b, "metric": a.metric,
                              "iters": a.iters, "sink": a.sink, "recent": a.recent,
                              "cluster_cov": round(100 * sum(v[0] for v in vals) / len(vals), 1),
                              "oracle_cov": round(100 * sum(v[1] for v in vals) / len(vals), 1),
                              "keys_used_pct": round(100 * sum(v[2] for v in vals) / len(vals), 2)})


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["dump", "analyze"])
    p.add_argument("--model", default="Qwen/Qwen3.5-2B")
    p.add_argument("--context", type=int, default=32768)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--out", default=None)
    p.add_argument("--dump", default=None)
    p.add_argument("--cluster-size", type=int, nargs="+", default=[16, 32, 64])
    p.add_argument("--budgets", type=float, nargs="+", default=[0.01, 0.05])
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--metric", choices=["l2", "cos"], default="l2", help="k-means distance")
    p.add_argument("--sink", type=int, default=0, help="always keep the first N keys")
    p.add_argument("--recent", type=int, default=0, help="always keep the last N keys")
    a = p.parse_args(argv)
    cmd_dump(a) if a.cmd == "dump" else cmd_analyze(a)


if __name__ == "__main__":
    main()
