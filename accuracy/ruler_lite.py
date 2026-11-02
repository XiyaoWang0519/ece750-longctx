"""A small RULER subset (Hsieh et al., 2024) for our accuracy runs: multi-key needle, variable tracking, QA.

Prompts and scoring follow RULER's templates (niah_multikey_1, vt, qa_1), with two simplifications:
the needle haystack is War and Peace (data/war_and_peace.txt) instead of Paul Graham essays, and QA
uses SQuAD v1.1 dev only. Lengths are measured in tokens of each model's own tokenizer, including the
chat template, so "32K" means the whole prompt is <= 32,768 tokens for that model.

    python accuracy/ruler_lite.py gen  --model Qwen/Qwen3-1.7B --lengths 8192 16384 32768 --n 25
    python accuracy/ruler_lite.py eval --model Qwen/Qwen3-1.7B --lengths 8192 --method dense

`gen` writes accuracy/data/<model>/<task>_<len>.jsonl; `eval` writes one result line per (task, length)
to results/results.jsonl. Stage 2 adds retrieval methods next to "dense" in `decode_greedy`.
"""
import argparse
import json
import random
import re
import sys
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kvoffload.retrieval import (add_retrieval_args, config_from_args, config_record,
                                 install_retrieval, reset_retrieval)

DATA = ROOT / "accuracy" / "data"
TEXT = ROOT / "data" / "war_and_peace.txt"
SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"
SQUAD = ROOT / "data" / "squad_dev_v1.1.json"

TEMPLATES = {
    "niah_multikey": (
        "Some special magic numbers are hidden within the following text. Make sure to memorize it. "
        "I will quiz you about the numbers afterwards.\n{context}\n"
        "What is the special magic number for {query} mentioned in the provided text?",
        "The special magic number for {query} mentioned in the provided text is"),
    "vt": (
        "Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n{context}\n"
        "Question: Find all variables that are assigned the value {query} in the text above.",
        "Answer: According to the chain(s) of variable assignment in the text above, {num_v} variables are "
        "assigned the value {query}, they are:"),
    "qa": (
        "Answer the question based on the given documents. Only give me the answer and do not output any "
        "other words.\n\nThe following are given documents.\n\n{context}\n\nAnswer the question based on the "
        "given documents. Only give me the answer and do not output any other words.\n\nQuestion: {query}",
        "Answer:"),
}
# RULER's limits (32/30/32) assume terse base models. Qwen's chat models format answers as markdown lists,
# and in the 2026-10-13 run vt answers were cut off after 1-2 of 5 names, so allow more room (EOS still stops early).
MAX_NEW = {"niah_multikey": 64, "vt": 128, "qa": 64}
VT_NOISE = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
WORDS = ("apple banana cherry delta echo falcon garden harbor island jungle kettle lantern meadow nectar "
         "orchard pepper quartz river saddle timber umbrella valley willow yonder zephyr").split()


# ---------------------------------------------------------------- prompt building
def render(tok, task, context, query, num_v=1):
    user, prefix = TEMPLATES[task]
    msgs = [{"role": "user", "content": user.format(context=context, query=query)}]
    try:
        chat = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except Exception:  # noqa: BLE001  tokenizer without a chat template (tests)
        chat = msgs[0]["content"] + "\n"
    return chat + prefix.format(query=query, num_v=num_v)


def ntok(tok, s):
    return len(tok(s, add_special_tokens=False).input_ids)


def fill(tok, task, length, units, insert, query, num_v=1, sep=" ", text=str):
    """Add haystack units until the rendered prompt reaches `length` tokens.
    insert(list_of_units) -> context string with needles placed at fixed relative depths."""
    budget = length - ntok(tok, render(tok, task, insert([]), query, num_v)) - 8
    used, total = [], 0
    for u in units:
        c = ntok(tok, text(u) + sep)
        if total + c > budget:
            break
        used.append(u)
        total += c
    while used and ntok(tok, render(tok, task, insert(used), query, num_v)) > length:
        used = used[:-max(1, len(used) // 50)]
    return render(tok, task, insert(used), query, num_v)


def place(units, needles, rng, sep=" "):
    """Insert needles at random depths (RULER spreads them over the whole context)."""
    out = list(units)
    for nd in needles:
        out.insert(rng.randint(0, len(out)), nd)
    return sep.join(out)


def sentences():
    txt = re.sub(r"\s+", " ", TEXT.read_text())
    return [s.strip() for s in re.split(r"(?<=[.!?])\s", txt) if s.strip()]


def gen_niah(tok, length, rng, sents):
    keys = rng.sample(WORDS, 4)  # 1 queried key + 3 distractor keys (niah_multikey_1)
    vals = [str(rng.randint(1_000_000, 9_999_999)) for _ in keys]
    needles = [f"One of the special magic numbers for {k} is: {v}." for k, v in zip(keys, vals)]
    start = rng.randint(0, len(sents) - 1)
    units = sents[start:] + sents[:start]
    seed = rng.random()
    prompt = fill(tok, "niah_multikey", length, units,
                  lambda u: place(u, needles, random.Random(seed)), keys[0])
    return {"prompt": prompt, "answers": [vals[0]]}


def gen_vt(tok, length, rng):
    hops = 4
    val = str(rng.randint(10000, 99999))
    names = ["".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(5)) for _ in range(hops + 1)]
    chain = [f"VAR {names[0]} = {val}."] + [f"VAR {names[i]} = VAR {names[i - 1]}." for i in range(1, hops + 1)]
    units = [VT_NOISE] * (length // 15 + 10)

    def insert(u):
        if not u:
            return " ".join(chain)
        pos = sorted(random.Random(val).sample(range(len(u) + 1), len(chain)))
        out = list(u)
        for off, (p, c) in enumerate(zip(pos, chain)):  # keep assignment order
            out.insert(p + off, c)
        return " ".join(out)

    prompt = fill(tok, "vt", length, units, insert, val, num_v=len(names))
    return {"prompt": prompt, "answers": names}


def load_squad():
    if not SQUAD.exists():
        urllib.request.urlretrieve(SQUAD_URL, SQUAD)
    qas, docs = [], []
    for art in json.loads(SQUAD.read_text())["data"]:
        for para in art["paragraphs"]:
            docs.append(para["context"])
            for qa in para["qas"]:
                qas.append((qa["question"], [a["text"] for a in qa["answers"]], len(docs) - 1))
    return qas, docs


def gen_qa(tok, length, rng, squad):
    qas, docs = squad
    q, answers, gold = rng.choice(qas)
    others = [i for i in rng.sample(range(len(docs)), min(len(docs), length // 60)) if i != gold]

    def insert(u):
        ids = list(u)
        ids.insert(random.Random(gold).randint(0, len(ids)), gold)
        return "\n\n".join(f"Document {j + 1}:\n{docs[i]}" for j, i in enumerate(ids))

    prompt = fill(tok, "qa", length, others, insert, q, sep="\n\n", text=lambda i: f"Document 0:\n{docs[i]}")
    return {"prompt": prompt, "answers": answers}


def cmd_gen(a, tok=None):
    if tok is None:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model)
    sents = sentences()
    squad = load_squad() if "qa" in a.tasks else None
    for L in a.lengths:
        for task in a.tasks:
            rng = random.Random(f"{task}-{L}-{a.seed}")
            out = DATA / a.model.replace("/", "__") / f"{task}_{L}.jsonl"
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w") as f:
                for i in range(a.n):
                    if task == "niah_multikey":
                        s = gen_niah(tok, L, rng, sents)
                    elif task == "vt":
                        s = gen_vt(tok, L, rng)
                    else:
                        s = gen_qa(tok, L, rng, squad)
                    s.update(task=task, length=L, idx=i, n_tokens=ntok(tok, s["prompt"]), id=str(uuid.uuid4())[:8])
                    f.write(json.dumps(s) + "\n")
            print(f"wrote {out} ({a.n} samples)")


# ---------------------------------------------------------------- evaluation
def score(task, pred, answers):
    p = pred.lower()
    hits = [a.lower() in p for a in answers]
    return max(hits) * 1.0 if task == "qa" else sum(hits) / len(answers)  # RULER string_match_part / _all


def _decode_greedy(model, tok, prompt, max_new, chunk, method, retrieval_config=None):
    import torch
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    cache = None
    with torch.inference_mode():
        for s in range(0, ids.shape[1], chunk):
            out = model(input_ids=ids[:, s:s + chunk], past_key_values=cache, use_cache=True,
                              logits_to_keep=1)  # full-vocab logits for a whole chunk are ~1 GiB on 9B
            cache = out.past_key_values
        if method in ("cluster", "cluster_centroid"):
            install_retrieval(model, cache, method, retrieval_config)
        elif method in ("b2", "b3"):
            from kvoffload.baselines import offload_full_attention
            offload_full_attention(model, cache, method)
        elif method != "dense":
            raise ValueError(method)
        gen = []
        nxt = out.logits[:, -1:].argmax(-1)
        for _ in range(max_new):
            if nxt.item() == tok.eos_token_id or tok.decode(nxt[0]) in ("<|im_end|>", "<|endoftext|>"):
                break
            gen.append(nxt.item())
            out = model(input_ids=nxt, past_key_values=cache, use_cache=True)
            nxt = out.logits[:, -1:].argmax(-1)
    return tok.decode(gen, skip_special_tokens=True)


def decode_greedy(model, *args, **kwargs):
    reset_retrieval(model)
    try:
        return _decode_greedy(model, *args, **kwargs)
    finally:
        reset_retrieval(model)
        for module in model.modules():
            if hasattr(module, "_cpu_attn"):
                module._cpu_attn = False


def cmd_eval(a):
    from bench.common import write_result
    from bench.run_decode import load_model
    tok, model = load_model(a.model, a.quant)
    config = config_from_args(a)
    tag = (f"{a.method}_b{config.budget}_c{config.cluster_size}_i{config.iters}"
           f"_s{config.sink}_r{config.recent}_seed{config.seed}_storage{config.storage}_cache{config.cache_tokens}") if a.method.startswith("cluster") else a.method
    for L in a.lengths:
        for task in a.tasks:
            path = DATA / a.model.replace("/", "__") / f"{task}_{L}.jsonl"
            samples = [json.loads(x) for x in path.read_text().splitlines()][: a.limit]
            if not samples:
                raise ValueError(f"no evaluation samples in {path}")
            scores, preds = [], []
            for s in samples:
                pred = decode_greedy(model, tok, s["prompt"], MAX_NEW[task], a.chunk, a.method, config)
                scores.append(score(task, pred, s["answers"]))
                preds.append({"id": s["id"], "pred": pred, "answers": s["answers"], "score": scores[-1]})
            pred_file = ROOT / "results" / "preds" / f"{a.model.replace('/', '__')}_{tag}_{task}_{L}.jsonl"
            pred_file.parent.mkdir(parents=True, exist_ok=True)
            pred_file.write_text("\n".join(json.dumps(p) for p in preds) + "\n")
            write_result({"bench": "ruler", "model": a.model, "method": a.method, "task": task, "context": L,
                          "pred_file": str(pred_file),
                          **(config_record(config) if a.method.startswith("cluster") else {}),
                          "n": len(scores), "score": round(100 * sum(scores) / len(scores), 1)})


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["gen", "eval"])
    p.add_argument("--model", default="Qwen/Qwen3.5-2B")
    p.add_argument("--lengths", type=int, nargs="+", default=[8192, 16384, 32768])
    p.add_argument("--tasks", nargs="+", default=["niah_multikey", "vt", "qa"])
    p.add_argument("--n", type=int, default=25, help="samples per task and length (gen)")
    p.add_argument("--limit", type=int, default=None, help="evaluate only the first N samples")
    p.add_argument("--method", default="dense", choices=["dense", "b2", "b3", "cluster", "cluster_centroid"])
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--quant", choices=["nf4"], default=None)
    p.add_argument("--seed", type=int, default=0)
    add_retrieval_args(p)
    a = p.parse_args(argv)
    cmd_gen(a) if a.cmd == "gen" else cmd_eval(a)


if __name__ == "__main__":
    main()
