"""Compare answers from exact and fine10 decode paths after one shared prefill.

Each question is prefilled once with the reference path. Every decode path then
restores that state and generates greedily, so only the decode path differs.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import time

import torch
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache

from accuracy.kimi_protocol import score_code, stop_token_ids
from bench.kimi_microbound_experiment import make_prompt
from bench.kimi_overhead_probe import Case, configure, pin_host
from bench.kimi_sim_frozen import freeze_prefix, restore_prefix
from bench.kimi_sim_profile import affinity_snapshot, load_model
from kvoffload.kimi_capacity import KimiCapacityOffload
from kvoffload.kimi_compact_index import CompactCapacityMicroBoundSelector


LENGTH = 131072
MAX_NEW_TOKENS = 512
PREFILL_CHUNK = 512
QUESTIONS_PER_TASK = 12
TASK_SEEDS = (('needle', 12000), ('two_hop', 13000))
PATHS = (
    Case('full-gpu', 'absorbed'),
    Case('full-split', cpu_tile=2048, schedule='two_ended', async_merge=True,
         cpu_kernel='native', cpu_threads=6, cpu_chunk=64),
    Case('fine10-gpu', 'selected', fraction=.1, gpu_tile=16384),
    Case('fine10-split', cpu_tile=1024, schedule='two_ended', async_merge=True,
         cpu_kernel='native', cpu_threads=6, cpu_chunk=64, gpu_tile=4096, fraction=.1),
)


def questions():
    """Alternate tasks, so a run that stops early still covers both."""
    return [(task, base + index) for index in range(QUESTIONS_PER_TASK) for task, base in TASK_SEEDS]


def greedy(model, cache, first_logits, n, stops, limit):
    device = first_logits.device
    generated, stop, logits = [], None, first_logits
    for step in range(limit):
        token = int(logits.argmax().item())
        if token in stops:
            stop = token
            break
        generated.append(token)
        logits = model(torch.tensor([[token]], device=device), past_key_values=cache, use_cache=True,
                       logits_to_keep=1, position_ids=torch.tensor([[n + step]], device=device),
                       attention_mask={'full_attention': None, 'linear_attention': None}).logits[0, -1]
        if not torch.isfinite(logits).all():
            raise ValueError('Non-finite logits during generation')
    return generated, stop


def decode_path(model, adapter, selector, snapshot, first_logits, case, stops):
    pin_host(6)
    cache = restore_prefix(snapshot, model, adapter, selector)
    selector.fraction = case.fraction
    configure(adapter, case)
    torch.cuda.synchronize()
    began = time.perf_counter()
    generated, stop = greedy(model, cache, first_logits, snapshot['n'], stops, MAX_NEW_TOKENS)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - began
    metrics = dict(selector.metrics)
    selector.fraction = 1.
    return dict(generated_ids=generated, stop_id=stop, hit_output_limit=stop is None,
                generated_tokens=len(generated), decode_seconds=seconds,
                selected_tokens=metrics['selected_tokens'], kv_h2d_bytes=metrics['kv_h2d_bytes'])


def run_question(model, tok, ids, answer, identity, order, stops, emit):
    n = ids.shape[1]
    selector = CompactCapacityMicroBoundSelector(LENGTH, block_size=128, micro_size=16, fraction=1.)
    adapter = KimiCapacityOffload(model, LENGTH, query_tile=PREFILL_CHUNK, key_tile=4096,
                                  decode_backend='absorbed', decode_key_tile=32768, selector=selector,
                                  split_worker_cpus=(6, 7, 8, 9, 10, 11))
    try:
        pin_host(12)
        cache = DynamicCache(config=model.config)
        ids = ids.cuda()
        began = time.perf_counter()
        for start in range(0, n, PREFILL_CHUNK):
            piece = ids[:, start:start + PREFILL_CHUNK]
            logits = model(piece, past_key_values=cache, use_cache=True, logits_to_keep=1,
                           position_ids=torch.arange(start, start + piece.shape[1], device='cuda')[None],
                           attention_mask={'full_attention': None, 'linear_attention': None}).logits
        first_logits = logits[0, -1].clone()
        if not torch.isfinite(first_logits).all():
            raise ValueError('Non-finite prefill logits')
        torch.cuda.synchronize()
        emit('prefill', **identity, prompt_tokens=n, seconds=time.perf_counter() - began)
        snapshot = freeze_prefix(cache, adapter, selector, ids, n)
        del cache, logits
        for case in order:
            row = decode_path(model, adapter, selector, snapshot, first_logits, case, stops)
            prediction = tok.decode(row['generated_ids'], skip_special_tokens=True)
            emit('quality', **identity, path=case.name, answer=answer, prediction=prediction, **row,
                 **score_code(prediction, answer))
    finally:
        adapter.close()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--text', type=Path, required=True)
    parser.add_argument('--reference-protocol', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=45122)
    args = parser.parse_args()
    if os.environ.get('OMP_WAIT_POLICY') != 'PASSIVE':
        parser.error('Set OMP_WAIT_POLICY=PASSIVE')
    reference = json.loads(args.reference_protocol.read_text())
    known = {case['id']: case for case in reference['cases']}
    if hashlib.sha256(args.text.read_bytes()).hexdigest() != reference['corpus_sha256']:
        raise ValueError('Corpus differs from the reference protocol')
    for tid in affinity_snapshot():
        os.sched_setaffinity(int(tid), set(range(12)))
    torch.set_num_threads(12)
    torch.set_num_interop_threads(1)
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True, local_files_only=True)
    corpus = tok.encode(args.text.read_text(), add_special_tokens=False)
    rng = random.Random(args.seed)
    with args.output.open('x') as log:
        def emit(event, **fields):
            log.write(json.dumps(dict(event=event, time=time.time(), **fields), allow_nan=False) + '\n')
            log.flush()

        emit('started', length=LENGTH, max_new_tokens=MAX_NEW_TOKENS, seed=args.seed,
             paths=[case.name for case in PATHS], questions=len(questions()), torch=torch.__version__)
        try:
            model = load_model(args.model_dir, emit)
            stops = stop_token_ids(tok, model.generation_config)
            for task, seed in questions():
                ids, answer, _ = make_prompt(tok, corpus, LENGTH, task, seed)
                key = f'{LENGTH}-{task}-{seed}'
                digest = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
                if key in known and (known[key]['prompt_sha256'] != digest or known[key]['answer'] != answer):
                    raise ValueError(f'{key} differs from the reference protocol')
                order = list(PATHS)
                rng.shuffle(order)
                identity = dict(case_id=key, task=task, seed=seed, prompt_sha256=digest)
                emit('case_started', **identity, order=[case.name for case in order])
                run_question(model, tok, ids, answer, identity, order, stops, emit)
                emit('case_complete', case_id=key)
                gc.collect()
                torch.cuda.empty_cache()
            emit('complete')
        except Exception as error:
            emit('failed', error=repr(error))
            raise


if __name__ == '__main__':
    main()
