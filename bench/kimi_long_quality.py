"""Answer quality at 512K and 1M, with all questions sharing one prefilled passage.

The question tokens run on the exact GPU path for every decode path, so each path
starts generating from the same state and only the generation path differs.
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

from accuracy.kimi_long_protocol import (STAGE_1M, STAGE_512K, STAGE_SMOKE, build_plan, question_record,
                                         question_suffix)
from accuracy.kimi_protocol import score_code, stop_token_ids
from bench.kimi_expanded_capture import restore_capture_snapshot
from bench.kimi_overhead_probe import Case, configure, pin_host
from bench.kimi_sim_frozen import freeze_prefix, restore_prefix, tensor_hash, tree_hashes
from bench.kimi_sim_profile import affinity_snapshot, load_model
from bench.kimi_split_quality import greedy
from kvoffload.kimi_capacity import KimiCapacityOffload
from kvoffload.kimi_compact_index import CompactCapacityMicroBoundSelector

PLAN_SEED = 20261123
SMOKE_SEED = 20261124
MAX_NEW_TOKENS = 512
PREFILL_CHUNK = 512
CAPACITY = 1048576
SMOKE_CAPACITY = 8192
EXACT = Case('full-gpu', 'absorbed')
PATHS = (
    EXACT,
    Case('full-split', cpu_tile=2048, schedule='two_ended', async_merge=True,
         cpu_kernel='native', cpu_threads=6, cpu_chunk=64),
    Case('fine10-gpu', 'selected', fraction=.1, gpu_tile=16384),
    Case('fine10-paced', cpu_tile=1024, schedule='two_ended_paced', async_merge=True,
         cpu_kernel='native', cpu_threads=6, cpu_chunk=64, gpu_tile=16384, fraction=.1),
)
STAGES = {'512k': STAGE_512K, '1m': STAGE_1M, 'smoke': STAGE_SMOKE}


def forward(model, cache, token, position, device):
    return model(torch.tensor([[token]], device=device), past_key_values=cache, use_cache=True,
                 logits_to_keep=1, position_ids=torch.tensor([[position]], device=device),
                 attention_mask={'full_attention': None, 'linear_attention': None}).logits[0, -1]


def decode_path(model, adapter, selector, snapshot, suffix, case, stops):
    pin_host(6)
    cache = restore_prefix(snapshot, model, adapter, selector)
    n = snapshot['n']
    selector.fraction = 1.
    configure(adapter, EXACT)
    logits = None
    for offset, token in enumerate(suffix):
        logits = forward(model, cache, token, n + offset, 'cuda')
    torch.cuda.synchronize()
    first_hash = tensor_hash(logits)
    selector.reset_metrics()
    selector.fraction = case.fraction
    configure(adapter, case)
    began = time.perf_counter()
    generated, stop = greedy(model, cache, logits, n + len(suffix), stops, MAX_NEW_TOKENS)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - began
    metrics = dict(selector.metrics)
    selector.fraction = 1.
    del cache
    return dict(generated_ids=generated, stop_id=stop, hit_output_limit=stop is None,
                generated_tokens=len(generated), decode_seconds=seconds, first_logits_sha256=first_hash,
                selected_tokens=metrics['selected_tokens'], kv_h2d_bytes=metrics['kv_h2d_bytes'])


def prefill(model, cache, ids, start, target, emit):
    began = time.perf_counter()
    for position in range(start, target, PREFILL_CHUNK):
        end = min(position + PREFILL_CHUNK, target)
        model(ids[:, position:end], past_key_values=cache, use_cache=True, logits_to_keep=1,
              position_ids=torch.arange(position, end, device='cuda')[None],
              attention_mask={'full_attention': None, 'linear_attention': None})
        if end % 65536 == 0:
            torch.cuda.synchronize()
            emit('prefill_progress', tokens=end, seconds=time.perf_counter() - began)
    torch.cuda.synchronize()
    emit('prefill', start=start, tokens=target, seconds=time.perf_counter() - began,
         peak_allocated=torch.cuda.max_memory_allocated())


def run(args, model, tok, corpus, emit):
    stage = STAGES[args.stage]
    smoke = args.stage == 'smoke'
    plan = build_plan(tok, corpus, SMOKE_SEED if smoke else PLAN_SEED,
                      (STAGE_SMOKE,) if smoke else (STAGE_512K, STAGE_1M))
    questions = [question for question in plan['questions'] if question.stage == stage.name]
    emit('plan', stage=stage.name, prefix=stage.prefix, prefix_sha256=plan['prefix_sha256'],
         corpus_offset=plan['corpus_offset'],
         questions=[question_record(question, stage.prefix) for question in questions])
    capacity = SMOKE_CAPACITY if smoke else CAPACITY
    ids = torch.tensor(plan['prefix'][:stage.prefix], device='cuda')[None]
    selector = CompactCapacityMicroBoundSelector(capacity, block_size=128, micro_size=16, fraction=1.)
    adapter = KimiCapacityOffload(model, capacity, query_tile=256, key_tile=4096, decode_backend='absorbed',
                                  decode_key_tile=32768, selector=selector, prefill_backend='flash_tiled',
                                  split_worker_cpus=(6, 7, 8, 9, 10, 11))
    try:
        pin_host(12)
        start = 0
        if args.stage == '1m':
            saved = torch.load(args.checkpoint, weights_only=True)
            if saved['hashes'] != tree_hashes({k: v for k, v in saved.items() if k != 'hashes'}):
                raise ValueError('Checkpoint failed its tensor hashes')
            start = saved['n']
            if start != STAGE_512K.prefix or not torch.equal(saved['ids'], ids[:, :start].cpu()):
                raise ValueError('Checkpoint does not match the passage')
            cache = restore_capture_snapshot(saved, model, adapter, selector, 'cuda')
            del saved
            emit('resumed', n=start)
        else:
            cache = DynamicCache(config=model.config)
        prefill(model, cache, ids, start, stage.prefix, emit)
        snapshot = freeze_prefix(cache, adapter, selector, ids, stage.prefix)
        del cache
        gc.collect()
        torch.cuda.empty_cache()
        if args.stage == '512k':
            saved = dict(snapshot)
            saved['hashes'] = tree_hashes(saved)
            torch.save(saved, args.checkpoint)
            emit('checkpoint', path=str(args.checkpoint), bytes=args.checkpoint.stat().st_size)
            del saved
        stops = stop_token_ids(tok, model.generation_config)
        rng = random.Random(f'{PLAN_SEED}-{stage.name}')
        for question in questions:
            suffix = question_suffix(tok, question, plan['tail'])
            if stage.prefix + len(suffix) + MAX_NEW_TOKENS > capacity:
                raise ValueError('Question and output exceed capacity')
            order = list(PATHS)
            rng.shuffle(order)
            identity = dict(case_id=question.id, task=question.task)
            emit('case_started', **identity, order=[case.name for case in order], suffix_tokens=len(suffix))
            for case in order:
                row = decode_path(model, adapter, selector, snapshot, suffix, case, stops)
                prediction = tok.decode(row['generated_ids'], skip_special_tokens=True)
                emit('quality', **identity, path=case.name, answer=question.answer, prediction=prediction,
                     **row, **score_code(prediction, question.answer))
            emit('case_complete', case_id=question.id)
            gc.collect()
    finally:
        adapter.close()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--text', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stage', choices=sorted(STAGES), required=True)
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    if os.environ.get('OMP_WAIT_POLICY') != 'PASSIVE':
        parser.error('Set OMP_WAIT_POLICY=PASSIVE')
    if args.stage != 'smoke' and args.checkpoint is None:
        parser.error('--checkpoint is required for 512k and 1m')
    for tid in affinity_snapshot():
        os.sched_setaffinity(int(tid), set(range(12)))
    torch.set_num_threads(12)
    torch.set_num_interop_threads(1)
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True, local_files_only=True)
    corpus = tok.encode(args.text.read_text(), add_special_tokens=False)
    questions = STAGES[args.stage].questions_per_task * 2
    with args.output.open('x') as log:
        def emit(event, **fields):
            log.write(json.dumps(dict(event=event, time=time.time(), **fields), allow_nan=False) + '\n')
            log.flush()

        emit('started', stage=args.stage, max_new_tokens=MAX_NEW_TOKENS, paths=[case.name for case in PATHS],
             questions=questions, torch=torch.__version__,
             corpus_sha256=hashlib.sha256(args.text.read_bytes()).hexdigest())
        try:
            model = load_model(args.model_dir, emit)
            run(args, model, tok, corpus, emit)
            emit('complete')
        except Exception as error:
            emit('failed', error=repr(error))
            raise


if __name__ == '__main__':
    main()
