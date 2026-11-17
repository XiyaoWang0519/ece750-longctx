"""Staged real-model prefill validation: 16K gate, 32K and 128K pairs.

Fresh prefill per backend, identical absorbed full-history decode afterwards.
No automatic 1M run and no quality claims from component checks alone.
"""
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def protocol_and_inputs(tok, corpus):
    from bench.kimi_microbound_experiment import make_prompt
    prompts, cases = {}, []
    for length in (32768, 131072):
        choices = [(task, seed) for task, base in [('needle', 12000), ('two_hop', 13000)] for seed in range(base, base+6)]
        for task, seed in choices:
            ids, answer, positions = make_prompt(tok, corpus, length, task, seed)
            key = f'{length}-{task}-{seed}'
            prompts[key] = ids
            cases.append({'id': key, 'context_budget': length, 'task': task, 'seed': seed,
                          'answer': answer, 'prompt_tokens': ids.shape[1],
                          'prompt_sha256': hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
                          'fact_insertion_positions': positions,
                          'repeats': 1})
    return {'protocol': 'kimi-prefill-quality-v1', 'stages': [32768, 131072],
            'cases': cases, 'expected_rows': 48, 'expected_pairs': 24,
            'backends': ['reference', 'flash_tiled'], 'decode_backend': 'absorbed',
            'max_new_tokens': 256, 'prefill_chunk': 512, 'key_tile': 4096,
            'teacher_forced_ids': corpus[432:440], 'seed': 17,
            'gates': {'relative_logit_l2_max': None, 'require_reference_correct': True,
                      'require_candidate_correct': True, 'require_normal_stops': True},
            'timing': 'Synchronized whole-model prefill including CPU index build, excluding model load, index upload, teacher forcing and generation.',
            'scope': '12 seeded synthetic questions per length (6 needle, 6 two-hop), same seeds across lengths; shared corpus, not independent natural tasks. Both backends must answer all 12 correctly with normal stops before escalating. Raw L2 diagnostic only; prior 5% gate remains historically failed.'}, prompts


def pair_gate(reference, candidate, relative_l2, tolerance=.05):
    reasons = []
    if not reference['correct']:
        reasons.append('reference_answer_failed')
    if reference['hit_output_limit'] or candidate['hit_output_limit']:
        reasons.append('output_limit')
    if not candidate['correct']:
        reasons.append('candidate_answer_failed')
    if not math.isfinite(relative_l2):
        reasons.append('nonfinite_logit_comparison')
    elif tolerance is not None and relative_l2 > tolerance:
        reasons.append('logit_drift_exceeds_gate')
    return reasons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', type=Path, required=True)
    ap.add_argument('--text', type=Path, required=True)
    ap.add_argument('--protocol', type=Path, required=True)
    ap.add_argument('--output', type=Path)
    ap.add_argument('--prepare-only', action='store_true')
    args = ap.parse_args()
    import torch
    from transformers import AutoTokenizer, KimiLinearForCausalLM
    from transformers.cache_utils import DynamicCache
    from bench.kimi_capacity_probe import MODEL_ID, REVISION, emit, kernel_preflight, memory
    from bench.kimi_microbound_1m import cache_to
    from kvoffload.kimi_capacity import KimiCapacityOffload, install_fla_kda
    from kvoffload.kimi_microbound_capacity import CapacityMicroBoundSelector
    from accuracy.kimi_protocol import stop_token_ids, score_code
    manifest = json.loads((args.model_dir / 'capacity_snapshot.json').read_text())
    assert manifest['repo_id'] == MODEL_ID and manifest['revision'] == REVISION
    for name, digest in manifest['metadata_sha256'].items():
        assert hashlib.sha256((args.model_dir / name).read_bytes()).hexdigest() == digest
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True, local_files_only=True)
    corpus = tok.encode(args.text.read_text(), add_special_tokens=False)
    protocol, prompts = protocol_and_inputs(tok, corpus)
    protocol.update(model=MODEL_ID, revision=REVISION,
                    corpus_sha256=hashlib.sha256(args.text.read_bytes()).hexdigest())
    if args.prepare_only:
        with args.protocol.open('x') as f:
            f.write(json.dumps(protocol, indent=2) + '\n')
        print('Frozen protocol:', len(protocol['cases']), 'context-cases, 48 model runs maximum')
        return
    assert json.loads(args.protocol.read_text()) == protocol
    if args.output is None or args.output.exists():
        raise ValueError('Fresh output required')
    torch.set_num_threads(12)
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    assert torch.cuda.device_count() == 1
    with torch.inference_mode():
        emit(args.output, 'started', protocol=protocol,
             protocol_sha256=hashlib.sha256(args.protocol.read_bytes()).hexdigest())
        emit(args.output, 'kernel_preflight', **kernel_preflight())
        install_fla_kda()
        KimiLinearForCausalLM._keep_in_fp32_modules_strict = ['A_log', 'dt_bias']
        model, info = KimiLinearForCausalLM.from_pretrained(args.model_dir, dtype=torch.bfloat16,
            device_map={'': 'cpu'}, attn_implementation='sdpa', output_loading_info=True, local_files_only=True)
        assert not any(info.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'))
        model = model.eval().to('cuda:0')
        assert all(p.is_cuda and p.dtype == (torch.float32 if n.endswith(('A_log', 'dt_bias')) else torch.bfloat16)
                   for n, p in model.named_parameters())
        stops = stop_token_ids(tok, model.generation_config)
        emit(args.output, 'loaded', stop_ids=sorted(stops), memory=memory(torch.device('cuda:0')))
        completed = 0
        for length in protocol['stages']:
            stage_failures = []
            for case in (c for c in protocol['cases'] if c['context_budget'] == length):
                for repeat in range(case['repeats']):
                    pair, vectors = {}, {}
                    order = protocol['backends'] if case['seed'] % 2 == 0 else protocol['backends'][::-1]
                    for backend in order:
                        gc.collect()
                        torch.cuda.empty_cache()
                        selector = CapacityMicroBoundSelector(length, block_size=128, micro_size=16, fraction=.1)
                        adapter = KimiCapacityOffload(model, length, query_tile=512, key_tile=4096,
                            decode_backend='absorbed', decode_key_tile=32768, selector=selector, prefill_backend=backend)
                        cache = DynamicCache(config=model.config)
                        ids = prompts[case['id']]
                        n = ids.shape[1]
                        def forward(piece, state, start):
                            return model(piece.to('cuda:0'), past_key_values=state, use_cache=True, logits_to_keep=1,
                                position_ids=torch.arange(start, start+piece.shape[1], device='cuda:0')[None],
                                attention_mask={'full_attention': None, 'linear_attention': None}).logits
                        try:
                            emit(args.output, 'case_started', case_id=case['id'], repeat=repeat, backend=backend)
                            torch.cuda.synchronize()
                            torch.cuda.reset_peak_memory_stats()
                            begun = time.perf_counter()
                            for start in range(0, n, 512):
                                logits = forward(ids[:, start:start+512], cache, start)
                            torch.cuda.synchronize()
                            seconds = time.perf_counter() - begun
                            prefill_memory = memory(torch.device('cuda:0'))
                            assert torch.isfinite(logits).all()
                            prefill_stats = dict(adapter.prefill_stats)
                            if backend == 'flash_tiled':
                                assert prefill_stats['flash_tiles'] > 0
                            emit(args.output, 'prefill_complete', case_id=case['id'], repeat=repeat, backend=backend,
                                 prompt_tokens=n, seconds=seconds, memory=prefill_memory, counters=prefill_stats)
                            first = logits.clone()
                            saved = cache_to(cache, 'cpu')
                            selector.track = False
                            # Include resident index in the decode/setup memory check,
                            # but keep the decode policy identical and full-history.
                            torch.cuda.reset_peak_memory_stats()
                            selector.promote('cuda:0')
                            setup_memory = memory(torch.device('cuda:0'))
                            teacher = [first[0, -1].float().cpu()]
                            for step, token in enumerate(protocol['teacher_forced_ids']):
                                logits = forward(torch.tensor([[token]]), cache, n+step)
                                teacher.append(logits[0, -1].float().cpu())
                            fixed_logits = torch.stack(teacher)
                            assert torch.isfinite(fixed_logits).all()
                            cache = cache_to(saved, 'cuda:0')
                            for store in adapter.stores.values():
                                store.length = n
                            logits = first.clone()
                            generated, stop = [], None
                            torch.cuda.reset_peak_memory_stats()
                            for step in range(256):
                                token = int(logits[0, -1].argmax().item())
                                if token in stops:
                                    stop = token
                                    break
                                generated.append(token)
                                logits = forward(torch.tensor([[token]]), cache, n+step)
                                assert torch.isfinite(logits).all()
                            prediction = tok.decode(generated, skip_special_tokens=True)
                            row = {'case_id': case['id'], 'context_budget': length, 'task': case['task'],
                                   'repeat': repeat, 'backend': backend, 'prompt_tokens': n,
                                   'prompt_sha256': case['prompt_sha256'], 'answer': case['answer'],
                                   'prefill_seconds': seconds, 'prefill_memory': prefill_memory,
                                   'setup_memory': setup_memory, 'decode_memory': memory(torch.device('cuda:0')),
                                   'index_bytes': selector.index_bytes, 'prefill_counters': prefill_stats,
                                   'prediction': prediction, 'generated_ids': generated, 'generated_tokens': len(generated),
                                   'stop_id': stop, 'hit_output_limit': stop is None,
                                   'teacher_logit_sha256': hashlib.sha256(fixed_logits.numpy().tobytes()).hexdigest(),
                                   'teacher_top1_ids': fixed_logits.argmax(-1).tolist(),
                                   **score_code(prediction, case['answer'])}
                            emit(args.output, 'quality', **row)
                            pair[backend] = row
                            vectors[backend] = fixed_logits
                        finally:
                            adapter.close()
                        del adapter, selector, cache, saved, first, logits, teacher, fixed_logits
                    ref, fast = vectors['reference'], vectors['flash_tiled']
                    relative = float((fast-ref).norm() / ref.norm().clamp_min(1e-12))
                    per_step = ((fast-ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-12)).tolist()
                    reasons = pair_gate(pair['reference'], pair['flash_tiled'], max(per_step), protocol['gates']['relative_logit_l2_max'])
                    p = ref.softmax(-1)
                    kl = (p * (ref.log_softmax(-1)-fast.log_softmax(-1))).sum(-1)
                    emit(args.output, 'pair_complete', case_id=case['id'], context_budget=length, repeat=repeat,
                         prompt_sha256=case['prompt_sha256'], relative_logit_l2=relative,
                         relative_logit_l2_per_step=per_step, max_abs_logit_difference=float((fast-ref).abs().max()),
                         teacher_top1_agreement=float((fast.argmax(-1)==ref.argmax(-1)).float().mean()),
                         kl_reference_to_candidate_per_step=kl.tolist(),
                         generated_ids_identical=pair['reference']['generated_ids']==pair['flash_tiled']['generated_ids'],
                         prefill_speedup=pair['reference']['prefill_seconds']/pair['flash_tiled']['prefill_seconds'],
                         gate_pass=not reasons, gate_failures=reasons)
                    completed += 1
                    del ref, fast, vectors, pair
                    if reasons:
                        stage_failures.append({'case_id': case['id'], 'reasons': reasons})
            if stage_failures:
                emit(args.output, 'validation_stopped', context_budget=length,
                     reasons=stage_failures, completed_pairs=completed, no_automatic_larger_stage=True)
                return
            emit(args.output, 'stage_passed', context_budget=length)
        emit(args.output, 'experiment_complete', quality_rows=48, pairs=24,
             stages_passed=protocol['stages'], real_1M_validated=False)


if __name__ == '__main__':
    main()
