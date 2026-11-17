"""Bounded numerical attribution on the frozen 16K gate input; no acceptance gate changes."""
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
    for length in (16384, 32768, 131072):
        choices = [('needle', 9101), ('two_hop', 9001)]
        if length > 16384:
            choices.append(('two_hop', 9002))
        for task, seed in choices:
            ids, answer, positions = make_prompt(tok, corpus, length, task, seed)
            key = f'{length}-{task}-{seed}'
            prompts[key] = ids
            cases.append({'id': key, 'context_budget': length, 'task': task, 'seed': seed,
                          'answer': answer, 'prompt_tokens': ids.shape[1],
                          'prompt_sha256': hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
                          'fact_insertion_positions': positions,
                          'repeats': 3 if length > 16384 and task == 'needle' else 1})
    cases = [cases[0]]
    return {'protocol': 'kimi-prefill-factorial-v1', 'stages': [16384], 'cases': cases,
            'backends': ['reference','short_only','lse_lse','max_lse','lse_max','max_max'],
            'teacher_forced_ids': corpus[432:440], 'seed': 17,
            'scope': 'Boundary x merge 2x2; all past partials fixed FP32; short prefixes reference; no Flash. Separate short-only intervention.',
            'fixed_input_probe': {'query_starts':[0,3584,4096,8192,14848], 'layers':'all seven MLA',
                                  'timing':'instrumented diagnostic, not benchmark'}}, prompts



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
    elif relative_l2 > tolerance:
        reasons.append('logit_drift_exceeds_gate')
    return reasons


def configure_variant(name, output):
    import kvoffload.kimi_prefill as kp
    import kvoffload.kimi_capacity as kc
    from bench.kimi_prefill_factorial import factorial_attention, fixed_input_probe
    from bench.kimi_capacity_probe import emit
    if not hasattr(configure_variant,'original'):
        configure_variant.original = kc.exact_mla_attention
    exact = configure_variant.original
    def observed(module,query,storage,start,query_tile=512,key_tile=4096,diagnostics=None):
        result = exact(module,query,storage,start,query_tile,key_tile,diagnostics)
        if start in (0,3584,4096,8192,14848) and query.shape[2]>1:
            emit(output,'fixed_input_probe',**fixed_input_probe(module,query,storage,start,result))
        return result
    kc.exact_mla_attention = observed if name=='reference' else exact
    def variant(module,query,storage,start,query_tile=512,key_tile=4096,stats=None):
        boundary,merge = ('lse','lse') if name=='short_only' else name.split('_')
        return factorial_attention(module,query,storage,start,query_tile,key_tile,stats,
                                   boundary=boundary,merge=merge,short_only=name=='short_only')
    kp.flash_mla_prefill = variant


def compare_logits(ref, candidate):
    # Float64 CPU analysis separates invariant common offsets from probability changes.
    ref, candidate = ref.double(), candidate.double()
    diff = candidate-ref
    centered_ref = ref-ref.mean(-1, keepdim=True)
    centered_diff = diff-diff.mean(-1, keepdim=True)
    p, q = ref.softmax(-1), candidate.softmax(-1)
    kl = (p*(ref.log_softmax(-1)-candidate.log_softmax(-1))).sum(-1)
    ref_top = ref.topk(2, dim=-1)
    return {'raw_relative_l2': (diff.norm(dim=-1)/ref.norm(dim=-1)).tolist(),
            'centered_relative_l2': (centered_diff.norm(dim=-1)/centered_ref.norm(dim=-1)).tolist(),
            'mean_offset': diff.mean(-1).tolist(),
            'offset_error_fraction': (1-centered_diff.square().sum(-1)/diff.square().sum(-1).clamp_min(1e-30)).tolist(),
            'kl': kl.tolist(), 'total_variation': (.5*(p-q).abs().sum(-1)).tolist(),
            'max_probability_change': (p-q).abs().amax(-1).tolist(),
            'top1_agreement': (ref.argmax(-1)==candidate.argmax(-1)).tolist(),
            'reference_top1_margin': (ref_top.values[:,0]-ref_top.values[:,1]).tolist(),
            'max_abs_logit_difference': float(diff.abs().max()),
            'exact_equal': bool((ref==candidate).all())}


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
        print('Frozen diagnostic: one case, six fresh runs')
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
        for index, layer in enumerate(model.model.layers):
            layer.self_attn._diagnostic_layer = index
        stops = stop_token_ids(tok, model.generation_config)
        emit(args.output, 'loaded', stop_ids=sorted(stops), memory=memory(torch.device('cuda:0')))
        completed = 0
        for length in protocol['stages']:
            for case in (c for c in protocol['cases'] if c['context_budget'] == length):
                for repeat in range(case['repeats']):
                    pair, vectors = {}, {}
                    order = protocol['backends'] if repeat % 2 == 0 else protocol['backends'][::-1]
                    for backend in order:
                        configure_variant(backend,args.output)
                        gc.collect()
                        torch.cuda.empty_cache()
                        selector = CapacityMicroBoundSelector(length, block_size=128, micro_size=16, fraction=.1)
                        adapter = KimiCapacityOffload(model, length, query_tile=512, key_tile=4096,
                            decode_backend='absorbed', decode_key_tile=32768, selector=selector, prefill_backend='reference' if backend.startswith('reference') else 'flash_tiled')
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
                            torch.save(fixed_logits, args.output.parent / (backend + '-logits.pt'))
                        finally:
                            adapter.close()
                        del adapter, selector, cache, saved, first, logits, teacher, fixed_logits
                    for backend in protocol['backends'][1:]:
                        emit(args.output, 'comparison', backend=backend,
                             **compare_logits(vectors['reference'], vectors[backend]),
                             generated_ids_identical=pair['reference']['generated_ids']==pair[backend]['generated_ids'])
                    emit(args.output, 'experiment_complete', runs=len(pair), real_1M_validated=False)



if __name__ == '__main__':
    main()
