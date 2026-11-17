"""Original near-1M passage, two single-hop interventions, repeated anchor.

Use --prepare-only on CPU to freeze the protocol; all model work is queued.
Frozen original code owns model/cache/selection implementations.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from accuracy.kimi_singlehop_protocol import COMMON_SHA, ANCHOR_SHA, QUESTIONS, score


def hash_ids(ids):
    import numpy as np
    return hashlib.sha256(np.asarray(ids, dtype='<i8').tobytes()).hexdigest()


def build_inputs(tok, corpus, make_suite):
    prefix, _, original_cases, suite = make_suite(tok, corpus)
    assert hash_ids(prefix) == COMMON_SHA
    anchor = next(c for c in original_cases if c['task'] == 'two_hop' and c['sample'] == 1)
    assert hash_ids(prefix + anchor['suffix_ids']) == ANCHOR_SHA
    marker = 'UNIQUE_CORPUS_PLACEHOLDER_20261023'
    rendered = tok.apply_chat_template([{'role': 'user', 'content': marker}], tokenize=False, add_generation_prompt=True)
    assert rendered.count(marker) == 1
    footer = tok.encode(rendered.split(marker)[1], add_special_tokens=False)
    cases = []
    for case_id, question, answer, kind in QUESTIONS:
        suffix = tok.encode('\n' + question, add_special_tokens=False) + footer
        assert len(prefix) + len(suffix) + 256 <= 1048576
        digest = hash_ids(prefix + suffix)
        if case_id.startswith('anchor'):
            assert suffix == anchor['suffix_ids'] and digest == ANCHOR_SHA
        cases.append({'id': case_id, 'question': question, 'suffix_ids': suffix,
                      'suffix_rendered': tok.decode(suffix, skip_special_tokens=False),
                      'prompt_sha256': digest, 'prompt_tokens': len(prefix) + len(suffix),
                      'answer': answer, 'answer_type': kind,
                      'target_spans': anchor['target_spans']})
    return prefix, {'protocol': 'kimi-1m-singlehop-v1', 'common_sha256': COMMON_SHA,
                    'original_anchor_sha256': ANCHOR_SHA, 'suite': suite, 'cases': cases,
                    'max_new_tokens': 256, 'policies': ['full', 'fine10'], 'seed': 17,
                    'expected_rows': 8, 'independent_passages': 1,
                    'scope': 'Three question interventions; identical anchor repeated before/after. Not eight independent questions.',
                    'stopping': 'Original tokenizer/generation-config EOS union; never suppress EOS.',
                    'scoring': 'Unique seven-digit code or unique PERSON_[A-Z]{7}; explanations allowed; truncation reported separately.'}


class PrefixBranches:
    """Same reset semantics as the frozen 1M runner, factored for CPU testing."""
    def __init__(self, model, adapter, selector, common_cache, common, device, cache_to, prefill):
        self.model, self.adapter, self.selector = model, adapter, selector
        self.common_cache, self.common, self.device = common_cache, common, device
        self.cache_to, self.prefill = cache_to, prefill

    def branch(self, suffix, tag):
        import torch
        self.selector.trace_callback = None
        self.selector.reset_cpu_prefix(self.common)
        gc.collect()
        if self.device.startswith('cuda'):
            torch.cuda.empty_cache()
        for store in self.adapter.stores.values():
            store.length = self.common
        self.selector.track = True
        self.adapter.decode_backend = 'absorbed'
        cache = self.cache_to(self.common_cache, self.device)
        first = self.prefill(torch.tensor([suffix]), cache, self.common, tag)
        saved = self.cache_to(cache, 'cpu')
        del cache
        gc.collect()
        if self.device.startswith('cuda'):
            torch.cuda.empty_cache()
        self.selector.promote(self.device)
        return saved, first, self.common + len(suffix)

    def restore(self, saved, n, policy):
        cache = self.cache_to(saved, self.device)
        self.selector.restore_device_index()
        for store in self.adapter.stores.values():
            store.length = n
        self.selector.track = policy == 'fine10'
        self.selector.trace_callback = None
        self.adapter.decode_backend = 'selected' if policy == 'fine10' else 'absorbed'
        return cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--snapshot', type=Path, required=True)
    ap.add_argument('--model-dir', type=Path, required=True)
    ap.add_argument('--text', type=Path, required=True)
    ap.add_argument('--protocol', type=Path, required=True)
    ap.add_argument('--output', type=Path)
    ap.add_argument('--prepare-only', action='store_true')
    args = ap.parse_args()
    sys.path.insert(0, str(args.snapshot))
    import torch
    from transformers import AutoTokenizer, KimiLinearForCausalLM
    from transformers.cache_utils import DynamicCache
    from bench.kimi_1m_suite import make_suite, TOTAL, COMMON
    from bench.kimi_microbound_1m import cache_to
    from bench.kimi_capacity_probe import MODEL_ID, REVISION, emit, kernel_preflight, memory
    from kvoffload.kimi_capacity import KimiCapacityOffload, install_fla_kda
    from kvoffload.kimi_microbound_capacity import CapacityMicroBoundSelector
    from accuracy.kimi_protocol import stop_token_ids
    for line in (args.snapshot / 'snapshot.sha256').read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        assert hashlib.sha256((args.snapshot / name).read_bytes()).hexdigest() == digest, name
    manifest = json.loads((args.model_dir / 'capacity_snapshot.json').read_text())
    assert manifest['repo_id'] == MODEL_ID and manifest['revision'] == REVISION
    for name, digest in manifest['metadata_sha256'].items():
        assert hashlib.sha256((args.model_dir / name).read_bytes()).hexdigest() == digest
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True, local_files_only=True)
    corpus = tok.encode(args.text.read_text(), add_special_tokens=False)
    prefix, protocol = build_inputs(tok, corpus, make_suite)
    protocol.update(model=MODEL_ID, revision=REVISION, corpus_sha256=hashlib.sha256(args.text.read_bytes()).hexdigest())
    if args.prepare_only:
        with args.protocol.open('x') as f:
            f.write(json.dumps(protocol, indent=2) + '\n')
        print('Protocol frozen; original prefix and anchor hashes matched.')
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
             protocol_sha256=hashlib.sha256(args.protocol.read_bytes()).hexdigest(),
             model=MODEL_ID, revision=REVISION, common_sha256=COMMON_SHA, expected_rows=8)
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
        selector = CapacityMicroBoundSelector(TOTAL, block_size=128, micro_size=16, fraction=.1)
        adapter = KimiCapacityOffload(model, TOTAL, query_tile=512, key_tile=4096,
            decode_backend='absorbed', decode_key_tile=32768, selector=selector)
        def forward(ids, cache, start):
            return model(ids.to('cuda:0'), past_key_values=cache, use_cache=True, logits_to_keep=1,
                position_ids=torch.arange(start, start + ids.shape[1], device='cuda:0')[None],
                attention_mask={'full_attention': None, 'linear_attention': None}).logits
        def prefill(ids, cache, start, tag):
            last = time.monotonic()
            for a in range(0, ids.shape[1], 512):
                logits = forward(ids[:, a:a+512], cache, start+a)
                if time.monotonic() - last >= 30:
                    emit(args.output, 'prefill_progress', case=tag, tokens=start+min(a+512, ids.shape[1]))
                    last = time.monotonic()
            return logits
        cache = DynamicCache(config=model.config)
        begun = time.monotonic()
        logits = prefill(torch.tensor([prefix]), cache, 0, 'original_common_1m')
        common_cache = cache_to(cache, 'cpu')
        del cache, logits, prefix, corpus
        emit(args.output, 'common_prefill_complete', tokens=COMMON, seconds=time.monotonic()-begun,
             common_sha256=COMMON_SHA, cache_replay=False)
        branches = PrefixBranches(model, adapter, selector, common_cache, COMMON, 'cuda:0', cache_to, prefill)
        for case in protocol['cases']:
            saved, first, n = branches.branch(case['suffix_ids'], case['id'])
            assert n == case['prompt_tokens']
            for policy in protocol['policies']:
                cache = branches.restore(saved, n, policy)
                logits = first.clone()
                generated, logit_trace, selection_trace, stop = [], [], [], None
                def trace(module, ids, history):
                    selection_trace.append({'decode_step': len(generated)-1, 'layer': module.layer_idx,
                        'target_blocks_covered': [set(span['blocks']) <= set(ids) for span in case['target_spans']]})
                if policy == 'fine10':
                    selector.trace_callback = trace
                for step in range(256):
                    vector = logits[0, -1].float()
                    assert torch.isfinite(vector).all()
                    token = int(vector.argmax().item())
                    top = torch.topk(vector, 2)
                    logit_trace.append({'step': step, 'selected_id': token,
                        'top2_ids': top.indices.tolist(), 'top2_logits': top.values.tolist(),
                        'eos_logits': {str(i): float(vector[i]) for i in sorted(stops)}})
                    # Release scratch logits before the memory-sensitive forward.
                    del vector, top
                    if token in stops:
                        stop = token
                        break
                    generated.append(token)
                    logits = forward(torch.tensor([[token]]), cache, n+step)
                selector.trace_callback = None
                prediction = tok.decode(generated, skip_special_tokens=True)
                emit(args.output, 'quality', case_id=case['id'], policy=policy,
                     prompt_tokens=n, prompt_sha256=case['prompt_sha256'], common_sha256=COMMON_SHA,
                     answer=case['answer'], answer_type=case['answer_type'], prediction=prediction,
                     generated_ids=generated, generated_tokens=len(generated), stop_id=stop,
                     hit_output_limit=stop is None, logit_trace=logit_trace, selection_trace=selection_trace,
                     selector_uses_answer=False, **score(prediction, case['answer'], case['answer_type']))
                del cache, logits
            del saved, first
        adapter.close()
        emit(args.output, 'experiment_complete', quality_rows=8, independent_passages=1,
             cache_replay=False, quality_prompt_tokens=[c['prompt_tokens'] for c in protocol['cases']])


if __name__ == '__main__':
    main()
