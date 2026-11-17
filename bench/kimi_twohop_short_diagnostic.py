"""Bounded real-checkpoint diagnostic. Run only through the course GPU queue.

Each case/backend starts with an independent prefill and fresh cache. Native
means native MLA, with the same installed FLA KDA kernels as the absorbed run.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--snapshot', type=Path, required=True)
    ap.add_argument('--model-dir', type=Path, required=True)
    ap.add_argument('--protocol', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise ValueError('Fresh output required')
    sys.path.insert(0, str(args.snapshot))
    import numpy as np
    import torch
    from transformers import AutoTokenizer, KimiLinearForCausalLM
    from transformers.cache_utils import DynamicCache
    from bench.kimi_capacity_probe import MODEL_ID, REVISION, emit, kernel_preflight
    from accuracy.kimi_protocol import score_code, stop_token_ids
    from kvoffload.kimi_capacity import KimiCapacityOffload, install_fla_kda
    protocol = json.loads(args.protocol.read_text())
    assert protocol['protocol'] == 'kimi-two-hop-short-diagnostic-v1'
    assert len(protocol['cases']) == 4 and protocol['max_new_tokens'] == 256
    assert protocol['backends'] == ['native', 'absorbed']
    for case in protocol['cases']:
        assert len(case['prompt_ids']) < 512
        assert hashlib.sha256(np.asarray(case['prompt_ids'], dtype='<i8').tobytes()).hexdigest() == case['prompt_sha256']
    manifest = json.loads((args.model_dir / 'capacity_snapshot.json').read_text())
    assert manifest['repo_id'] == MODEL_ID and manifest['revision'] == REVISION
    for name, digest in manifest['metadata_sha256'].items():
        assert hashlib.sha256((args.model_dir / name).read_bytes()).hexdigest() == digest
    torch.set_num_threads(12)
    torch.manual_seed(protocol['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    assert torch.cuda.device_count() == 1
    emit(args.output, 'started', protocol_sha256=hashlib.sha256(args.protocol.read_bytes()).hexdigest(),
         model=MODEL_ID, revision=REVISION, expected_rows=8, protocol=protocol)
    with torch.inference_mode():
        emit(args.output, 'kernel_preflight', **kernel_preflight())
        install_fla_kda()
        KimiLinearForCausalLM._keep_in_fp32_modules_strict = ['A_log', 'dt_bias']
        model, info = KimiLinearForCausalLM.from_pretrained(
            args.model_dir, dtype=torch.bfloat16, device_map={'': 'cpu'},
            attn_implementation='sdpa', output_loading_info=True, local_files_only=True)
        assert not any(info.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'))
        model = model.eval().to('cuda:0')
        assert all(p.is_cuda and p.dtype == (torch.float32 if n.endswith(('A_log', 'dt_bias')) else torch.bfloat16)
                   for n, p in model.named_parameters())
        tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True, local_files_only=True)
        stops = stop_token_ids(tok, model.generation_config)
        emit(args.output, 'loaded', stop_ids=sorted(stops))
        for case in protocol['cases']:
            assert tok.apply_chat_template([{'role': 'user', 'content': case['message']}], tokenize=True,
                                           add_generation_prompt=True, return_dict=True)['input_ids'] == case['prompt_ids']
            for backend in protocol['backends']:
                adapter = None
                if backend == 'absorbed':
                    adapter = KimiCapacityOffload(model, 1024, query_tile=512, key_tile=4096,
                                                 decode_backend='absorbed', decode_key_tile=32768)
                cache = DynamicCache(config=model.config)
                def forward(ids, start):
                    kwargs = {'attention_mask': {'full_attention': None, 'linear_attention': None}} if adapter else {}
                    return model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1,
                                 position_ids=torch.arange(start, start + ids.shape[1], device='cuda:0')[None],
                                 **kwargs).logits
                try:
                    ids = torch.tensor([case['prompt_ids']], device='cuda:0')
                    n = ids.shape[1]
                    logits = forward(ids, 0)
                    generated, trace, stop = [], [], None
                    for step in range(protocol['max_new_tokens']):
                        vector = logits[0, -1].float()
                        assert torch.isfinite(vector).all()
                        token = int(vector.argmax().item())
                        top = torch.topk(vector, 2)
                        trace.append({'step': step, 'selected_id': token,
                                      'top2_ids': top.indices.tolist(), 'top2_logits': top.values.tolist(),
                                      'eos_logits': {str(i): float(vector[i]) for i in sorted(stops)}})
                        if token in stops:
                            stop = token
                            break
                        generated.append(token)
                        logits = forward(torch.tensor([[token]], device='cuda:0'), n + step)
                    prediction = tok.decode(generated, skip_special_tokens=True)
                    emit(args.output, 'quality', case_id=case['id'], backend=backend,
                         prompt_sha256=case['prompt_sha256'], prompt_tokens=n,
                         generated_ids=generated, prediction=prediction, answer=case['answer'],
                         generated_tokens=len(generated), stop_id=stop, hit_output_limit=stop is None,
                         independent_prefill=True, logit_trace=trace, **score_code(prediction, case['answer']))
                finally:
                    if adapter:
                        adapter.close()
                del cache, logits, ids, vector, top, adapter
                gc.collect()
                torch.cuda.empty_cache()
        emit(args.output, 'experiment_complete', quality_rows=8, real_1M_quality=False)


if __name__ == '__main__':
    main()
