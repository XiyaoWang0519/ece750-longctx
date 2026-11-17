#!/usr/bin/env python3
"""Bounded CPU/CUDA split correctness; optional <=1024-token real-model check.

CUDA execution must be submitted through the course gpu-submit. The default
loads synthetic MLA tensors only. --model-dir explicitly enables short,
teacher-forced validation of the fixed BF16 checkpoint after components pass.
No throughput or generated-answer quality is inferred from these checks.
"""
import argparse
import copy
import hashlib
import json
import platform
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from kvoffload.kimi_capacity import CpuLatents, KimiCapacityOffload, install_fla_kda
from kvoffload.kimi_split import split_decode


def emit(path, event, **fields):
    line = json.dumps({'event': event, **fields}, default=str)
    print(line, flush=True)
    with path.open('a') as handle:
        handle.write(line + '\n')


def differences(actual, reference):
    actual, reference = actual.float(), reference.float()
    delta = actual - reference
    return {'relative_l2': float(delta.norm() / reference.norm().clamp_min(1e-12)),
            'max_abs': float(delta.abs().max()),
            'finite': bool(torch.isfinite(actual).all())}


@torch.inference_mode()
def components(device, output):
    """Real Kimi MLA dimensions against an independent FP64 expanded oracle."""
    torch.manual_seed(750)
    for dtype in (torch.float32, torch.bfloat16):
        heads, rank, nope, shared_dim, value_dim, length = 32, 512, 128, 64, 128, 257
        module = SimpleNamespace(num_heads=heads, kv_lora_rank=rank,
            qk_nope_head_dim=nope, qk_rope_head_dim=shared_dim,
            qk_head_dim=nope + shared_dim, v_head_dim=value_dim,
            scaling=(nope + shared_dim) ** -.5, layer_idx=0,
            kv_b_proj=torch.nn.Linear(rank, heads * (nope + value_dim), bias=False))
        module.kv_b_proj.weight.normal_(0, .05)
        module.kv_b_proj = module.kv_b_proj.to(device=device, dtype=dtype)
        storage = CpuLatents(length, rank, shared_dim, dtype, pin_memory=device.type == 'cuda')
        storage.append(torch.randn(1, 1, length, rank).to(dtype),
                       torch.randn(1, 1, length, shared_dim).to(dtype))
        query = (torch.randn(1, heads, 1, nope + shared_dim) * .2).to(device=device, dtype=dtype)
        for target, positions in (
            ('full', torch.arange(length)),
            ('noncontiguous', torch.tensor(list(range(3)) + list(range(29, 72)) + list(range(129, length))))):
            c, s = storage.latent[positions].double(), storage.shared[positions].double()
            weight = module.kv_b_proj.weight.detach().cpu().double().view(heads, nope + value_dim, rank)
            q = query.detach().cpu().double()[0, :, 0]
            keys = torch.einsum('nr,hdr->hnd', c, weight[:, :nope])
            scores = (torch.einsum('hd,hnd->hn', q[:, :nope], keys) + q[:, nope:] @ s.T) * module.scaling
            values = torch.einsum('nr,hvr->hnv', c, weight[:, nope:])
            oracle = torch.einsum('hn,hnv->hv', scores.softmax(-1), values).reshape(1, 1, -1).to(dtype)
            for share in (0., .25, 1.):
                stats = []
                actual = split_decode(module, query, storage, key_tile=61,
                    cpu_share=share, selected_positions=positions, stats=stats).cpu()
                error = differences(actual, oracle)
                emit(output, 'component', device=str(device), dtype=str(dtype), target=target,
                     cpu_share=share, oracle='FP64_expanded_from_identical_stored_tensors',
                     dimensions={'heads': heads, 'rank': rank, 'nope': nope,
                                 'shared': shared_dim, 'value': value_dim, 'history': length},
                     **error, dispatch=stats[0])
                torch.testing.assert_close(actual.float(), oracle.float(),
                    atol=3e-4 if dtype == torch.bfloat16 else 2e-6,
                    rtol=.01 if dtype == torch.bfloat16 else 5e-5)
    emit(output, 'components_complete', device=str(device), cases=12)


@torch.inference_mode()
def model_validation(args):
    from transformers import AutoTokenizer, KimiLinearForCausalLM
    from transformers.cache_utils import DynamicCache
    from bench.kimi_capacity_probe import MODEL_ID, REVISION, kernel_preflight, memory

    manifest = json.loads((args.model_dir / 'capacity_snapshot.json').read_text())
    if manifest['repo_id'] != MODEL_ID or manifest['revision'] != REVISION:
        raise ValueError('Checkpoint does not match the fixed Kimi BF16 revision')
    for filename, digest in manifest['metadata_sha256'].items():
        if hashlib.sha256((args.model_dir / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Checkpoint metadata hash mismatch: {filename}')
    emit(args.output, 'kernel_preflight', **kernel_preflight())
    install_fla_kda()
    KimiLinearForCausalLM._keep_in_fp32_modules_strict = ['A_log', 'dt_bias']
    model, info = KimiLinearForCausalLM.from_pretrained(
        args.model_dir, dtype=torch.bfloat16, device_map={'': 'cpu'},
        attn_implementation='sdpa', output_loading_info=True)
    if any(info.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
        raise RuntimeError(f'Checkpoint loading mismatch: {info}')
    model = model.eval().to('cuda:0')
    if not all(p.is_cuda and p.dtype == (torch.float32 if name.endswith(('A_log', 'dt_bias'))
               else torch.bfloat16) for name, p in model.named_parameters()):
        raise RuntimeError('Weights must stay on CUDA in BF16 except native FP32 gate parameters')
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    # Fixed natural text serves only as identical teacher-forced model input.
    text = ('The access code for the laboratory is 5918274. '
            'Keep the observations in order and check the final measurement. ')
    base = tokenizer.encode(text, add_special_tokens=False)
    total = args.prompt_tokens + args.teacher_tokens
    tokens = (base * (total // len(base) + 1))[:total]
    ids = torch.tensor(tokens, dtype=torch.long)[None]
    emit(args.output, 'model_protocol', model=MODEL_ID, revision=REVISION,
         prompt_tokens=args.prompt_tokens, teacher_tokens=args.teacher_tokens,
         input_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest(), input_ids=tokens,
         sampling='teacher_forced_identical_tokens',
         answer_quality_measured=False, performance_measured=False,
         memory=memory(torch.device('cuda:0')))
    adapter = KimiCapacityOffload(model, total, query_tile=64, key_tile=512,
                                  decode_backend='absorbed', decode_key_tile=127)
    def forward(start, end, cache):
        return model(ids[:, start:end].to('cuda:0'), past_key_values=cache,
            use_cache=True, logits_to_keep=1,
            position_ids=torch.arange(start, end, device='cuda:0')[None],
            attention_mask={'full_attention': None, 'linear_attention': None}).logits
    try:
        cache = DynamicCache(config=model.config)
        for start in range(0, args.prompt_tokens, 256):
            forward(start, min(start + 256, args.prompt_tokens), cache)
        saved = copy.deepcopy(cache)
        results = {}
        for backend, share in [('absorbed', 0.), ('expanded', 0.),
                               ('split', 0.), ('split', .25), ('split', 1.)]:
            adapter.decode_backend, adapter.split_cpu_share = backend, share
            adapter.split_stats.clear()
            cache = copy.deepcopy(saved)
            for store in adapter.stores.values():
                store.length = args.prompt_tokens
            logits = []
            for start in range(args.prompt_tokens, total):
                logits.append(forward(start, start + 1, cache).float().cpu())
            actual = torch.cat(logits, dim=1)
            if not torch.isfinite(actual).all() or adapter.length != total:
                raise RuntimeError('Nonfinite logits or incorrect final cache length')
            key = f'{backend}:{share}'
            results[key] = actual
            if backend == 'absorbed':
                reference = actual
            emit(args.output, 'model_decode', backend=backend, cpu_share=share,
                 **differences(actual, reference),
                 reference='absorbed_full_same_prefill_and_teacher_tokens',
                 top1_ids=actual.argmax(-1).tolist(),
                 top1_agreement=float((actual.argmax(-1) == reference.argmax(-1)).float().mean()),
                 cache_lengths={str(idx): store.length for idx, store in adapter.stores.items()},
                 dispatch_count=len(adapter.split_stats), dispatch=adapter.split_stats.copy())
        split_top1 = all(torch.equal(results[f'split:{share}'].argmax(-1),
                                      reference.argmax(-1)) for share in (0., .25, 1.))
        emit(args.output, 'model_validation_complete', finite_and_cache_checks_pass=True,
             split_top1_matches_absorbed=split_top1,
             numerical_gate='component_FP64_oracle; whole_model_drift_reported_without_5percent_gate',
             limitations='Short teacher-forced validation, not generated-answer quality or throughput')
    finally:
        adapter.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--prompt-tokens', type=int, default=128)
    parser.add_argument('--teacher-tokens', type=int, default=4)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Use a fresh output path; historical results are immutable')
    if not 8 <= args.prompt_tokens <= 1024 or not 1 <= args.teacher_tokens <= 8:
        raise ValueError('Model acceptance is bounded to 8..1024 prompt and 1..8 teacher tokens')
    if not 1 <= args.threads <= 32:
        raise ValueError('Threads must be 1..32')
    if args.model_dir is not None and args.device != 'cuda':
        raise ValueError('The BF16 model remains CUDA-only; no model CPU fallback')
    if args.device == 'cuda' and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise RuntimeError('Exactly one allocated CUDA GPU is required')
    torch.set_num_threads(args.threads)
    if args.device == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    files = ['kvoffload/kimi_cpu_attention.py', 'kvoffload/kimi_split.py',
             'kvoffload/kimi_capacity.py', 'bench/kimi_split_validation.py']
    emit(args.output, 'started', args=vars(args), torch=torch.__version__,
         python=sys.version, platform=platform.platform(), threads=torch.get_num_threads(),
         source_sha256={name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files})
    components(torch.device(args.device), args.output)
    if args.model_dir is not None:
        model_validation(args)
    emit(args.output, 'validation_complete')


if __name__ == '__main__':
    main()
