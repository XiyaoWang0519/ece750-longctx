"""Bounded queued CUDA probe; component evidence, NOT end-to-end prefill speed.

Uses real layer-3 KV projection weights and synthetic Q/compressed KV inputs.
No full-model loading, no change to the concurrent frozen diagnostic.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise ValueError('Fresh output required')
    import torch
    from safetensors import safe_open
    from transformers import KimiLinearConfig
    from transformers.models.kimi_linear.modeling_kimi_linear import KimiLinearAttention
    from kvoffload.kimi_capacity import CpuLatents, exact_mla_attention
    from kvoffload.kimi_prefill import _flash_tile, flash_mla_prefill
    def emit(event, **fields):
        line = json.dumps({'time_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'event': event, **fields})
        print(line, flush=True)
        with args.output.open('a') as f:
            f.write(line + '\n')
    assert torch.cuda.device_count() == 1
    torch.set_num_threads(2)
    torch.manual_seed(20261103)
    torch.backends.cuda.matmul.allow_tf32 = False
    manifest = json.loads((args.model_dir / 'capacity_snapshot.json').read_text())
    assert manifest['revision'] == 'e1df551a447157d4658b573f9a695d57658590e9'
    for name, digest in manifest['metadata_sha256'].items():
        assert hashlib.sha256((args.model_dir / name).read_bytes()).hexdigest() == digest
    emit('started', device=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
         torch_version=torch.__version__, revision=manifest['revision'],
         scope='Real projection weights, synthetic Q/KV. Component timing includes H2D, expansion, attention and merge; not full-model prefill.',
         numerical_gate={'relative_l2_max': .02, 'lse_max_abs': .03},
         benchmark_history_lengths=[8192, 32768], query_tokens=512, repeats=3)
    with torch.inference_mode():
        # Verify the installed op, unequal V width padding, and natural-log LSE.
        q = torch.randn(1, 32, 7, 192, device='cuda', dtype=torch.bfloat16) * .2
        k = torch.randn(1, 32, 23, 192, device='cuda', dtype=torch.bfloat16) * .2
        v = torch.randn(1, 32, 23, 128, device='cuda', dtype=torch.bfloat16)
        scale = 192 ** -.5
        actual, lse = _flash_tile(q, k, v, scale)
        scores = q.float() @ k.float().transpose(-1, -2) * scale
        expected = scores.softmax(-1) @ v.float()
        relative = float((actual-expected).norm() / expected.norm().clamp_min(1e-12))
        lse_error = float((lse-scores.logsumexp(-1)).abs().max())
        assert relative <= .02 and lse_error <= .03
        emit('flash_kernel_passed', relative_l2=relative, lse_max_abs=lse_error,
             op='aten::_scaled_dot_product_flash_attention', qk_width=192, value_width=128)
        del q, k, v, actual, lse, scores, expected
        config = KimiLinearConfig.from_pretrained(args.model_dir, local_files_only=True)
        module = KimiLinearAttention(config, layer_idx=3).eval().to(dtype=torch.bfloat16, device='cuda')
        weight_key = 'model.layers.3.self_attn.kv_b_proj.weight'
        weight_index = json.loads((args.model_dir / 'model.safetensors.index.json').read_text())['weight_map']
        with safe_open(args.model_dir / weight_index[weight_key], framework='pt', device='cpu') as f:
            module.kv_b_proj.weight.copy_(f.get_tensor(weight_key))
        emit('projection_loaded', key=weight_key, heads=module.num_heads,
             rank=module.kv_lora_rank, qk_width=module.qk_head_dim, value_width=module.v_head_dim)
        pairs = []
        for length in (8192, 32768):
            store = CpuLatents(length, module.kv_lora_rank, module.qk_rope_head_dim, torch.bfloat16, pin_memory=True)
            store.append(torch.randn(1, 1, length, module.kv_lora_rank, dtype=torch.bfloat16) * .2,
                         torch.randn(1, 1, length, module.qk_rope_head_dim, dtype=torch.bfloat16) * .2)
            q = torch.randn(1, module.num_heads, 512, module.qk_head_dim, device='cuda', dtype=torch.bfloat16) * .2
            start = length - 512
            expected = exact_mla_attention(module, q, store, start, 512, 4096)
            stats = {}
            actual = flash_mla_prefill(module, q, store, start, 512, 4096, stats)
            relative = float((actual.float()-expected.float()).norm() / expected.float().norm().clamp_min(1e-12))
            assert relative <= .02 and stats['flash_tiles'] > 0 and stats['masked_tiles'] == 1
            assert torch.isfinite(actual).all()
            emit('numerical_passed', history_tokens=length, relative_l2=relative, counters=stats)
            del actual, expected
            for repeat in range(3):
                measured = {}
                for backend in (('reference', 'flash_tiled') if repeat % 2 == 0 else ('flash_tiled', 'reference')):
                    gc.collect()
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    baseline = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    begun = time.perf_counter()
                    if backend == 'reference':
                        output = exact_mla_attention(module, q, store, start, 512, 4096)
                    else:
                        output = flash_mla_prefill(module, q, store, start, 512, 4096)
                    torch.cuda.synchronize()
                    seconds = time.perf_counter()-begun
                    measured[backend] = seconds
                    emit('performance', history_tokens=length, query_tokens=512, repeat=repeat,
                         backend=backend, seconds=seconds,
                         incremental_peak_allocated_bytes=torch.cuda.max_memory_allocated()-baseline)
                    del output
                pairs.append({'history_tokens': length, 'repeat': repeat,
                              'speedup': measured['reference']/measured['flash_tiled']})
            del q, store
        emit('experiment_complete', all_numerical_checks_passed=True, performance_rows=12,
             pairs=pairs, median_component_speedup={str(n): statistics.median(p['speedup'] for p in pairs if p['history_tokens']==n)
                                                  for n in (8192, 32768)},
             full_model_quality_validated=False, real_1M_prefill_speedup_measured=False)


if __name__ == '__main__':
    main()
