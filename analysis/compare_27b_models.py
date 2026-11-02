"""Offline 27B selection audit; metadata only, no checkpoint weights or CUDA jobs.

Usage: python analysis/compare_27b_models.py --metadata-dir DIR --output FILE
DIR contains <model>-config.json, <model>-model.safetensors.index.json,
and <model>-chat_template.jinja downloaded from the official Qwen repositories.
Reduced random CPU fixtures preserve attention/GDN head geometry, but are NOT
checkpoint accuracy, BF16 CUDA, long-context, or performance validation.
"""
import argparse
import gc
import hashlib
import inspect
import json
import sys
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, Qwen3_5Config

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))
from cpu_gdn import force_cpu_gdn
from kvoffload.baselines import full_attention_layers, offload_full_attention
from kvoffload.retrieval import RetrievalConfig, install_retrieval, reset_retrieval


def differences(a, b, prefix=''):
    out = []
    for k in sorted(a.keys() | b.keys()):
        if k in a and k in b and isinstance(a[k], dict) and isinstance(b[k], dict):
            out.extend(differences(a[k], b[k], prefix + k + '.'))
        elif a.get(k) != b.get(k) or (k in a) != (k in b):
            out.append({'field': prefix + k, '3.5': a.get(k), '3.8': b.get(k)})
    return out


@torch.inference_mode()
def fixture(raw):
    # Keep 24 Q heads, 4 KV heads, d=256, and the complete GDN head geometry.
    # Reduce embedding/MLP width, vocabulary, layers, and sequence length only.
    cfg = Qwen3_5Config.from_dict(raw)
    tc = cfg.text_config
    tc.hidden_size, tc.intermediate_size, tc.vocab_size = 64, 128, 128
    tc.num_hidden_layers, tc.layer_types = 8, tc.layer_types[:8]
    tc._attn_implementation = 'sdpa'
    torch.manual_seed(20261019)
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32).eval()
    assert next(model.parameters()).dtype == torch.float32
    ids = torch.randint(0, 128, (1, 12))

    def run(method):
        reset_retrieval(model)
        for module in model.modules():
            if hasattr(module, '_cpu_attn'):
                module._cpu_attn = False
        cache = None
        for s in range(0, 12, 6):
            out = model(input_ids=ids[:, s:s+6], past_key_values=cache,
                        use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
        if method in ('b2', 'b3'):
            offload_full_attention(model, cache, method)
        elif method != 'dense':
            packed = method.startswith('packed')
            install_retrieval(model, cache, 'cluster_centroid', RetrievalConfig(
                budget=1, cluster_size=4, iters=2, sink=1, recent=2,
                storage='packed' if packed else 'indexed',
                cache_tokens=8 if method == 'packed_cached' else 0))
        logits = []
        # Teacher-forced identical tokens isolate attention/cache numerical parity.
        for token in (3, 5, 7):
            out = model(input_ids=torch.tensor([[token]]), past_key_values=cache,
                        use_cache=True, logits_to_keep=1)
            assert torch.isfinite(out.logits).all(), method
            logits.append(out.logits[0, -1].clone())
        reset_retrieval(model)
        return torch.stack(logits)

    dense = run('dense')
    errs = {}
    for method in ('b2', 'b3', 'indexed', 'packed', 'packed_cached'):
        got = run(method)
        torch.testing.assert_close(got, dense, atol=1e-5, rtol=1e-4)
        errs[method] = float((got - dense).abs().max())
    del model
    gc.collect()
    return {'full_attention_geometry': [24, 4, 256], 'fixture_layers': 8,
            'prompt_tokens': 12, 'decode_tokens': 3, 'dtype': 'float32',
            'max_abs_logit_error_vs_dense': errs}, dense


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--metadata-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    force_cpu_gdn()
    report = {'torch': torch.__version__, 'transformers': transformers.__version__,
              'cuda_available': torch.cuda.is_available(), 'models': {},
              'limits': ['No checkpoint weights loaded', 'No CUDA/BF16/256K execution',
                         'Random reduced CPU fixtures do not validate checkpoint quality']}
    configs, fixture_logits, rendered_prompts = [], [], []
    for name in ('Qwen3.5-27B', 'Qwen3.8-27B'):
        files = {s: a.metadata_dir / f'{name}-{s}' for s in
                 ('config.json', 'model.safetensors.index.json', 'chat_template.jinja')}
        raw = json.loads(files['config.json'].read_text())
        from transformers.utils.chat_template_utils import _compile_jinja_template
        rendered_prompts.append(_compile_jinja_template(files['chat_template.jinja'].read_text()).render(
            messages=[{'role': 'user', 'content': 'Answer with only the number: 2 + 2?'}],
            tools=None, add_generation_prompt=True, enable_thinking=False))
        configs.append(raw)
        tc = raw['text_config']
        cfg = Qwen3_5Config.from_dict(raw)
        with torch.device('meta'):
            model = AutoModelForCausalLM.from_config(cfg)
        params = sum(t.numel() for t in model.parameters())
        kv = 262144 * len(full_attention_layers(model)) * 2 * tc['num_key_value_heads'] * tc['head_dim'] * 2
        recurrent = tc['layer_types'].count('linear_attention') * tc['linear_num_value_heads'] * tc['linear_key_head_dim'] * tc['linear_value_head_dim'] * 4
        conv = tc['layer_types'].count('linear_attention') * (2 * tc['linear_num_key_heads'] * tc['linear_key_head_dim'] + tc['linear_num_value_heads'] * tc['linear_value_head_dim']) * tc['linear_conv_kernel_dim'] * 2
        del model
        probe, logits = fixture(raw)
        fixture_logits.append(logits)
        report['models'][name] = {
            'source_urls': [f'https://huggingface.co/Qwen/{name}/resolve/main/{s}' for s in files],
            'metadata_sha256': {s: hashlib.sha256(f.read_bytes()).hexdigest() for s, f in files.items()},
            'runtime_class': 'Qwen3_5ForCausalLM', 'text_parameters_meta': params,
            'text_weights_2byte_gib': params * 2 / 2**30,
            'checkpoint_total_bytes': json.loads(files['model.safetensors.index.json'].read_text())['metadata']['total_size'],
            'full_attention_layers': [i for i, t in enumerate(tc['layer_types']) if t == 'full_attention'],
            'kv_256k_gib': kv / 2**30, 'gdn_recurrent_fp32_mib': recurrent / 2**20,
            'gdn_conv_2byte_mib': conv / 2**20,
            'text_weights_plus_kv_plus_states_gib': (params * 2 + kv + recurrent + conv) / 2**30,
            'cpu_fixture': probe}
    report['raw_config_differences'] = differences(*configs)
    report['same_seed_reduced_model_cross_config_max_abs_error'] = float((fixture_logits[0] - fixture_logits[1]).abs().max())
    report['single_turn_non_thinking_template_probe_equal'] = rendered_prompts[0] == rendered_prompts[1]
    # Current implementation uses 16-token clusters and all-pairs cdist for assignment.
    report['256k_setup_estimates'] = {
        'cluster_count_per_kv_head': 16380,
        'cdist_16384_by_16380_fp32_gib': 16384 * 16380 * 4 / 2**30,
        'pairwise_distances_per_iteration_all_64_kv_streams': 262076 * 16380 * 64,
        'centroids_plus_value_means_fp32_gib': 16 * 4 * 16380 * 256 * 4 * 2 / 2**30,
        'gpu_cache_2048tokens_2byte_gib': 16 * 4 * 2048 * 256 * 2 * 2 / 2**30,
        'b3_fp32_host_kv_logical_gib': 32,
        'b3_fp32_host_kv_initial_allocation_capacity_gib': 64,
        'offload_layer_initial_reserved_host_kv_2byte_gib': 32,
        'sdpa_explicit_repeat_kv_pair_6x_gqa_gib': 6,
        'prefill_chunk_2048_math_attention_one_fp32_score_matrix_gib': 48,
        'note': 'SDPA allocations depend on actual CUDA backend; 48 GiB is a math-path risk, not a measured peak.',
    }
    from transformers.models.qwen3_5 import modeling_qwen3_5 as runtime
    report['attention_gate_source'] = {'sigmoid_call': 'torch.sigmoid(gate)' in inspect.getsource(runtime.Qwen3_5Attention),
        'reads_output_gate_type': 'output_gate_type' in inspect.getsource(runtime.Qwen3_5Attention)}
    report['recommendation'] = 'Qwen3.5-27B BF16 main experiment; Qwen3.8-27B optional paired generalization check'
    report['selected_primary_model'] = 'Qwen/Qwen3.8-27B'
    report['selected_primary_dtype'] = 'bfloat16'
    report['selection_basis'] = 'User selected Qwen3.8-27B on 2026-10-19 after reviewing the compatibility audit; recommendation above is the original audit recommendation, not the final project decision.'
    report['common_changes_needed_before_formal_run'] = [
        'Expose model dtype; loader currently hardcodes float16, not BF16',
        'Parameterize the 2B/32K runner and model-specific accuracy datasets',
        'Use gpu-submit instead of the old detached GPU admission launcher',
        'Verify actual SM120 torch/FLA/causal-conv1d kernels; do not reuse cu126 setup blindly',
        'Profile 256K clustering cost and CUDA prefill backend/peak memory',
        'Keep prompt tokens plus generated tokens within 262144 for native-context claims',
    ]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
