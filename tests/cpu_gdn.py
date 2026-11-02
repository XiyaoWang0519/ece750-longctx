"""Select reference GDN functions in CPU-only test processes, even with CUDA extras installed."""
import inspect


def force_cpu_gdn():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as modeling
    for name in ('causal_conv1d_fn', 'causal_conv1d_update',
                 'torch_chunk_gated_delta_rule', 'torch_recurrent_gated_delta_rule'):
        setattr(modeling, name, inspect.unwrap(getattr(modeling, name)))
