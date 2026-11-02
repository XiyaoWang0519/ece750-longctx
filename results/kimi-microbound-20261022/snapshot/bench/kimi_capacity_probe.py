#!/usr/bin/env python3
"""Kimi BF16 single-GPU pilot. Submit CUDA runs through the course gpu-submit.

Run --cpu-smoke to exercise the full orchestration with a tiny random model.
Throughput measurement is opt-in and describes this reference implementation;
it is not a native-serving throughput or long-context quality result.
"""
import argparse
from collections import Counter
from contextlib import ExitStack, nullcontext
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import transformers
from transformers import AutoTokenizer, KimiLinearConfig, KimiLinearForCausalLM
from transformers.cache_utils import DynamicCache

from kvoffload.kimi_capacity import KimiCapacityOffload, install_fla_kda, install_reference_kda

MODEL_ID = "moonshotai/Kimi-Linear-48B-A3B-Instruct"
REVISION = "e1df551a447157d4658b573f9a695d57658590e9"
PROBE_OUTPUT = None


def emit(path, event, **fields):
    row = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "event": event, **fields}
    line = json.dumps(row, ensure_ascii=False, default=str)
    print(line, flush=True)
    with path.open("a") as handle:
        handle.write(line + "\n")


def memory(device):
    if device.type != "cuda":
        return {}
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    return {"allocated_bytes": torch.cuda.memory_allocated(),
            "reserved_bytes": torch.cuda.memory_reserved(),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "device_free_bytes": free, "device_total_bytes": total}


def decode_timing_report(latencies, wall_seconds, context_start, context_end, warmup_tokens):
    """Wall-clock batch-one generation, including synchronous CPU KV transfers."""
    if not latencies or wall_seconds <= 0 or any(x <= 0 for x in latencies):
        raise ValueError("Decode measurement needs positive wall time and token samples")
    if context_end - context_start != len(latencies):
        raise ValueError("Decode samples must cover the recorded context interval")
    ordered = sorted(latencies)

    def percentile(fraction):
        position = (len(ordered) - 1) * fraction
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        return (ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)) * 1000

    return {"batch_size": 1, "sampling": "greedy_fixed_count_eos_not_stopped",
            "warmup_tokens": warmup_tokens, "measured_tokens": len(latencies),
            "context_start_tokens": context_start, "context_end_tokens": context_end,
            "wall_seconds": wall_seconds, "tokens_per_second": len(latencies) / wall_seconds,
            "per_token_seconds": latencies,
            "latency_ms": {"mean": sum(latencies) / len(latencies) * 1000,
                           "p50": percentile(.5), "p95": percentile(.95),
                           "min": ordered[0] * 1000, "max": ordered[-1] * 1000},
            "includes": ["greedy token selection", "model forward", "CPU/GPU KV transfers",
                         "Python generation loop", "CUDA completion synchronization"],
            "excludes": ["checkpoint loading", "prefill", "warmup tokens", "tokenizer decoding",
                         "per-token memory sampling", "log writes", "after-loop state validation"],
            "scope": "BF16 Kimi Linear with this MLA CPU-offload reference; not native serving TPS"}


def kernel_preflight():
    from transformers.models.kimi_linear import modeling_kimi_linear as implementation
    from fla.ops.kda import chunk_kda, fused_recurrent_kda
    torch.manual_seed(12)
    q, k, v = [torch.randn(1, 67, 2, 128, device="cuda", dtype=torch.bfloat16) * .2 for _ in range(3)]
    g = -torch.rand_like(q).float() * .05
    beta = torch.rand(1, 67, 2, device="cuda", dtype=torch.float32)
    # Unwrap hub-dispatch fallback so the oracle is the native PyTorch recurrence.
    reference = implementation.recurrent_kimi_delta_attention
    while hasattr(reference, "__wrapped__"):
        reference = reference.__wrapped__
    expected, state_expected = reference(q.cpu(), k.cpu(), v.cpu(), g.cpu(), beta.cpu(),
                                         initial_state=None, output_final_state=True,
                                         use_qk_l2norm_in_kernel=True)
    pre, state = chunk_kda(q=q[:, :64].contiguous(), k=k[:, :64].contiguous(),
                           v=v[:, :64].contiguous(), g=g[:, :64].contiguous(),
                           beta=beta[:, :64].contiguous(), output_final_state=True,
                           use_qk_l2norm_in_kernel=True)
    tail, state = fused_recurrent_kda(q=q[:, 64:].contiguous(), k=k[:, 64:].contiguous(),
                                     v=v[:, 64:].contiguous(), g=g[:, 64:].contiguous(),
                                     beta=beta[:, 64:].contiguous(), initial_state=state,
                                     output_final_state=True, use_qk_l2norm_in_kernel=True)
    actual = torch.cat([pre, tail], dim=1).cpu()
    torch.testing.assert_close(actual.float(), expected.float(), atol=.003, rtol=.05)
    torch.testing.assert_close(state.cpu().float(), state_expected.float(), atol=.003, rtol=.05)
    return {"kda_output_max_abs": (actual.float() - expected.float()).abs().max().item(),
            "kda_state_max_abs": (state.cpu().float() - state_expected.float()).abs().max().item()}


def tiny_model():
    config = KimiLinearConfig(
        vocab_size=71, hidden_size=32, intermediate_size=48, num_hidden_layers=4,
        num_attention_heads=2, num_key_value_heads=2, kv_lora_rank=12,
        qk_nope_head_dim=8, qk_rope_head_dim=4, v_head_dim=8,
        linear_head_dim=8, linear_num_heads=2, linear_conv_kernel_dim=4,
        num_local_experts=4, num_experts_per_tok=2, moe_intermediate_size=12,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
        pad_token_id=0, eos_token_id=1, bos_token_id=2,
    )
    config._attn_implementation = "eager"
    return KimiLinearForCausalLM(config).float().eval()


def tiny_gpu_model():
    config = KimiLinearConfig(
        vocab_size=71, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=2, num_key_value_heads=2, kv_lora_rank=512,
        qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128,
        linear_head_dim=128, linear_num_heads=2, linear_conv_kernel_dim=4,
        num_local_experts=4, num_experts_per_tok=2, moe_intermediate_size=64,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
        pad_token_id=0, eos_token_id=1, bos_token_id=2,
    )
    config._attn_implementation = "sdpa"
    model = KimiLinearForCausalLM(config).to(device="cuda:0", dtype=torch.bfloat16).eval()
    for layer in model.model.layers:
        gate = getattr(layer.self_attn, "forget_gate", None)
        if gate is not None:
            gate.A_log.data = gate.A_log.data.float()
            gate.dt_bias.data = gate.dt_bias.data.float()
    return model


def gpu_model_preflight():
    """Check native BF16 MoE/conv/SDPA plus the adapter before loading 98 GB."""
    model = tiny_gpu_model()
    config = model.config
    ids = torch.randint(3, 71, (1, 19), device="cuda:0")
    dense = model(ids, use_cache=False).logits
    offload = KimiCapacityOffload(model, 19, query_tile=3, key_tile=7)
    cache = DynamicCache(config=config)
    outputs = []
    try:
        start = 0
        for count in [13, 3, 1, 1, 1]:
            outputs.append(model(ids[:, start:start+count], past_key_values=cache,
                                 position_ids=torch.arange(start, start+count, device="cuda:0").view(1, -1),
                                 attention_mask={"full_attention": None, "linear_attention": None},
                                 use_cache=True).logits)
            start += count
        actual = torch.cat(outputs, dim=1)
        torch.testing.assert_close(actual.float(), dense.float(), atol=.03, rtol=.05)
        return {"tiny_bf16_model_max_abs": (actual.float() - dense.float()).abs().max().item()}
    finally:
        offload.close()


@torch.inference_mode()
def main():
    global PROBE_OUTPUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--text", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lengths", default="4096,32768,131072,262144,524288,786432,1048576")
    parser.add_argument("--prefill-chunk", type=int, default=512)
    parser.add_argument("--query-tile", type=int, default=64)
    parser.add_argument("--key-tile", type=int, default=8192)
    parser.add_argument("--decode-backend", choices=["expanded", "absorbed"], default="expanded")
    parser.add_argument("--decode-steps", type=int, default=32)
    parser.add_argument("--measure-decode", action="store_true")
    parser.add_argument("--decode-warmup", type=int, default=16)
    parser.add_argument("--profile-decode", action="store_true")
    parser.add_argument("--profile-prefill", action="store_true")
    parser.add_argument("--profile-tokens", type=int, default=2)
    parser.add_argument("--profile-replay", action="store_true",
                        help="Repeat short real CPU KV to target length; diagnostic only, never a 1M pass")
    parser.add_argument("--replay-seed-tokens", type=int, default=512)
    parser.add_argument("--progress-seconds", type=int, default=60)
    parser.add_argument("--cpu-smoke", action="store_true")
    parser.add_argument("--gpu-smoke", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--oracle-only", action="store_true")
    parser.add_argument("--sdpa-math", action="store_true",
                        help="Use native FP32-accumulating SDPA math as the numerical oracle")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise ValueError("Choose a fresh output file; do not mix probe runs")
    PROBE_OUTPUT = args.output
    device = torch.device("cpu" if args.cpu_smoke else "cuda:0")
    if args.cpu_smoke and args.gpu_smoke:
        raise ValueError("Choose CPU or GPU smoke, not both")
    lengths = [int(x) for x in args.lengths.split(",")]
    if sorted(set(lengths)) != lengths or any(x <= args.decode_steps for x in lengths):
        raise ValueError("Lengths must be increasing, unique, and larger than decode steps")
    if min(args.prefill_chunk, args.query_tile, args.key_tile, args.decode_steps) < 1:
        raise ValueError("Chunk, tile and decode sizes must be positive")
    if args.measure_decode and not 0 <= args.decode_warmup < args.decode_steps:
        raise ValueError("Decode warmup must be nonnegative and leave measured tokens")
    profiling = args.profile_decode or args.profile_prefill
    if profiling and args.measure_decode:
        raise ValueError("Profiled timing cannot be mixed into uninstrumented TPS")
    if profiling and not 0 < args.profile_tokens < args.decode_steps - args.decode_warmup:
        raise ValueError("Leave uninstrumented decode controls after warmup and before profile tokens")
    if args.profile_replay and (not profiling or len(lengths) != 1 or args.replay_seed_tokens < 1):
        raise ValueError("Cache replay needs profiling, one target and a positive seed length")
    torch.set_num_threads(min(12, os.cpu_count() or 1))
    torch.manual_seed(17)
    if device.type == "cuda":
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Expected exactly one visible CUDA GPU from gpu-submit")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        if args.sdpa_math:
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_cudnn_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
    emit(args.output, "started", model_id=MODEL_ID, revision=REVISION,
         cpu_smoke=args.cpu_smoke, gpu_smoke=args.gpu_smoke,
         host=platform.node(), torch=torch.__version__,
         transformers=transformers.__version__, args=vars(args),
         cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
         gpu_name=torch.cuda.get_device_name() if device.type == "cuda" else None,
         memory=memory(device))
    if device.type == "cuda":
        result = kernel_preflight()
        emit(args.output, "kernel_preflight_passed", **result)
        install_fla_kda()
        emit(args.output, "gpu_model_preflight_passed", **gpu_model_preflight())
        gc.collect()
        torch.cuda.empty_cache()
    if args.preflight_only:
        emit(args.output, "preflight_only_complete")
        return

    if args.cpu_smoke or args.gpu_smoke:
        if args.cpu_smoke:
            install_reference_kda()
        model = tiny_model() if args.cpu_smoke else tiny_gpu_model()
        corpus = torch.randint(3, 71, (257,), dtype=torch.long)
        tokenizer = None
    else:
        if args.model_dir is None or args.text is None:
            raise ValueError("Provide a pinned local checkpoint and input text")
        manifest = json.loads((args.model_dir / "capacity_snapshot.json").read_text())
        if manifest["repo_id"] != MODEL_ID or manifest["revision"] != REVISION:
            raise ValueError("Checkpoint identity/revision mismatch")
        for filename, expected in manifest["metadata_sha256"].items():
            actual = hashlib.sha256((args.model_dir / filename).read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f"Checkpoint metadata changed: {filename}")
        # Preserve the checkpoint's FP32 decay parameters; every matrix stays BF16.
        KimiLinearForCausalLM._keep_in_fp32_modules_strict = ["A_log", "dt_bias"]
        emit(args.output, "checkpoint_loading_started", directory=str(args.model_dir))
        model, info = KimiLinearForCausalLM.from_pretrained(
            args.model_dir, dtype=torch.bfloat16, device_map={"": "cpu"},
            attn_implementation="sdpa", output_loading_info=True,
        )
        if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError(f"Checkpoint loading mismatch: {info}")
        emit(args.output, "checkpoint_cpu_loaded", experts_implementation=model.config._experts_implementation)
        model = model.eval().to(device)
        tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
        data = args.text.read_bytes()
        corpus = torch.tensor(tokenizer.encode(data.decode("utf-8")), dtype=torch.long)
        emit(args.output, "input", source=str(args.text), sha256=hashlib.sha256(data).hexdigest(),
             corpus_tokens=corpus.numel(), repetition_if_needed=True)
    if corpus.numel() == 0 or lengths[-1] > model.config.max_position_embeddings:
        raise ValueError("Empty input or requested total tokens exceed official context")
    bad_devices = [n for n, p in list(model.named_parameters()) + list(model.named_buffers())
                   if p.device != device]
    bad_dtypes = [n for n, p in model.named_parameters()
                  if device.type == "cuda" and p.dtype != (
                      torch.float32 if n.endswith(("A_log", "dt_bias")) else torch.bfloat16)]
    if bad_devices or bad_dtypes:
        raise ValueError(f"Weights must remain resident and unquantized: {bad_devices[:5]}, {bad_dtypes[:5]}")
    emit(args.output, "weights_loaded", parameter_count=sum(p.numel() for p in model.parameters()),
         parameter_bytes=sum(p.numel() * p.element_size() for p in model.parameters()),
         buffer_elements=sum(p.numel() for p in model.buffers()),
         buffer_bytes=sum(p.numel() * p.element_size() for p in model.buffers()),
         parameter_dtypes=dict(Counter(str(p.dtype) for p in model.parameters())),
         memory=memory(device))

    # Whole-model short-context oracle before patching MLA.
    check_ids = corpus[:min(257, corpus.numel(), lengths[-1])].view(1, -1).to(device)
    captured_mla = {}

    def capture_mla(idx):
        def hook(module, inputs, kwargs, output):
            hidden = kwargs.get("hidden_states", inputs[0] if inputs else None)
            captured_mla[idx] = (hidden.detach().cpu(), output[0].detach().cpu())
        return hook

    handles = [layer.self_attn.register_forward_hook(capture_mla(idx), with_kwargs=True)
               for idx, layer in enumerate(model.model.layers)
               if model.config.layer_types[idx] == "full_attention"]
    dense = model(check_ids, use_cache=False, logits_to_keep=1).logits.float().cpu()
    for handle in handles:
        handle.remove()
    # Isolate ordinary BF16/KDA chunking sensitivity from offload differences.
    # Use an explicit bottom-right causal mask for non-square cached attention.
    native_cache = DynamicCache(config=model.config)
    for start in range(0, check_ids.shape[1], 97):
        part = check_ids[:, start:start+97]
        end = start + part.shape[1]
        positions = torch.arange(start, end, device=device).view(1, -1)
        visible = torch.arange(end, device=device).view(1, -1) <= positions.transpose(0, 1)
        mask = torch.zeros(1, 1, part.shape[1], end, device=device, dtype=model.dtype)
        mask.masked_fill_(~visible, torch.finfo(model.dtype).min)
        native_chunked = model(part, past_key_values=native_cache, position_ids=positions,
                               attention_mask={"full_attention": mask, "linear_attention": None},
                               use_cache=True, logits_to_keep=1).logits.float().cpu()
    del native_cache, mask
    offload = KimiCapacityOffload(model, lengths[-1], args.query_tile, args.key_tile,
                                 decode_backend=args.decode_backend)
    emit(args.output, "attention_backend", decode_backend=args.decode_backend,
         prefill_backend="expanded_exact_reference", all_history_attended=True)
    # Validate the multi-key-tile path on every real MLA layer, using identical
    # inputs so MoE routing discontinuities cannot hide a component error.
    component_results = []
    offload.query_tile, offload.key_tile = 64, 64
    for idx, (hidden, expected) in captured_mla.items():
        actual_component = model.model.layers[idx].self_attn(
            hidden.to(device), attention_mask=None,
            past_key_values=DynamicCache(config=model.config),
            position_ids=torch.arange(hidden.shape[1], device=device).view(1, -1))[0].float().cpu()
        torch.testing.assert_close(actual_component, expected.float(), atol=.03, rtol=.05)
        relative = (torch.linalg.vector_norm(actual_component - expected.float()) /
                    torch.linalg.vector_norm(expected.float()).clamp_min(1e-12)).item()
        if relative > .01:
            raise RuntimeError(f"MLA multi-tile component mismatch at layer {idx}: {relative}")
        component_results.append({"layer": idx,
                                  "max_abs": (actual_component - expected.float()).abs().max().item(),
                                  "relative_l2": relative})
    emit(args.output, "mla_multitile_components_passed", comparisons=component_results,
         query_tile=64, key_tile=64, tokens=check_ids.shape[1])
    offload.clear()
    offload.query_tile, offload.key_tile = args.query_tile, args.key_tile
    del captured_mla, actual_component, expected, hidden
    cache = DynamicCache(config=model.config)

    def forward(ids, start):
        positions = torch.arange(start, start + ids.shape[1], device=device).view(1, -1)
        return model(ids.to(device), past_key_values=cache, position_ids=positions,
                     attention_mask={"full_attention": None, "linear_attention": None},
                     use_cache=True, logits_to_keep=1).logits

    offload_whole = forward(check_ids, 0).float().cpu()
    del cache
    offload.clear()
    cache = DynamicCache(config=model.config)
    for start in range(0, check_ids.shape[1], 97):
        actual = forward(check_ids[:, start:start+97], start)
    actual = actual.float().cpu()

    def comparison(left, right):
        return {"max_abs": (left - right).abs().max().item(),
                "relative_l2": (torch.linalg.vector_norm(left - right) /
                                torch.linalg.vector_norm(right).clamp_min(1e-12)).item(),
                "top1_same": torch.equal(left.argmax(-1), right.argmax(-1)),
                "finite": bool(torch.isfinite(left).all() and torch.isfinite(right).all())}

    comparisons = {"native_chunked_vs_whole": comparison(native_chunked, dense),
                   "offload_whole_vs_native_whole": comparison(offload_whole, dense),
                   "offload_chunked_vs_native_chunked": comparison(actual, native_chunked),
                   "offload_chunked_vs_native_whole": comparison(actual, dense)}
    emit(args.output, "oracle_comparisons", comparisons=comparisons)
    max_allowed = .2 if device.type == "cuda" else 2e-5
    for name in ("offload_whole_vs_native_whole", "offload_chunked_vs_native_chunked"):
        result = comparisons[name]
        if not result['finite'] or result['max_abs'] > max_allowed or result['relative_l2'] > .01 or not result['top1_same']:
            raise RuntimeError(f"Dense/offload oracle failed ({name}): {result}")
    emit(args.output, "dense_oracle_passed", comparisons=comparisons,
         validation_tokens=check_ids.shape[1])
    del cache, check_ids, dense, actual, native_chunked, offload_whole
    offload.clear()
    if args.oracle_only:
        emit(args.output, "oracle_only_complete", real_checkpoint_1M_pass=False)
        return
    cache = DynamicCache(config=model.config)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    length = 0
    corpus_offset = 0
    last_progress = time.monotonic()
    started = last_progress
    completed = []
    diagnostics = None
    if profiling:
        from kvoffload.kimi_profiling import KimiActivityProfiler, repeat_cpu_cache_for_replay
        diagnostics = KimiActivityProfiler(model, device, args.output.parent,
                                          lambda event, **fields: emit(args.output, event, **fields),
                                          replay=args.profile_replay)
        offload.diagnostics = diagnostics
    if args.profile_replay:
        seed_tokens = min(args.replay_seed_tokens, lengths[-1] - args.decode_steps)
        indices = torch.arange(seed_tokens) % corpus.numel()
        logits = forward(corpus[indices].view(1, -1), 0)
        repeat_cpu_cache_for_replay(offload, lengths[-1] - args.decode_steps)
        length = lengths[-1] - args.decode_steps
        corpus_offset = seed_tokens
        emit(args.output, "cache_shape_replayed", real_input_tokens=seed_tokens,
             replayed_cache_tokens=length, kda_state_source_tokens=seed_tokens,
             real_1M_history=False,
             limitations="Physical CPU KV buffers repeat short real latents; KDA states are from short input. Kernel-shape diagnostic, not long-context inference evidence.")
    for target in lengths:
        stage_started = time.monotonic()
        # Milestones share one continuously growing cache. Each includes the
        # earlier milestone's generated tokens; this is logged, not independent runs.
        while length < target - args.decode_steps:
            count = min(args.prefill_chunk, target - args.decode_steps - length)
            indices = torch.arange(corpus_offset, corpus_offset + count) % corpus.numel()
            capture = (diagnostics.capture("prefill", length + count, count)
                       if args.profile_prefill and length + count == target - args.decode_steps
                       else nullcontext())
            with capture:
                logits = forward(corpus[indices].view(1, -1), length)
            length += count
            corpus_offset += count
            if time.monotonic() - last_progress >= args.progress_seconds:
                emit(args.output, "prefill_progress", tokens=length, target=target,
                     elapsed_seconds=time.monotonic() - started, memory=memory(device))
                last_progress = time.monotonic()
        generated = []
        decode_memory = []
        decode_latencies = []
        timed_logits = []
        decode_wall_start = None
        decode_wall_end = None
        decode_context_start = None
        control_latencies = []
        if args.measure_decode:
            decode_memory.append(memory(device))
        with ExitStack() as capture_stack:
            for step in range(args.decode_steps):
                if args.profile_decode and step == args.decode_steps - args.profile_tokens:
                    capture_stack.enter_context(diagnostics.capture("decode", target, args.profile_tokens))
                timed_step = args.measure_decode and step >= args.decode_warmup
                control_step = (diagnostics is not None and step >= args.decode_warmup
                                and not diagnostics.active)
                # Check outside the measured loop; final logits/states are also checked.
                if not timed_step and not torch.isfinite(logits).all():
                    raise RuntimeError("Non-finite logits during decode")
                if args.measure_decode and step == args.decode_warmup:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    decode_context_start = length
                    decode_wall_start = time.perf_counter()
                if timed_step or control_step:
                    step_started = time.perf_counter()
                    if timed_step:
                        timed_logits.append(logits)
                token = logits.argmax(dim=-1)
                generated.append(token.item())
                logits = forward(token, length)
                length += 1
                if timed_step or control_step:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    decode_wall_end = time.perf_counter()
                    duration = decode_wall_end - step_started
                    if timed_step:
                        decode_latencies.append(duration)
                    else:
                        control_latencies.append(duration)
                if not args.measure_decode and not (diagnostics is not None and diagnostics.active):
                    decode_memory.append(memory(device))
        if args.measure_decode:
            decode_memory.append(memory(device))
            if any(not torch.isfinite(sample).all() for sample in timed_logits):
                raise RuntimeError("Non-finite logits in measured decode interval")
            del timed_logits
        if offload.length != target or length != target or not torch.isfinite(logits).all():
            raise RuntimeError("Incomplete history or non-finite final logits")
        for idx, layer in enumerate(cache.layers):
            states = getattr(layer, "recurrent_states", {})
            if isinstance(states, dict):
                states = states.values()
            elif isinstance(states, torch.Tensor):
                states = [states]
            elif states is None:
                states = []
            for state in states:
                if not torch.isfinite(state).all():
                    raise RuntimeError(f"Non-finite KDA state at layer {idx}")
                if state.device != device or state.dtype != torch.float32:
                    raise RuntimeError("KDA state must stay FP32 on the model device")
        if args.measure_decode:
            report = decode_timing_report(decode_latencies, decode_wall_end - decode_wall_start,
                                          decode_context_start, length, args.decode_warmup)
            emit(args.output, "decode_tps_measured", total_tokens=target,
                 cpu_smoke=args.cpu_smoke, input_context_tokens=target - args.decode_steps,
                 memory_sampling="before_and_after_only", **report)
        if diagnostics is not None:
            emit(args.output, "profile_uninstrumented_controls", total_tokens=target,
                 cache_replay=args.profile_replay, steps=len(control_latencies),
                 per_token_seconds=control_latencies,
                 mean_seconds_per_token=sum(control_latencies) / len(control_latencies))
        row = {"total_tokens": target, "cumulative_text_tokens": corpus_offset,
               "decode_steps": args.decode_steps, "generated_token_ids": generated,
               "generated_text": tokenizer.decode(generated) if tokenizer else None,
               "stage_seconds": time.monotonic() - stage_started,
               "elapsed_seconds": time.monotonic() - started,
               "cpu_kv_allocated_bytes": offload.cpu_allocated_bytes,
               "memory": memory(device), "decode_memory": decode_memory}
        emit(args.output, "milestone_passed", **row)
        completed.append(target)
    # CPU smoke can never claim a real 1M CUDA pass.
    emit(args.output, "probe_complete", completed_lengths=completed,
         real_checkpoint_1M_pass=(not args.cpu_smoke and not args.gpu_smoke
                                  and not args.profile_replay and 1048576 in completed),
         cache_replay=args.profile_replay,
         limitations=["Capacity/numerical stability only, not long-context task accuracy or speedup.",
                      "Milestones continue one cache, interleaving corpus prefill and greedy decode.",
                      "All MLA tokens attended; no sparse retrieval, KV quantization, or weight offload."])
    if diagnostics is not None:
        diagnostics.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        if PROBE_OUTPUT is not None:
            emit(PROBE_OUTPUT, "probe_failed", error_type=type(exc).__name__, error=str(exc),
                 traceback=traceback.format_exc())
        traceback.print_exc()
        raise SystemExit(1)
