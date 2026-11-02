"""Opt-in CPU/CUDA activity attribution for the unoptimized Kimi reference."""
from contextlib import contextmanager, nullcontext
import gzip
import json
import time
from types import MethodType

import torch


def interval_union_us(intervals):
    total = 0.0
    end = None
    for start, stop in sorted(intervals):
        if stop < start:
            raise ValueError("Invalid activity interval")
        if end is None or start > end:
            total += stop - start
        elif stop > end:
            total += stop - end
        end = stop if end is None else max(end, stop)
    return total


class KimiActivityProfiler:
    def __init__(self, model, device, output_dir, emit, replay=False):
        self.model, self.device = model, device
        self.output_dir, self.emit = output_dir, emit
        self.replay = replay
        self.active = False
        self.h2d_bytes = self.d2h_bytes = self.key_tiles = 0
        self.originals = []
        for idx, layer in enumerate(model.model.layers):
            if model.config.layer_types[idx] == "linear_attention":
                self.wrap(layer.self_attn, "kda")
            category = "moe" if model.config.mlp_layer_types[idx] == "sparse" else "mlp_dense"
            self.wrap(layer.mlp, category)
            self.wrap(layer.input_layernorm, "norms")
            self.wrap(layer.post_attention_layernorm, "norms")
        self.wrap(model.model.embed_tokens, "embedding")
        self.wrap(model.lm_head, "lm_head")

    def scope(self, name):
        return torch.profiler.record_function("kimi/" + name) if self.active else nullcontext()

    def wrap(self, module, category):
        original = module.forward
        owner = self

        def forward(unused, *args, **kwargs):
            if not owner.active:
                return original(*args, **kwargs)
            with owner.scope(category):
                return original(*args, **kwargs)

        self.originals.append((module, original))
        module.forward = MethodType(forward, module)

    def transfer(self, direction, byte_count):
        if self.active and self.device.type == "cuda":
            if direction == "h2d":
                self.h2d_bytes += byte_count
                self.key_tiles += 1
            else:
                self.d2h_bytes += byte_count

    @contextmanager
    def capture(self, label, context_tokens, tokens):
        activities = [torch.profiler.ProfilerActivity.CPU]
        if self.device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
            torch.cuda.synchronize()
        profiler = torch.profiler.profile(activities=activities, record_shapes=False,
                                          with_stack=False, profile_memory=False)
        self.h2d_bytes = self.d2h_bytes = self.key_tiles = 0
        successful = False
        with profiler:
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            self.active = True
            try:
                with torch.profiler.record_function("kimi/_capture_window"):
                    yield
                    if self.device.type == "cuda":
                        torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                successful = True
            finally:
                self.active = False
        if not successful:
            return
        trace = self.output_dir / f"profile-{label}-{context_tokens}.json.gz"
        profiler.export_chrome_trace(str(trace))
        # New Kineto also emits CUDA user-annotation ranges spanning idle gaps.
        # Only physical kernel/copy/memset activities count as GPU busy time.
        with gzip.open(trace, "rt") as handle:
            trace_events = json.load(handle)["traceEvents"]
        window = next(e for e in trace_events if e.get("name") == "kimi/_capture_window"
                      and e.get("cat") == "user_annotation")
        start_us, end_us = window["ts"], window["ts"] + window["dur"]
        gpu_events = [e for e in trace_events if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
        gpu_intervals = [(max(e["ts"], start_us), min(e["ts"] + e["dur"], end_us))
                         for e in gpu_events if e["ts"] + e["dur"] > start_us and e["ts"] < end_us]
        busy_ms = interval_union_us(gpu_intervals) / 1000
        categories = []
        for event in profiler.key_averages():
            if (event.key.startswith("kimi/") and event.key != "kimi/_capture_window"
                    and "CPU" in str(event.device_type)):
                categories.append({"category": event.key.removeprefix("kimi/"),
                                   "calls": event.count,
                                   "cpu_inclusive_ms": event.cpu_time_total / 1000,
                                   "device_activity_ms": event.device_time_total / 1000})
        if self.device.type == "cuda" and not gpu_events:
            raise RuntimeError("CUPTI returned no CUDA activity; do not infer GPU bottlenecks")
        total_device_ms = sum(e["dur"] for e in gpu_events) / 1000
        attributed_ms = sum(e["device_activity_ms"] for e in categories)
        self.emit("activity_profile", label=label, context_tokens=context_tokens,
                  tokens=tokens, cache_replay=self.replay,
                  history_is_real_prefill=not self.replay, device_type=self.device.type,
                  wall_seconds_instrumented=elapsed, trace=str(trace),
                  h2d_bytes=self.h2d_bytes, d2h_bytes=self.d2h_bytes,
                  h2d_tile_pairs=self.key_tiles, gpu_activity_event_count=len(gpu_events),
                  gpu_activity_sum_ms=total_device_ms, gpu_busy_union_ms=busy_ms,
                  wall_without_gpu_activity_ms=max(0, elapsed * 1000 - busy_ms),
                  attributed_device_activity_ms=attributed_ms,
                  unattributed_device_activity_ms=total_device_ms - attributed_ms,
                  categories=sorted(categories, key=lambda x: -x["device_activity_ms"]),
                  caveats=["Profiler overhead included in instrumented wall time; use uninstrumented controls for TPS.",
                           "CPU scope duration includes synchronization waits; do not add CPU and device times.",
                           "CUDA activity durations are kernel/copy execution, not exclusive critical-path fractions.",
                           "Wall without GPU activity includes host work, launch gaps and profiler overhead; not pure Python cost."])

    def close(self):
        for module, original in self.originals:
            module.forward = original


def repeat_cpu_cache_for_replay(offload, length):
    """Fill physical CPU cache buffers from short real KV; not real long input."""
    for store in offload.stores.values():
        if not 0 < store.length <= length <= store.latent.shape[0]:
            raise ValueError("Invalid cache replay capacity")
        filled = store.length
        while filled < length:
            count = min(filled, length - filled)
            store.latent[filled:filled+count].copy_(store.latent[:count])
            store.shared[filled:filled+count].copy_(store.shared[:count])
            filled += count
        store.length = length
