"""Replay the archived trajectory. Only the target steps receive diagnostic timers."""
import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import inspect
import json
import os
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import torch
from bench import kimi_expanded_measure as frozen
from kvoffload import kimi_cpu_attention as cpu, kimi_split as split
from kvoffload.kimi_compact_index import CompactCapacityMicroBoundSelector as Selector

TARGET = "split-f1.0-s0.0-serial-p0"
EXPECTED = "968e29ef8a16138ac601177e0895fef632ff5cf22f23112a5fa352d82e4e7af0"


@contextmanager
def instrumentation():
    # Exclusive host wall time. No extra CUDA synchronization or per-tile fences.
    ns, calls, stack = Counter(), Counter(), []
    @contextmanager
    def section(label):
        entry = [perf_counter_ns(), 0]
        stack.append(entry)
        try:
            yield
        finally:
            elapsed = perf_counter_ns() - entry[0]
            stack.pop()
            ns[label] += elapsed - entry[1]
            calls[label] += 1
            if stack:
                stack[-1][1] += elapsed

    def measured(fn, name):
        def timed(*args, **kwargs):
            with section(name):
                return fn(*args, **kwargs)
        return timed

    original_runs = split._runs
    def runs(*args):
        it = original_runs(*args)
        while True:
            with section("scan_positions"):
                item = next(it, None)
            if item is None:
                return
            yield item

    with ExitStack() as ctx:
        for module, attr, label in [
                (Selector, "select_blocks", "select_blocks"),
                (split, "select_token_positions", "make_positions"),
                (split, "partition_positions", "partition"),
                (cpu, "validate_partition", "validate_within_partition"),
                (split, "validate_partition", "validate_again"),
                (split, "_partition_partial", "stream_tiles_and_attention")]:
            ctx.enter_context(patch.object(module, attr, measured(getattr(module, attr), label)))
        # Intercept the two calls to sort on the million ordered CPU positions.
        orig_sort = torch.Tensor.sort
        def sort(tensor, *args, **kwargs):
            if stack and tensor.device.type == "cpu" and tensor.numel() >= 1048544:
                with section("sort_partition_positions"):
                    return orig_sort(tensor, *args, **kwargs)
            return orig_sort(tensor, *args, **kwargs)
        ctx.enter_context(patch.object(torch.Tensor, "sort", sort))
        orig_unique = torch.Tensor.unique
        def unique(tensor, *args, **kwargs):
            if stack and tensor.device.type == "cpu" and tensor.numel() >= 1048544:
                with section("deduplicate_positions"):
                    return orig_unique(tensor, *args, **kwargs)
            return orig_unique(tensor, *args, **kwargs)
        ctx.enter_context(patch.object(torch.Tensor, "unique", unique))
        ctx.enter_context(patch.object(torch.Tensor, "unique", unique))
        ctx.enter_context(patch.object(split, "_runs", runs))
        yield ns, calls


def step_sample(forward, rep, step):
    if step not in (23, 30):
        return frozen.sample(forward)
    if rep in (1, 2, 5):
        with instrumentation() as (ns, calls):
            result = frozen.sample(forward)
        assert calls['sort_partition_positions'] == 14 and calls['deduplicate_positions'] == calls['select_blocks'] == 7, calls
        segments = {k: v / 1e6 for k, v in ns.items()}
        segments['remaining_forward_and_sync'] = result['ms'] - sum(segments.values())
        result.update(segments=segments, calls=dict(calls))
    print(json.dumps(dict(event="target", rep=rep, step=step, **result)), flush=True)
    return result


def main():
    p = Path.cwd()
    for tid in frozen.affinity_snapshot():
        os.sched_setaffinity(int(tid), {0})
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False

    def emit(event, **fields):
        if event == 'trajectory':
            assert fields['logits_sha256'] == EXPECTED
            print(json.dumps(dict(event=event, rep=fields['repeat'], logits_sha256=EXPECTED,
                                  total_ms=fields['total_ms'])), flush=True)
        elif event in ('case_started', 'model_loaded', 'kernel_preflight'):
            print(json.dumps(dict(event=event, **fields)), flush=True)

    source = inspect.getsource(frozen.measure)
    marker = 'timings.append(sample(forward))'
    assert source.count(marker) == 1
    source = source.replace(marker, 'timings.append(step_sample(forward, rep, step + 1))')
    # References and model inputs came from the audited run. Exclude the subsequent
    # baseline trace pass, which is unnecessary for this timing-only replay.
    start, end = source.index('        # Untimed matched'), source.index('    finally:\n        if prefetch')
    source = source[:start] + source[end:]
    namespace = dict(vars(frozen), step_sample=step_sample)
    exec(compile(source, '<diagnostic trajectory>', 'exec'), namespace)
    configs = [c for c in json.loads((p/'schedule-configs.json').read_text()) if c['name'] == TARGET]
    assert len(configs) == 1
    frozen.validate_config(configs[0], 1)
    args = argparse.Namespace(steps=32, repeats=6, seed=44104, index_format='bf16_exact', threads=1)
    model = frozen.load_model(Path('/home/group1/ece750-kimi-capacity/models/kimi-linear-bf16-e1df551'), emit)
    namespace['measure'](args, emit, model, p/'hold-1048544.pt', configs)


if __name__ == '__main__':
    main()
