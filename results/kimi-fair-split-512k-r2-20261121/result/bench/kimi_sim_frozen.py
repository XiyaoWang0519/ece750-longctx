"""Frozen real-model state capture and continuous decode profiling.

All diagnostic callbacks are outside timed trajectories. No kernel changes.
Archives contain tensor/plain-data trees and load with weights_only=True.
"""
import argparse
import copy
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from bench.kimi_sim_profile import load_model, sample, stats, affinity_snapshot
from kvoffload.kimi_capacity import CpuLatents, KimiCapacityOffload
from kvoffload.kimi_cpu_attention import select_token_positions
from kvoffload.kimi_microbound_capacity import CapacityMicroBoundSelector
from kvoffload.kimi_split import _runs

VARIANTS = [(f, s) for f in (.1, 1.) for s in (0., .25, 1.)]
WORKLOADS = [('train4k', 4096, 30000, 'train'), ('train16k', 16384, 160000, 'train'),
             ('hold8k', 8192, None, 'holdout'), ('hold12k', 12288, 300000, 'holdout')]
LONG_WORKLOADS = [('train32k',32768,30000,'train'),('train128k',131072,500000,'train'),
                  ('hold64k',65536,1600000,'holdout')]


def tree_copy(value, device):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device, copy=True)
    if isinstance(value, torch.device):
        return torch.device(device)
    if isinstance(value, dict):
        return {k: tree_copy(v, device) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(tree_copy(v, device) for v in value)
    if value is None or isinstance(value, (bool, int, float, str, torch.dtype)):
        return value
    raise TypeError(f'Unserializable cache field: {type(value)}')


def tensor_hash(t):
    t = t.detach().cpu().contiguous()
    return hashlib.sha256(str((str(t.dtype), list(t.shape))).encode() + t.view(torch.uint8).numpy().tobytes()).hexdigest()


def tree_hashes(value, prefix=''):
    result = {}
    if isinstance(value, torch.Tensor):
        result[prefix] = tensor_hash(value)
    elif isinstance(value, dict):
        for k, v in value.items():
            result.update(tree_hashes(v, f'{prefix}/{k}'))
    elif isinstance(value, (list, tuple)):
        for k, v in enumerate(value):
            result.update(tree_hashes(v, f'{prefix}/{k}'))
    return result


def geometry(positions, share, tile=4096):
    cut = int(len(positions) * share)
    result = {'selected': len(positions), 'mixed': int(0 < cut < len(positions))}
    for device, pos in [('cpu', positions[:cut]), ('gpu', positions[cut:])]:
        lengths = [b-a for a, b in _runs(pos)]
        result.update({device+'_tokens': len(pos), device+'_runs': len(lengths),
                       device+'_tiles': sum((n+tile-1)//tile for n in lengths)})
    return result


def freeze_prefix(cache, adapter, selector, ids, n):
    return dict(n=n, ids=ids.cpu(), cache=[tree_copy(vars(layer), 'cpu') for layer in cache.layers],
                stores={i: dict(latent=s.latent[:n].clone(), shared=s.shared[:n].clone())
                        for i, s in adapter.stores.items()}, selector=tree_copy(selector.cpu_states, 'cpu'))


def restore_prefix(snapshot, model, adapter, selector):
    from transformers.cache_utils import DynamicCache
    cache = DynamicCache(config=model.config)
    assert len(cache.layers) == len(snapshot['cache'])
    for layer, state in zip(cache.layers, snapshot['cache']):
        layer.__dict__.update(tree_copy(state, 'cuda'))
    n = snapshot['n']
    for idx, state in snapshot['stores'].items():
        if idx not in adapter.stores:
            adapter.stores[idx] = CpuLatents(adapter.capacity, state['latent'].shape[1],
                                           state['shared'].shape[1], state['latent'].dtype, True)
        store = adapter.stores[idx]
        store.latent[:n].copy_(state['latent']); store.shared[:n].copy_(state['shared']); store.length = n
    if not selector.device_index:
        selector.cpu_states = tree_copy(snapshot['selector'], 'cpu'); selector.promote('cuda')
    else:
        selector.restore_device_index()
    adapter.split_stats.clear()
    return cache


def compare(a, b):
    return dict(bit_equal=torch.equal(a, b), max_abs=float((a.float()-b.float()).abs().max()),
                relative_l2=float((a.float()-b.float()).norm()/a.float().norm().clamp_min(1e-30)))


@torch.inference_mode()
def run_workload(args, emit, model, spec, snapshot=None):
    from transformers import AutoTokenizer
    from transformers.cache_utils import DynamicCache
    name, n, offset, dataset = spec
    steps = args.steps
    selector = CapacityMicroBoundSelector(n+steps, fraction=.1)
    adapter = KimiCapacityOffload(model, n+steps, query_tile=256, key_tile=4096,
                                  decode_backend='split', decode_key_tile=4096, selector=selector)
    if snapshot is None:
        tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
        if offset is None:
            text = '\n'.join(f'Experiment {i}: sample S{i%79}; temperature {18+i%17} C; '
                             f'pressure {980+i%43} hPa; measurement {(i*37)%1009}; '
                             f'record retained for comparison with experiment {max(0,i-3)}.' for i in range(3000))
            tokens = tokenizer.encode(text, add_special_tokens=False)[:n+steps]
        else:
            text = args.corpus.read_text()
            tokens = tokenizer.encode(text[offset:offset+max(180000,8*(n+steps))], add_special_tokens=False)[:n+steps]
        assert len(tokens) == n+steps
        ids = torch.tensor(tokens, device='cuda')[None]
    else:
        ids = snapshot['ids'].cuda()
    def forward(start, cache, token=None):
        return model(ids[:, start:start+1] if token is None else token, past_key_values=cache,
                     use_cache=True, logits_to_keep=1, position_ids=torch.tensor([[start]], device='cuda'),
                     attention_mask={'full_attention': None, 'linear_attention': None}).logits
    if snapshot is None:
        cache = DynamicCache(config=model.config)
        begin = time.monotonic()
        for a in range(0, n, 512):
            model(ids[:, a:a+512], past_key_values=cache, use_cache=True, logits_to_keep=1,
                  position_ids=torch.arange(a, a+512, device='cuda')[None],
                  attention_mask={'full_attention': None, 'linear_attention': None})
        torch.cuda.synchronize()
        snapshot = freeze_prefix(cache, adapter, selector, ids, n)
        snapshot['hashes'] = tree_hashes(snapshot)
        torch.save(snapshot, args.artifacts/(name+'-prefix.pt'))
        emit('prefix_captured', workload=name, dataset=dataset, seconds=time.monotonic()-begin,
             hashes=snapshot['hashes'], input_ids=ids.cpu().tolist())
    assert tree_hashes({k:v for k,v in snapshot.items() if k != 'hashes'}) == snapshot['hashes']
    emit('prefix_verified', workload=name, dataset=dataset, hashes=snapshot['hashes'])
    outputs = {}; repeat_checks = []
    # Deliberately do not collect holdout latency in the capture/calibration process.
    if args.mode == 'validate' or dataset == 'train':
        rng = random.Random(args.seed+n)
        for rep in range(-1, args.repeats):
            variants = list(VARIANTS); rng.shuffle(variants)
            for fraction, share in variants:
                cache = restore_prefix(snapshot, model, adapter, selector)
                selector.fraction = fraction; adapter.split_cpu_share = share
                timings = []; logits = []
                for step in range(steps):
                    result = []
                    timings.append(sample(lambda: result.append(forward(n+step, cache))))
                    logits.append(result[0].detach())
                assert adapter.length == n+steps
                logits = torch.cat(logits, 1).cpu()
                assert torch.isfinite(logits).all()
                key = f'{fraction}/{share}'
                if key in outputs:
                    repeat_checks.append(dict(variant=key, repeat=rep, **compare(outputs[key], logits)))
                outputs[key] = logits
                if rep >= 0:
                    emit('trajectory', workload=name, dataset=dataset, n=n, variant=key, repeat=rep,
                         samples=timings, total_ms=sum(t['ms'] for t in timings),
                         top1=logits.argmax(-1).tolist(), logits_sha256=tensor_hash(logits))
        torch.save(outputs, args.output.parent/(name+'-logits.pt'))
        emit('within_process_numerics', workload=name, comparisons=repeat_checks)
    # Diagnostic replay captures actual per-step selection and MoE routes, outside timing.
    import kvoffload.kimi_split as split
    original = split.split_decode
    mla = sorted(adapter.originals)
    frozen_paths = []
    for fraction, share in VARIANTS:
        cache = restore_prefix(snapshot, model, adapter, selector)
        selector.fraction = fraction; adapter.split_cpu_share = share
        rows = []; routes = []; handles = []; step = 0
        for layer_idx, layer in enumerate(model.model.layers):
            if hasattr(layer.mlp, 'gate'):
                def hook(module, inputs, output, idx=layer_idx):
                    routes.append(dict(step=step, layer=idx, experts=output[2].detach().cpu().tolist()))
                handles.append(layer.mlp.gate.register_forward_hook(hook))
        def captured(module, query, storage, key_tile=4096, cpu_share=0., selector=None, stats=None, **kwargs):
            blocks = selector.select_blocks(module, query, storage)
            positions = select_token_positions(storage.length, blocks, selector.block_size)
            result = original(module, query, storage, key_tile, cpu_share, stats=stats,
                              selected_positions=positions)
            rows.append(dict(step=step, layer=module.layer_idx, blocks=list(blocks),
                             geometry=geometry(positions, share), query_sha256=tensor_hash(query)))
            if args.mode == 'capture' and share == 0 and step in (0, steps-1) and module.layer_idx in (mla[0], mla[-1]):
                state = dict(query=query.cpu(), latent=storage.latent[:storage.length].clone(),
                             shared=storage.shared[:storage.length].clone(), positions=positions,
                             weight=module.kv_b_proj.weight.detach().cpu(), reference_output=result.cpu(),
                             config={k:getattr(module,k) for k in ('num_heads','kv_lora_rank','qk_nope_head_dim',
                                                                 'qk_rope_head_dim','v_head_dim','scaling','layer_idx')},
                             workload=name, dataset=dataset, step=step, fraction=fraction)
                state['hashes'] = tree_hashes(state)
                path = args.artifacts/f'{name}-f{fraction}-s{step}-l{module.layer_idx}.pt'
                torch.save(state, path); frozen_paths.append(path.name)
            return result
        split.split_decode = captured
        try:
            diagnostic_logits = []
            for step in range(steps): diagnostic_logits.append(forward(n+step, cache))
            diagnostic_logits = torch.cat(diagnostic_logits, 1).cpu()
        finally:
            split.split_decode = original
            for h in handles: h.remove()
        emit('diagnostic', workload=name, dataset=dataset, n=n, variant=f'{fraction}/{share}',
             selections=rows, routes=routes, comparison=compare(outputs[f'{fraction}/{share}'], diagnostic_logits)
             if outputs else None, logits_sha256=tensor_hash(diagnostic_logits))
    if frozen_paths: emit('frozen_layers', workload=name, paths=frozen_paths)
    # Distinct free-running generation control: no fixed-token throughput claims.
    if args.mode == 'validate' and dataset == 'holdout':
        for share in (0., .25, 1.):
            cache = restore_prefix(snapshot, model, adapter, selector)
            selector.fraction = .1; adapter.split_cpu_share = share
            token = ids[:, n:n+1]; generated = []; timings = []
            for step in range(steps):
                result = []
                timings.append(sample(lambda: result.append(forward(n+step, cache, token))))
                token = result[0][:, -1].argmax(-1)[:, None]; generated.append(int(token.item()))
                if generated[-1] == model.config.eos_token_id: break
            emit('greedy_control', workload=name, share=share, generated=generated, samples=timings,
                 scope='bounded free-running workload control, not answer-quality evaluation')
    adapter.close(); del cache, snapshot
    torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['capture','validate'], required=True)
    p.add_argument('--model-dir', type=Path, required=True); p.add_argument('--corpus', type=Path, required=True)
    p.add_argument('--artifacts', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--repeats', type=int, default=6); p.add_argument('--steps', type=int, default=16)
    p.add_argument('--seed', type=int, default=2718)
    p.add_argument('--envelope',choices=['short','long'],default='short')
    args = p.parse_args()
    assert args.repeats >= 6 and args.steps == 16
    args.artifacts.mkdir(parents=True, exist_ok=True); args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4); torch.set_num_interop_threads(1); torch.backends.cuda.matmul.allow_tf32=False
    with args.output.open('x') as f:
        def emit(event, **fields):
            f.write(json.dumps(dict(event=event, time=time.time(), **fields))+'\n'); f.flush()
        emit('started', args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
             parallel_info=torch.__config__.parallel_info(), affinity=affinity_snapshot())
        try:
            model = load_model(args.model_dir, emit)
            for spec in WORKLOADS if args.envelope=='short' else LONG_WORKLOADS:
                snapshot = torch.load(args.artifacts/(spec[0]+'-prefix.pt'), weights_only=True) if args.mode=='validate' else None
                run_workload(args, emit, model, spec, snapshot)
            emit('complete')
        except Exception as ex:
            emit('failed', error=repr(ex)); raise

if __name__ == '__main__': main()
