"""Local, training-trace-only FIFO workload simulation using frozen cost models.

No fitting, GPU access, independent data, or automatic backend recommendations.
Whole-model costs already include internal CPU/GPU overlap and prefetch effects.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any

from analysis.kimi_concurrent_simulator import prediction
from analysis.kimi_expanded_simulator import family, schedule_features
from analysis.kimi_expanded_prefill_simulator import (
    point as prefill_point, prediction as prefill_prediction,
    upload_point, predict_upload,
)
from analysis.kimi_sim_predict import block_geometry

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUNDLE = ROOT / "results/kimi-step-repair-v2/result/models.json"
LAYERS = {3, 7, 11, 15, 19, 23, 26}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def integer(value: Any, label: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f'{label} must be an integer >= {minimum}')
    return value


def nonnegative(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{label} must be a finite nonnegative number')
    if not math.isfinite(value) or value < 0:
        raise ValueError(f'{label} must be a finite nonnegative number')
    return float(value)


def fields(obj: dict, required: set, optional: set = frozenset()) -> None:
    if not isinstance(obj, dict) or not required <= obj.keys() or obj.keys() - required - optional:
        raise ValueError(f'Expected fields {sorted(required)}, optional {sorted(optional)}')


@dataclass(frozen=True)
class Operation:
    phase: str
    p50_ms: float
    p95_ms: float
    details: dict

    def __post_init__(self):
        if not all(math.isfinite(x) and x > 0 for x in (self.p50_ms, self.p95_ms)):
            raise ValueError('Predicted costs must be finite and positive')
        if self.p95_ms < self.p50_ms:
            raise ValueError('p95 cost below p50')


@dataclass(frozen=True)
class RequestPlan:
    request_id: str
    arrival_ms: float
    operations: tuple[Operation, ...]
    provenance: dict


POSITION_CONFIG = dict(name='split-f1.0-s0.0-serial-p0', backend='split', fraction=1.0,
                       share=0.0, execution='serial', prefetch=False, key_tile=4096)
POSITION_PREFIX = 2**20 - 32


class TrainingModels:
    """Read-only model bundle, with content seals and an explicit training allowlist."""

    def __init__(self, bundle: dict, root: Path = ROOT):
        fields(bundle, {'schema_version', 'decode', 'prefill'}, {'position_calibration', 'whole_step_profile'})
        if bundle['schema_version'] != 1:
            raise ValueError('Unsupported bundle schema')
        self.root = root.resolve()
        self.seals = {}
        self.decode = self._model(bundle['decode'], 'decode')
        self.prefill = self._model(bundle['prefill'], 'prefill')
        if self.decode['hardware'] != self.prefill['hardware']:
            raise ValueError('Decode/prefill hardware differs')
        if self.decode['kernel_sha256'] != self.prefill['kernel_sha256']:
            raise ValueError('Decode/prefill kernel versions differ')
        self._rows = {}
        self.inputs = {}

        self.position_ms = {}
        if 'position_calibration' in bundle:
            entry = bundle['position_calibration']
            fields(entry, {'path', 'sha256'})
            raw = self._path(entry['path']).read_bytes()
            if digest(raw) != entry['sha256']:
                raise ValueError('CPU position calibration SHA mismatch')
            profile = json.loads(raw)
            if (profile['dataset'] != 'train' or profile['prefix'] != POSITION_PREFIX
                    or profile['cpu_model'] != self.decode['hardware']['Model name']
                    or profile['kernel_sha256'] != self.decode['kernel_sha256']['kvoffload/kimi_cpu_attention.py']
                    or set(profile['samples_ms']) != {'1', '2'}):
                raise ValueError('Incompatible CPU position calibration')
            lengths = range(POSITION_PREFIX + 1, POSITION_PREFIX + 33)
            for t, samples in profile['samples_ms'].items():
                if (profile['torch_version'] != self.decode['runtime_by_threads'][t]['torch_version']
                        or set(samples) != {str(n) for n in lengths}):
                    raise ValueError('Incomplete or incompatible CPU position calibration')
                medians = []
                for n in lengths:
                    observations = samples[str(n)]
                    if len(observations) != 7 or any(nonnegative(v, 'CPU sample') == 0 for v in observations):
                        raise ValueError('Invalid CPU timing repeats')
                    medians.append(statistics.median(observations))
                # The frozen whole-step baseline already includes typical position processing.
                center = statistics.median(medians[:16])
                self.position_ms[int(t)] = [len(LAYERS) * (v - center) for v in medians]
            self.seals['position_calibration'] = dict(entry)

        self.whole_steps = {}
        if 'whole_step_profile' in bundle:
            entry = bundle['whole_step_profile']
            fields(entry, {'path', 'sha256'})
            raw = self._path(entry['path']).read_bytes()
            if digest(raw) != entry['sha256'] or self.position_ms:
                raise ValueError('Invalid or overlapping whole-step calibration')
            profile = json.loads(raw)
            if (profile['schema_version'] != 1 or profile['dataset'] != 'train' or
                    profile['prefix'] != POSITION_PREFIX or profile['base_sha256'] != bundle['decode']['sha256']):
                raise ValueError('Incompatible whole-step calibration')
            for key, row in profile['paths'].items():
                threads, name = key.split('/', 1)
                c = row['config']
                if (threads not in ('1', '2') or name != c['name'] or c['backend'] != 'split'
                        or c['fraction'] != 1 or family(c, int(threads)) not in self.decode['models']):
                    raise ValueError('Invalid whole-step configuration')
                if len(row['p50_ms']) != 32 or len(row['p95_ms']) != 32:
                    raise ValueError('Incomplete whole-step calibration')
                for p50, p95 in zip(row['p50_ms'], row['p95_ms']):
                    if not (math.isfinite(p95) and 0 < p50 <= p95):
                        raise ValueError('Invalid whole-step quantiles')
                self.whole_steps[int(threads), name] = row
            self.seals['whole_step_profile'] = dict(entry)

    def _path(self, name: str) -> Path:
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError('Input must be inside repository')
        return path

    def _model(self, entry: dict, kind: str) -> dict:
        fields(entry, {'path', 'sha256'})
        data = self._path(entry['path']).read_bytes()
        if digest(data) != entry['sha256']:
            raise ValueError(f'{kind} predictor SHA mismatch')
        model = json.loads(data)
        if not model.get('training') or not model.get('source_sha256'):
            raise ValueError('Missing training/source provenance')
        for name, expected in model['source_sha256'].items():
            if digest(self._path(name).read_bytes()) != expected:
                raise ValueError(f'Frozen source changed: {name}')
        self.seals[kind] = dict(entry)
        return model

    def training_rows(self, name: str, kind: str) -> list[dict]:
        model = self.decode if kind == 'decode' else self.prefill
        path = self._path(name)
        # Reject an independent path BEFORE reading its contents. No filename heuristic.
        entries = [e for e in model['training'] if self._path(e['path']) == path]
        if len(entries) != 1:
            raise ValueError(f'Not a uniquely registered {kind} training input: {name}')
        if (kind, path) not in self._rows:
            data = path.read_bytes()
            if digest(data) != entries[0]['sha256']:
                raise ValueError(f'Training input SHA mismatch: {name}')
            rows = [json.loads(line) for line in data.splitlines() if line.strip()]
            if not rows or rows[0].get('event') != 'started' or rows[-1].get('event') != 'complete':
                raise ValueError('Incomplete training input')
            if rows[0].get('args', {}).get('dataset') != 'train':
                raise ValueError('Only train dataset allowed')
            if any(row.get('dataset', 'train') != 'train' for row in rows):
                raise ValueError('Mixed/independent dataset rejected')
            self._rows[kind, path] = rows
            self.inputs[str(path.relative_to(self.root))] = digest(data)
        return self._rows[kind, path]

    def _decode_step(self, config, key, n, step, geometry, threads):
        length = n + step + 1
        point = dict(n=n, share=config['share'], fraction=config['fraction'],
                     x=schedule_features(config, geometry, length, step))
        p50, p95 = prediction(self.decode['models'][key], point)
        details = dict(step=step, context_tokens=length)
        row = self.whole_steps.get((threads, config['name']))
        if n == POSITION_PREFIX and row and row['config'] == config:
            return Operation('decode', row['p50_ms'][step], row['p95_ms'][step],
                             dict(details, cost_source='whole_model_training_profile'))
        if n == POSITION_PREFIX and config == POSITION_CONFIG and threads in self.position_ms:
            delta = self.position_ms[threads][step]
            p50 += delta
            p95 += delta
            details['cpu_position_adjustment_ms'] = delta
        return Operation('decode', p50, p95, details)

    def decode_operations(self, spec: dict) -> tuple[list[Operation], int, dict]:
        if 'full_history_tokens' in spec:
            fields(spec, {'full_history_tokens', 'threads', 'config_name', 'steps'})
            n = integer(spec['full_history_tokens'], 'full history', 1)
            steps = integer(spec['steps'], 'steps', 1)
            threads = integer(spec['threads'], 'threads', 1)
            row = self.whole_steps.get((threads, spec['config_name']))
            if row:
                config = row['config']
            elif threads in self.position_ms and spec['config_name'] == POSITION_CONFIG['name']:
                config = POSITION_CONFIG
            else:
                raise ValueError('Outside measured full-history position calibration')
            if n != POSITION_PREFIX or steps > 32:
                raise ValueError('Outside measured full-history position calibration')
            key = family(config, threads)
            ops = []
            for step in range(steps):
                length = n + step + 1
                blocks = range(math.ceil(length / 128))
                g = block_geometry(blocks, length, config['share'], tile=config['key_tile'])
                ops.append(self._decode_step(config, key, n, step, [g] * len(LAYERS), threads))
            return ops, n, dict(geometry='all history blocks', threads=threads, config=config)
        fields(spec, {'trace', 'workload', 'config_name', 'steps'})
        steps = integer(spec['steps'], 'steps', 1)
        if steps > 32:
            raise ValueError('At most 32 captured decode steps supported')
        rows = self.training_rows(spec['trace'], 'decode')
        threads = rows[0]['args']['threads']
        # Configuration metadata is allowed; measured candidate timings are never read.
        configs = [r['config'] for r in rows if r['event'] == 'trajectory'
                   and r['workload'] == spec['workload'] and r['config']['name'] == spec['config_name']]
        if not configs or any(c != configs[0] for c in configs):
            raise ValueError('Missing or ambiguous training configuration')
        config = configs[0]
        traces = [r for r in rows if r['event'] == 'baseline_trace'
                  and r['workload'] == spec['workload'] and r['fraction'] == config['fraction']]
        if len(traces) != 1:
            raise ValueError('Missing or ambiguous baseline selection trace')
        base = traces[0]
        n = integer(base['n'], 'history', 1)
        if n + steps > 1048576:
            raise ValueError('Context window exceeded')
        key = family(config, threads)
        if key not in self.decode['models']:
            raise ValueError('Unmeasured cost family')
        selections = base['selections']
        if {r['step'] for r in selections} != set(range(rows[0]['args']['steps'])):
            raise ValueError('Incomplete captured trajectory')
        if steps > rows[0]['args']['steps']:
            raise ValueError('Cannot extrapolate beyond captured decode steps')
        ops = []
        for step in range(steps):
            selected = [r for r in selections if r['step'] == step]
            if len(selected) != 7 or {r['layer'] for r in selected} != LAYERS:
                raise ValueError('Each step requires exactly seven distinct MLA layers')
            for r in selected:
                blocks = r['blocks']
                if not blocks or any(type(b) is not int or b < 0 or b * 128 >= n + step + 1 for b in blocks):
                    raise ValueError('Invalid selected blocks')
                if len(blocks) != len(set(blocks)):
                    raise ValueError('Duplicate selected block')
            geometry = [block_geometry(r['blocks'], n + step + 1, config['share'],
                                       tile=config['key_tile']) for r in selected]
            ops.append(self._decode_step(config, key, n, step, geometry, threads))
        return ops, n, dict(trace=spec['trace'], workload=spec['workload'], threads=threads,
                            config=config, captured_steps=rows[0]['args']['steps'])

    def prepare(self, request: dict) -> RequestPlan:
        fields(request, {'id', 'arrival_ms', 'decode', 'initialization'})
        if not isinstance(request['id'], str) or not request['id']:
            raise ValueError('Nonempty request id required')
        arrival = nonnegative(request['arrival_ms'], 'arrival_ms')
        decode_ops, n, provenance = self.decode_operations(request['decode'])
        init = request['initialization']
        if init.get('mode') == 'prepared_prefix':
            fields(init, {'mode'})
            ops = []
        elif init.get('mode') == 'prefill':
            fields(init, {'mode', 'backend', 'capacity', 'upload'}, {'chunk_tokens'})
            if provenance['threads'] != 4:
                raise ValueError('Prefill composition requires four decode threads; thread-switch costs unmeasured')
            backend = init['backend']
            if backend not in self.prefill['models']:
                raise ValueError('Unknown prefill backend')
            capacity = integer(init['capacity'], 'capacity', 512)
            if not n + len(decode_ops) <= capacity <= 1048576:
                raise ValueError('Capacity must cover prompt + decode within 1M')
            chunk = integer(init.get('chunk_tokens', 512), 'chunk_tokens', 32)
            if chunk > 512:
                raise ValueError('Prefill chunks must be 32..512 tokens')
            ops = []
            history = 0
            for q in prefill_chunks(n, chunk):
                p50, p95 = prefill_prediction(self.prefill['models'][backend],
                                             prefill_point(history, q, capacity=capacity))
                ops.append(Operation('prefill', p50, p95, dict(n=history, query_tokens=q, backend=backend)))
                history += q
            # Upload geometry must itself come from registered TRAINING metadata.
            upload = init['upload']
            fields(upload, {'trace', 'workload'})
            rows = self.training_rows(upload['trace'], 'prefill')
            sizes = {r['payload_bytes'] for r in rows if r['event'] == 'index_upload_sample'
                     and r['workload'] == upload['workload'] and r['n'] == n and r['capacity'] == capacity}
            if len(sizes) != 1:
                raise ValueError('Upload requires matching training history/capacity metadata')
            payload = sizes.pop()
            p50, p95 = predict_upload(self.prefill['index_upload_model'], upload_point(n, capacity, payload))
            ops.append(Operation('index_upload', p50, p95, dict(payload_bytes=payload, capacity=capacity)))
        else:
            raise ValueError('Explicit prepared_prefix or prefill initialization required')
        return RequestPlan(request['id'], arrival, tuple(ops + decode_ops),
                           dict(provenance, initialization=init))


def prefill_chunks(tokens: int, target: int) -> list[int]:
    """Partition without silently fitting/extrapolating a <32-token tail."""
    integer(tokens, 'prompt tokens', 32)
    integer(target, 'chunk_tokens', 32)
    if target > 512:
        raise ValueError('Prefill chunk too large')
    chunks = [target] * (tokens // target)
    if tokens % target:
        chunks.append(tokens % target)
    if chunks[-1] < 32:
        needed = 32 - chunks[-1]
        if len(chunks) < 2 or chunks[-2] - needed < 32:
            raise ValueError('Cannot partition prompt into calibrated chunks')
        chunks[-2] -= needed
        chunks[-1] = 32
    return chunks


def replay(plans: list[RequestPlan]) -> dict:
    """Non-preemptive FIFO, one resident model, one active batch-one request.

Arrivals can queue during service. The node is reserved as a single resource:
no uncalibrated cross-request CPU/GPU or copy-engine overlap is synthesized.
"""
    if not plans or len({p.request_id for p in plans}) != len(plans):
        raise ValueError('Requests must be nonempty with unique ids')
    events, requests = [], []
    now = 0.0
    for _, plan in sorted(enumerate(plans), key=lambda pair: (pair[1].arrival_ms, pair[0])):
        nonnegative(plan.arrival_ms, 'arrival_ms')
        if not plan.operations or not any(op.phase == 'decode' for op in plan.operations):
            raise ValueError('Each request needs decode operations')
        begin = now = max(now, plan.arrival_ms)
        first_decode = None
        phase_ms = {}
        for op in plan.operations:
            end = now + op.p50_ms
            events.append(dict(request_id=plan.request_id, phase=op.phase, resource='resident_node',
                               start_ms=now, end_ms=end, duration_ms=op.p50_ms,
                               operation_p95_ms=op.p95_ms, details=op.details))
            phase_ms[op.phase] = phase_ms.get(op.phase, 0.0) + op.p50_ms
            if op.phase == 'decode' and first_decode is None:
                first_decode = end
            now = end
        requests.append(dict(id=plan.request_id, arrival_ms=plan.arrival_ms, admitted_ms=begin,
                             completed_ms=now, queue_wait_ms=begin-plan.arrival_ms,
                             service_ms=now-begin, response_ms=now-plan.arrival_ms,
                             first_decode_completion_ms=first_decode,
                             time_to_first_decode_completion_ms=first_decode-plan.arrival_ms,
                             decode_steps=sum(op.phase == 'decode' for op in plan.operations),
                             phase_ms=phase_ms, provenance=plan.provenance))
    start = min(p.arrival_ms for p in plans)
    elapsed = now-start
    # Floating summation can exceed elapsed by a few ulps at full utilization.
    busy = min(elapsed, math.fsum(e['duration_ms'] for e in events))
    return dict(events=events, requests=requests,
                summary=dict(request_count=len(plans), decode_steps=sum(r['decode_steps'] for r in requests),
                             start_ms=start, end_ms=now, elapsed_ms=elapsed, busy_ms=busy,
                             idle_ms=max(0.0, elapsed-busy), node_utilization=min(1.0, busy/elapsed),
                             requests_per_second=len(plans)*1000/elapsed,
                             decode_steps_per_second=sum(r['decode_steps'] for r in requests)*1000/elapsed))


def simulate(bundle: dict, scenario: dict, root: Path = ROOT) -> dict:
    fields(scenario, {'schema_version', 'scheduler', 'requests'})
    if scenario['schema_version'] != 1 or scenario['scheduler'] != 'fifo':
        raise ValueError('Only schema v1, FIFO batch-one scheduling is supported')
    models = TrainingModels(bundle, root)
    plans = [models.prepare(r) for r in scenario['requests']]
    result = replay(plans)
    return dict(schema_version=1, status='development_simulation_not_independently_validated',
                recommendations_enabled=False, scheduler='fifo', cost_basis='per-operation p50',
                models=models.seals, training_inputs=models.inputs,
                simulator_sha256=digest(Path(__file__).read_bytes()),
                scenario_sha256=digest(json.dumps(scenario, sort_keys=True, allow_nan=False).encode()),
                assumptions=[
                    'One resident model; batch one; no simultaneous request state or batching.',
                    'CPU/GPU split, internal concurrency and cross-layer prefetch are included in whole-step costs.',
                    'No cross-request overlap, model load, cache restore, admission or teardown cost is modeled.',
                    'Decode uses captured training selections or exact full-history geometry when specified.',
                    'prepared_prefix excludes prefill/upload/restore; prefill composes predicted chunks, not measured full-prompt latency.',
                    'Operation p95 values are annotations, not an end-to-end latency percentile or confidence bound.',
                    'First decode completion is NOT serving TTFT: prefill logits and sampling are not separately modeled.',
                    'Hardware capacity and multi-request KV memory feasibility are not certified.',
                ], **result)


def chrome_trace(result: dict) -> dict:
    return dict(traceEvents=[dict(name=e['phase'], cat='predicted', ph='X', pid=1, tid=1,
                                  ts=e['start_ms']*1000, dur=e['duration_ms']*1000,
                                  args=dict(request_id=e['request_id'], **e['details'])) for e in result['events']],
                displayTimeUnit='ms')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=DEFAULT_BUNDLE,
                        help='Model manifest (default: the validated whole-step bundle)')
    parser.add_argument('--scenario', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--trace', type=Path, help='Optional Chrome/Perfetto predicted timeline')
    args = parser.parse_args()
    outputs = [p.resolve() for p in (args.output, args.trace) if p is not None]
    if len(set(outputs)) != len(outputs) or any(p.exists() for p in outputs):
        parser.error('Output paths must be distinct and new; existing artifacts are never overwritten')
    try:
        result = simulate(json.loads(args.bundle.read_text()), json.loads(args.scenario.read_text()))
    except (ValueError, KeyError, OSError, AssertionError) as exc:
        parser.error(str(exc))
    for path, data in [(args.output, result)] + ([(args.trace, chrome_trace(result))] if args.trace else []):
        with path.open('x') as handle:
            json.dump(data, handle, indent=2, allow_nan=False)
            handle.write('\n')
    print(json.dumps(result['summary'], indent=2))


if __name__ == '__main__':
    main()
