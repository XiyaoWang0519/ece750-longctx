"""Describe clean prefill/upload costs and paired logits without a quality claim."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from analysis.kimi_sim_predict import read, quantile
from analysis.kimi_expanded_simulator import sha
from bench.kimi_sim_frozen import compare


def summarize(paths):
    costs = []
    pairs = []
    uploads = []
    for path in paths:
        rows = read(path)
        groups = defaultdict(list)
        transfer = defaultdict(list)
        for row in rows:
            if row['event'] == 'prefill_sample':
                groups[row['workload'], row['n'], row['query_tokens'], row['backend']].append(row)
            elif row['event'] == 'index_upload_sample':
                transfer[row['workload'], row['n'], row['capacity'], row['payload_bytes']].append(row)
        for (workload, n, q, backend), items in groups.items():
            xs = [x['timing']['ms'] for x in items]
            costs.append(dict(path=str(path), workload=workload, n=n, query_tokens=q, backend=backend,
                              samples=len(xs), p50_ms=statistics.median(xs), p95_ms=quantile(xs, .95),
                              relative_span=(max(xs)-min(xs))/statistics.median(xs),
                              peak_allocated_bytes=max(x['peak_allocated'] for x in items)))
        for workload in sorted({k[0] for k in groups}):
            values = torch.load(path.parent/(workload+'-prefill-logits.pt'), weights_only=True)
            for q in sorted({int(k.split('/')[0]) for k in values}):
                reference, candidate = values[f'{q}/reference'], values[f'{q}/flash_tiled']
                pairs.append(dict(path=str(path), workload=workload, query_tokens=q,
                                  comparison=compare(reference, candidate),
                                  argmax_equal=torch.equal(reference.argmax(-1), candidate.argmax(-1))))
        for (workload, n, capacity, payload), items in transfer.items():
            xs = [x['timing']['ms'] for x in items]
            uploads.append(dict(path=str(path), workload=workload, n=n, capacity=capacity,
                                payload_bytes=payload, source_bytes=items[0]['source_bytes'],
                                samples=len(xs), p50_ms=statistics.median(xs), p95_ms=quantile(xs, .95)))
    return dict(inputs=[dict(path=str(p), sha256=sha(p)) for p in paths], prefill=costs,
                paired_logits=pairs, index_upload=uploads,
                scope='descriptive only; upload includes CPU exactness checks/conversion and H2D, '
                      'not bare PCIe bandwidth; paired logits do not establish answer-quality equivalence')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with args.output.open('x') as f:
        json.dump(summarize(args.input), f, indent=2)
        f.write('\n')
