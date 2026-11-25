"""Compare asynchronous and blocking CPU-partial merges from a raw probe record."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import statistics

from analysis.kimi_overhead_probe import CONTROL, profile_summary, read_rows

SIX_THREAD_NATIVE = ('native-t6-c128-async', 'native-t6-c64-h6-async')


def verdict(changes):
    """Apply the project's paired gates to percentage changes (negative is faster)."""
    median = statistics.median(changes)
    if all(change < 0 for change in changes):
        return 'faster' if median < -3 else 'small_gain'
    if abs(median) <= 1:
        return 'tie'
    return 'slower' if median > 1 else 'unclassified'


def paired(times, name, reference):
    # Exact arithmetic keeps a change of exactly 1% or 3% on the correct side of its gate.
    changes = [100*(Fraction(times[name][r])/Fraction(times[reference][r]) - 1)
               for r in sorted(times[reference])]
    return dict(median_change_pct=float(statistics.median(changes)),
                faster_rounds=sum(change < 0 for change in changes),
                rounds=len(changes), verdict=verdict(changes))


def blocking_name(case):
    return case['name'].removesuffix('-async') if case['async_merge'] else None


def summarize(rows):
    start = rows[0]
    times, balance, profiles, retrieval = {}, {}, {}, {}
    for row in rows:
        if row['event'] == 'measurement' and row['repeat'] >= 0:
            times.setdefault(row['case'], {})[row['repeat']] = row['total_ms']
            if row.get('balance'):
                balance.setdefault(row['case'], []).extend(row['balance'])
            if 'selected_tokens' in row:
                retrieval.setdefault(row['case'], []).append(row)
        elif row['event'] == 'stage_profile':
            profiles.setdefault(row['case'], []).append(row)
    names = [case['name'] for case in start['cases']]
    expected = list(range(start['repeats']))
    if set(times) != set(names) or any(sorted(v) != expected for v in times.values()):
        raise ValueError('Probe does not contain every case and repeat')
    # GPU-only fine10 paths: the staged gather, and the split path with no CPU share.
    retrieval_gpu = [case['name'] for case in start['cases'] if case.get('backend') == 'selected'
                     or case.get('fraction', 1) < 1 and case.get('schedule') == 'fixed' and not case.get('share')]
    fastest = {}
    if start.get('case_set') in ('host_baseline', 'fine10_hosts', 'final_matrix', 'fine10_stages', 'fine10_optimized'):
        for label, backend in (('full', 'absorbed'), ('fine10', 'selected')):
            names = [case['name'] for case in start['cases'] if case['backend'] == backend]
            fastest[label] = min(names, key=lambda name: statistics.median(times[name].values()))
    cases = {}
    for case in start['cases']:
        name = case['name']
        cases[name] = dict(median_ms=statistics.median(times[name].values()))
        if name != CONTROL:
            cases[name]['versus_gpu_only'] = paired(times, name, CONTROL)
        reference = blocking_name(case)
        if reference in times:
            cases[name]['versus_blocking'] = paired(times, name, reference)
        if case.get('cpu_kernel') == 'native' and name.removeprefix('native-') in times:
            cases[name]['versus_torch_kernel'] = paired(times, name, name.removeprefix('native-'))
        six = next((candidate for candidate in SIX_THREAD_NATIVE if candidate in times), None)
        if case.get('cpu_threads') and six and name != six:
            cases[name]['versus_six_threads'] = paired(times, name, six)
        if name in balance:
            cases[name]['balance'] = {key: statistics.median(row[key] for row in balance[name])
                                      for key in ('balance_share', 'cpu_partition_ms',
                                                  'gpu_partition_ms', 'balance_gap_ms')}
        if name in retrieval:
            cases[name]['retrieval'] = {key: statistics.median(row[key] for row in retrieval[name])
                                        for key in ('selected_tokens', 'kv_h2d_bytes')}
        if case.get('backend') == 'split' and case.get('fraction', 1) < 1:
            cases[name]['versus_retrieval_gpu'] = {reference: paired(times, name, reference)
                                                   for reference in retrieval_gpu if reference != name}
        if case.get('backend') == 'split' and fastest:
            cases[name]['versus_fastest_gpu'] = {label: dict(reference=reference,
                                                             **paired(times, name, reference))
                                                 for label, reference in fastest.items()}
    compared = {row['candidate']: {key: row[key] for key in ('bit_equal', 'relative_l2', 'argmax_matches')}
                for row in rows if row['event'] == 'retrieval_comparison'}
    return dict(control_ms=statistics.median(times[CONTROL].values()), rounds=start['repeats'],
                cases=cases, **(dict(retrieval_numerics=compared) if compared else {}),
                paired_bit_checks={row['candidate']: row['bit_equal'] for row in rows
                                   if row['event'] == 'paired_comparison'},
                numerics={row['candidate']: {key: row[key] for key in
                                             ('bit_equal', 'relative_l2', 'argmax_matches')}
                          for row in rows if row['event'] == 'numerical_comparison'},
                profiles={name: profile_summary([r for r in records if not r.get('synced')])
                          for name, records in profiles.items()},
                **(dict(synced_profiles=synced) if (synced := {
                    name: profile_summary(kept) for name, records in profiles.items()
                    if (kept := [r for r in records if r.get('synced')])}) else {}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('measure', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = summarize(read_rows(args.measure))
    with args.output.open('x') as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write('\n')


if __name__ == '__main__':
    main()
