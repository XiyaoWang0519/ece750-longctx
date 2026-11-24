"""Summarize one 512K or 1M answer-quality run."""
import argparse
import json
from pathlib import Path

from analysis.kimi_split_quality import REFERENCE, summarize


def summarize_long(rows):
    result = summarize(rows)
    paths = next(row for row in rows if row['event'] == 'started')['paths']
    by_case = {}
    for row in rows:
        if row['event'] == 'quality':
            by_case.setdefault(row['case_id'], {})[row['path']] = row
    complete = {key: value for key, value in by_case.items() if set(value) == set(paths)}
    result['same_start_state'] = sum(len({row['first_logits_sha256'] for row in value.values()}) == 1
                                     for value in complete.values())
    result['paired_with_reference'] = {
        path: dict(lost=sum(value[REFERENCE]['correct'] and not value[path]['correct']
                            for value in complete.values()),
                   gained=sum(value[path]['correct'] and not value[REFERENCE]['correct']
                              for value in complete.values()))
        for path in paths if path != REFERENCE}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('measure', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.measure.read_text().splitlines() if line.strip()]
    with args.output.open('x') as file:
        json.dump(summarize_long(rows), file, indent=2, allow_nan=False)
        file.write('\n')


if __name__ == '__main__':
    main()
