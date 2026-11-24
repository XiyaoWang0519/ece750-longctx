"""Summarize answer quality across decode paths, using only fully measured questions."""
import argparse
import json
from pathlib import Path
import statistics

REFERENCE = 'full-gpu'


def summarize(rows):
    start = next(row for row in rows if row['event'] == 'started')
    paths = start['paths']
    by_case = {}
    for row in rows:
        if row['event'] == 'quality':
            by_case.setdefault(row['case_id'], {})[row['path']] = row
    complete = {key: value for key, value in by_case.items() if set(value) == set(paths)}
    summary = {}
    for path in paths:
        records = [value[path] for value in complete.values()]
        summary[path] = dict(
            correct=sum(row['correct'] for row in records),
            strict_answer_only=sum(row['strict_answer_only'] for row in records),
            normal_stops=sum(not row['hit_output_limit'] for row in records),
            correct_by_task={task: sum(row['correct'] for row in records if row['task'] == task)
                             for task in sorted({row['task'] for row in records})},
            same_tokens_as_reference=sum(value[path]['generated_ids'] == value[REFERENCE]['generated_ids']
                                         for value in complete.values()),
            median_generated_tokens=statistics.median(row['generated_tokens'] for row in records)
            if records else None)
    disagreements = [dict(case_id=key, task=value[REFERENCE]['task'], answer=value[REFERENCE]['answer'],
                          correct={path: value[path]['correct'] for path in paths})
                     for key, value in sorted(complete.items())
                     if len({value[path]['correct'] for path in paths}) > 1]
    return dict(questions_planned=start['questions'], questions_complete=len(complete),
                finished=any(row['event'] == 'complete' for row in rows), paths=summary,
                disagreements=disagreements)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('measure', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.measure.read_text().splitlines() if line.strip()]
    with args.output.open('x') as file:
        json.dump(summarize(rows), file, indent=2, allow_nan=False)
        file.write('\n')


if __name__ == '__main__':
    main()
