"""Build the portable result and bundle manifest from verified jump-host receipts."""
import hashlib
import json
from pathlib import Path
import shutil

root = Path.cwd()
out = root / 'result'
out.mkdir(exist_ok=True)
for stage in ('train-a', 'train-b', 'holdout-a', 'holdout-b'):
    if not (root / stage / 'verified').is_file():
        raise RuntimeError('Incomplete batch archives')
for name in ('candidate.json', 'evaluation.json'):
    shutil.copyfile(root / 'holdout-b' / 'received' / name, out / name)
evaluation = json.loads((out / 'evaluation.json').read_text())
seal = hashlib.sha256((out / 'candidate.json').read_bytes()).hexdigest()
if evaluation['candidate_sha256'] != seal:
    raise ValueError('Scored candidate differs from exported candidate')
base = json.loads((root / 'models-v1.json').read_text())
base['whole_step_profile'] = dict(path='results/kimi-step-repair-v2/result/candidate.json', sha256=seal)
(out / 'models.json').write_text(json.dumps(base, indent=2) + '\n')
verdict = 'passed' if evaluation['scoped_pass'] else 'failed'
lines = ['# Fresh whole-model evaluation', '', f'The targeted evaluation **{verdict}**.', '',
         '| Threads / configuration | Steps within 15% | All path gates | Predicted step-30 increase (ms) | Measured increase (ms) |',
         '|---|---:|---|---:|---:|']
for key, row in evaluation['results'].items():
    lines.append(f"| {key} | {row['steps_passed']}/32 | {row['passed']} | "
                 f"{row['predicted_gap_ms']:.1f} | {row['measured_gap_ms']:.1f} |")
lines.extend(['', 'The fresh prompt covered eight configurations at a 1,048,544-token prefix. '
              'Ranking applies within the tested subset. The original v5 evaluation retains its separate scope.'])
(out / 'REPORT.md').write_text('\n'.join(lines) + '\n')
