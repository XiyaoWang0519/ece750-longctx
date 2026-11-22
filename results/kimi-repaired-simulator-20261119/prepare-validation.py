"""Materialize only configuration values and hashes for the course validation."""
import argparse
import hashlib
import json
from pathlib import Path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan',type=Path)
    parser.add_argument('dest',type=Path)
    args = parser.parse_args()
    raw = args.plan.read_bytes()
    plan = json.loads(raw)
    groups = {}
    for row in plan['targets']:
        configurations = groups.setdefault(row['n'],{})
        for candidate in row['candidates']:
            config = candidate['config']
            name = config['name']
            if configurations.setdefault(name,config) != config:
                raise ValueError('Conflicting configuration name in frozen plan')
    if not 1<=len(groups)<=3:
        raise ValueError('Unexpected number of validation inputs')
    (args.dest/'targets.txt').write_text(''.join(f'{n}\n' for n in sorted(groups)))
    for n, configs in groups.items():
        (args.dest/f'configs-{n}.json').write_text(json.dumps(list(configs.values()),indent=2)+'\n')
    seal = {'model_sha256':plan['model_sha256'], 'plan_sha256':hashlib.sha256(raw).hexdigest()}
    (args.dest/'validation-seal.json').write_text(json.dumps(seal,indent=2)+'\n')
