"""Deterministic held-out content disjoint from the training book text."""
import argparse
import hashlib
import json
from pathlib import Path
import random


def write(path,seed,records):
    rng=random.Random(seed)
    materials=['copper','ceramic','graphite','steel','silicon','glass','aluminum']
    actions=['inspect the seal','repeat the measurement','retain the previous setting',
             'replace the filter','compare the calibration table','check the delivery record']
    with path.open('x') as f:
        for i in range(records):
            f.write(f'Inventory review {i}: department {rng.randrange(170)} received batch '
                    f'{rng.randrange(100000,999999)} of {rng.choice(materials)} parts. '
                    f'The recorded quantity was {rng.randrange(1,900)} and the reference '
                    f'interval was {rng.randrange(1,60)} hours. The technician must '
                    f'{rng.choice(actions)} before authorizing shipment to site {rng.randrange(300)}.\n')
    return dict(seed=seed,records=records,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                bytes=path.stat().st_size,source='synthetic inventory records; no training-book excerpts')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=741104);p.add_argument('--records',type=int,default=50000)
    a=p.parse_args();print(json.dumps(write(a.output,a.seed,a.records)))
