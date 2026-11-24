"""Preserve the token inputs after the measured interval."""
from pathlib import Path
import json
import sys

import torch

for arg in sys.argv[1:]:
    prefix = Path(arg)
    snapshot = torch.load(prefix, weights_only=True, mmap=True)
    output = dict(context_tokens=snapshot['n'], ids_sha256=snapshot['hashes']['/ids'],
                  ids=snapshot['ids'].tolist())
    Path(prefix.stem + '-tokens.json').write_text(json.dumps(output, separators=(',', ':'))+'\n')
