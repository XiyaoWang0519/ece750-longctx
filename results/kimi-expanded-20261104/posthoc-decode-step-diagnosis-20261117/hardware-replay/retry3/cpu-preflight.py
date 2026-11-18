"""CPU-only control flow test. Actual position arrays and partition checks, no model timing."""
import contextlib
import inspect
import io
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import torch
import diagnose as d
from time import perf_counter_ns
torch.set_num_threads(1)
s=inspect.getsource(d.frozen.measure)
assert s.count('timings.append(sample(forward))')==1
s=s.replace('timings.append(sample(forward))','timings.append(step_sample(forward, rep, step + 1))')
s=s[:s.index('        # Untimed matched')]+s[s.index('    finally:\n        if prefetch'):]
compile(s,'measure','exec')
cs=[c for c in json.loads(Path('schedule-configs.json').read_text()) if c['name']==d.TARGET]
assert len(cs)==1
d.frozen.validate_config(cs[0],1)
selector=object.__new__(d.Selector)
calls=0
out=io.StringIO()
with patch.object(torch.cuda,'synchronize',lambda: None), patch.object(d.Selector,'select_blocks',lambda self,blocks: blocks), contextlib.redirect_stdout(out):
 for rep in range(-1,6):
  for step in range(1,33):
   def forward():
    global calls
    calls+=1
    if step not in (23,30):return
    n=1048544+step
    for _ in range(7):
     blocks=selector.select_blocks(range((n+127)//128))
     p=d.split.select_token_positions(n,blocks,128)
     a,b=d.split.partition_positions(p,0.)
     d.split.validate_partition(p,a,b)
     assert list(d.split._runs(b))==[(0,n)]
   result=d.step_sample(forward,rep,step)
   assert result['ms']>0
   instrumented=rep in (1,2,5) and step in (23,30)
   assert ('segments' in result)==instrumented
   if instrumented:
    assert abs(sum(result['segments'].values())-result['ms'])<1e-6
rows=[json.loads(l) for l in out.getvalue().splitlines()]
assert calls==224 and [(r['rep'],r['step']) for r in rows]==[(r,s) for r in range(-1,6) for s in (23,30)]
print("PASS: 224 forwards, 14 target events, 6 instrumented target events; 7 deduplications and 14 sorts per instrumented target.")
Path('preflight.OK').write_text('CPU preflight only: 1 warm-up, 3 clean and 3 instrumented paired paths passed.\n')
