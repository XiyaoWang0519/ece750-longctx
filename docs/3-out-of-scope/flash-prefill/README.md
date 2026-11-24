# Flash prefill (phase 7): OUT OF SCOPE

**Not in the report.** The report covers decode only. Reference prefill stayed the project default.

Read in this order:

1. [kimi-prefill-flash-20261103.md](kimi-prefill-flash-20261103.md): component probe, 1.30× at 8K and 2.74× at 32K
2. [kimi-prefill-model-20261103.md](kimi-prefill-model-20261103.md): first whole-model run, STOPPED_GATE at 5.612% logit difference
3. [kimi-prefill-drift-20261103.md](kimi-prefill-drift-20261103.md): the drift appears even without Flash
4. [kimi-prefill-factorial-20261103.md](kimi-prefill-factorial-20261103.md): boundary and merge order change BF16 rounding
5. [kimi-prefill-quality-20261103.md](kimi-prefill-quality-20261103.md): 12/12 at 32K and 128K, with a 256-token cap stop
6. [kimi-prefill-stop512-20261103.md](kimi-prefill-stop512-20261103.md): the 128K stop was only the cap
7. [kimi-prefill-fine10-combo-20261103.md](kimi-prefill-fine10-combo-20261103.md): Flash prefill plus fine10 decode at 128K
