import unittest
from bench.kimi_expanded_measure import validate_config


class ExpandedConfigurationTests(unittest.TestCase):
    def test_rejects_oracle_prefetch_and_overcommitted_cpu(self):
        c=dict(name='probe',backend='split',fraction=1.,share=.5,execution='concurrent',prefetch=True,key_tile=4096)
        for threads in (1,2,4,6):validate_config(c,threads)
        for change,threads in [({'fraction':.1},4),({},8),({'backend':'selected'},4),({'share':1.1},4)]:
            with self.assertRaises(ValueError):validate_config(dict(c,**change),threads)
        validate_config(dict(c,execution='serial'),12)
        validate_config(dict(c,cpu_key_tile=2048),4)
        with self.assertRaises(ValueError):validate_config(dict(c,cpu_key_tile=0),4)
        with self.assertRaises(ValueError):validate_config(dict(c,backend='absorbed',share=0.,execution='serial',prefetch=False,cpu_key_tile=2048),4)
