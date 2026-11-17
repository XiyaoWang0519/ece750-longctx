import unittest
import torch
from bench.kimi_sim_profile import cases, geometry, percentile

class ProtocolTests(unittest.TestCase):
    def test_coverage_and_no_1m(self):
        base=cases('base'); holdout=cases('holdout'); resident=cases('resident')
        self.assertEqual(len(base),26)
        self.assertEqual(len(resident),8)
        self.assertEqual(len(holdout),5)
        self.assertTrue(all(c['history']<=131072 for c in base+holdout))
        self.assertTrue(all(c in base for c in resident))
        self.assertFalse(any(c in base for c in holdout))
    def test_geometry_preserves_count_and_fragmentation(self):
        for n,b,f in [(8192,128,.1),(8192,4096,.1),(37,16,1)]:
            pos,g=geometry(n,b,f,750)
            self.assertEqual(sum(g['run_lengths']),len(pos))
            self.assertEqual(g['run_count'],1+int((pos[1:]!=pos[:-1]+1).sum()))
        self.assertEqual(percentile([1,2,3,4,5],.5),3)
        self.assertAlmostEqual(percentile([1,2,3,4,5],.95),4.8)

if __name__=='__main__':unittest.main()
