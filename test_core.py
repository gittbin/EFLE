"""Small deterministic checks without existing outputs or optimization runs."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / 'source'))
import capacity
import surrogate
from run_v4 import plan as adaptive_plan
from run_v5 import plan as rician_plan
from twc_v4 import rician_scenario
from jacobian_check import check
import numpy as np


class CoreTests(unittest.TestCase):
    def test_exact_selection(self):
        capacity.test()

    def test_synthetic_derivatives(self):
        surrogate.test_jacobian()

    def test_rician_derivatives(self):
        job = rician_plan('full', True)[0]
        s = rician_scenario(job['config'], job['seed'])
        levels = 2 ** s.phase_bits
        x = np.r_[np.zeros(s.dp), np.arange(s.l) % levels / levels]
        err, size = check(s, x, True)
        self.assertLess(err, 1e-6)
        self.assertGreater(size, 0)

    def test_matched_plan(self):
        jobs = rician_plan('full', True)
        self.assertEqual(len(adaptive_plan('full')), 288)
        self.assertEqual(len(jobs), 186)
        self.assertEqual(len({j['job_id'] for j in jobs}), len(jobs))
        for seed in range(910117, 910135):
            pair = [j for j in jobs if j['seed'] == seed and j['model_cost'] == 16
                    and j['method'] in ('de-pg', 'de-lineage')]
            self.assertEqual(len(pair), 2)
            self.assertEqual(pair[0]['config'], pair[1]['config'])
            self.assertEqual(pair[0]['optimizer_seed'], pair[1]['optimizer_seed'])


if __name__ == '__main__':
    unittest.main()
