"""Cross-check fast large-layout counts against LeanStar and LeanWalk."""
import importlib.util
from collections import Counter
from math import isqrt
import unittest

import numpy as np

if importlib.util.find_spec("qualtran") is None:
    raise unittest.SkipTest("run with Qualtran 0.7.0")

from experiments.qft_qualtran import lean_star, wide_star
from experiments.qft_qualtran.lean_walk import LeanWalk
from experiments.qft_qualtran.resources import gates, toffoli_class


class WideStarTests(unittest.TestCase):
    def test_histograms(self):
        for n in (1, 2, 3, 6, 10, 14, 15, 31, 128, 1023, 4096, 10000):
            cap = (isqrt(8*n+1)+1)//2
            for k in (1, cap//2, cap, min(n+1, cap+3)):
                expected = Counter()
                for (bound, _), count in lean_star.histogram(n, k).items():
                    expected[bound] += count
                keys, mult = wide_star.histogram(n, k)
                self.assertEqual(dict(zip(keys.tolist(), mult.tolist())), expected)

    def test_split(self):
        bounds = np.array(sorted({0, 1, *range(2, 200), *range(256, 65536, 97),
                                  *((1 << j)+i for j in range(5, 22)
                                    for i in (-2, -1, 0, 1))}), dtype=np.int64)
        bits = wide_star._length(bounds)
        for width in (5, 15, 32, 64, 83):
            costs = wide_star._split(bounds, bits, width)
            self.assertEqual(costs.tolist(), [lean_star.split(int(x), width)[0] for x in bounds])

    def test_costs(self):
        for n, k, b in ((1, 1, 2), (3, 2, 16), (37, 9, 17), (255, 19, 30), (10000, 141, 48),
                        (100000, 447, 55)):
            d = (2*n).bit_length()
            new = wide_star.star_cost(n, k, d, b)
            self.assertEqual(new, lean_star.star_cost(n, k, d, b))
            if 2 <= k < 20:
                self.assertEqual(new, toffoli_class(gates(lean_star.LeanStar(n, k, b))))
                self.assertEqual(wide_star.walk_cost(k, d, b),
                                 toffoli_class(gates(LeanWalk(k, d, b))))
        # Direct counts from lean_star.star_cost and lean_walk.walk_cost.
        self.assertEqual(wide_star.star_cost(1_000_000, 1414, 21, 61), 4_446_792_450)
        self.assertEqual(wide_star.walk_cost(1414, 21, 61), 31_124_622)
        with self.assertRaises(ValueError):
            wide_star.star_cost(10, 5, 4, 48)
