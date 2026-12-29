"""Reconcile full resource graphs with the integer sweep counters."""
import importlib.util
import unittest

if importlib.util.find_spec("qualtran") is None:
    raise unittest.SkipTest("run with Qualtran 0.7.0")

from experiments.qft_qualtran import hybrid
from experiments.qft_qualtran.lean_grid import Layout, balanced_grid, price


class FullGridTests(unittest.TestCase):
    def test_inherited_children(self):
        for n, m in ((100, 4), (151, 5)):
            prior = hybrid.price(Layout(n, m, tight=True), verify=True)
            fixed = price(n, m, verify=True)
            self.assertEqual(prior["total_class"]-prior["outer"], fixed["non_grid"])
            self.assertEqual(fixed["old_grid"], prior["outer"])
            self.assertEqual(fixed["children"], prior["F_base"])
            self.assertEqual(fixed["ordering"], 0)

    def test_schedule(self):
        # Width 2000 and 20 slots would exceed the inherited cell cap.
        self.assertIsNone(balanced_grid(10000, 5, (20,)))
        with self.assertRaises(ValueError):
            balanced_grid(9999, 5, (24,))
        outer = balanced_grid(10000, 5, (23,))
        self.assertEqual(outer.sweeps[0], outer.sweeps[1])
        actual = price(9999, 5, outer=outer, verify=True)
        self.assertGreater(actual["ordering"], 0)
        self.assertGreater(actual["speedup"], 3)
        self.assertLess(actual["total"], 27_326_834_351_501)
        self.assertEqual(actual["non_grid"], 7_313_376_791_620)
