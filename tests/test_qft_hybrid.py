"""Optional full Qualtran graph checks against the integer split search."""
import importlib.util
import unittest
from fractions import Fraction

if any(importlib.util.find_spec(k) is None for k in ("snqft", "qualtran")):
    raise unittest.SkipTest("use the pinned RRZ v1.0.0 environment")

from experiments.qft_qualtran import hybrid as h
from experiments.qft_qualtran.hybrid_plan import grid_width
from experiments.qft_qualtran.hybrid_benchmark import layout_from
from experiments.qft_qualtran.hybrid_induction import Induction


class HybridTests(unittest.TestCase):
    def test_recursive_qualtran_count(self):
        cases = [h.Layout(100, 256, repeat=True), h.Layout(100, 3), h.Layout(191, 4, tight=True),
                 h.Layout(201, 5, 3, 4), h.Layout(202, 5, 2, 4, tight=True, adjacent=True),
                 h.Layout(261, 16, repeat=True), h.Layout(127, 4, 2, 32)]
        for layout in cases:
            row = h.price(layout, verify=True)
            self.assertEqual(layout_from(row), layout)
            self.assertEqual(row["total_class"], sum(row[k] for k in h.COMPONENTS))
            self.assertEqual(row["induction"], sum(row[k] for k in (
                "induction_young", "induction_growth", "induction_controls")))
        self.assertGreater(h.price(cases[-1])["extreme_ties"], 0)

    def test_grid_keeps_all_ranked_calls(self):
        wide = h.Layout(9999, 3)
        tight = h.Layout(9999, 3, tight=True)
        a, b = h.price(wide), h.price(tight)
        self.assertGreater(a["F_base"], b["F_base"])
        self.assertGreater(a["outer"], b["outer"])
        self.assertEqual(a["grid_graph"], b["grid_graph"])
        self.assertEqual(b["outer"], h.grid(9999, 3, h.cost.ROOT).total())
        self.assertEqual(a["F_base"], 3*(8+4*(3333).bit_length()))

    def test_precision(self):
        for l in (h.Layout(135, 3), h.Layout(135, 6, 2, 4), h.Layout(529, 8, repeat=True)):
            root = h.build(l)
            used = h.cost.ROOT+h.cost.GRADIENT
            for node, count, _ in h.tree(l)[:-1]:
                error = h.cost.slots(node)*root.unit
                used += count*error
                if node.call.op == "F" and node.terminal:
                    gate = h.HybridCall(l, node.call, root.unit)
                    leaf = next(child for _, child, _ in gate.local() if isinstance(child, Induction))
                    self.assertLessEqual(Fraction(1, 1 << leaf.bits), error)
            self.assertEqual(used, h.cost.TARGET)
        uneven = h.Layout(9999, 4, repeat=True)
        self.assertEqual(grid_width(uneven.node(uneven.root)), 5*2499)
