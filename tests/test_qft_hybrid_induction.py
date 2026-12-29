"""Capacity-controlled induction checks in the RRZ v1.0.0 environment."""
import csv
import importlib.util
import unittest
from fractions import Fraction
from math import isqrt

if any(importlib.util.find_spec(name) is None for name in ("snqft", "qualtran")):
    raise unittest.SkipTest("run with snqft-resources 1.0.0 and Qualtran 0.7.0")

from snqft import Params
from snqft.angle_hybrid import Hybrid, table_entry
from snqft.arithmetic import GrowthAngles
from snqft.grow import GrowWidths, grow_slots
from snqft.rest import GrowSlot
from snqft.transform import LadderStep

from experiments import qft_base, qft_base_qualtran as fixed, qft_grid
from experiments.qft_qualtran.hybrid_induction import (
    AxialRead, GrowTurn, Induction, YoungStep, direct_row, induction_cost, induction_parts,
)
from experiments.qft_qualtran.resources import gates, toffoli_class
from test_qft_qualtran import check_decomposition, run


class HybridInduction(unittest.TestCase):
    def test_read_and_unread(self):
        check_decomposition(self, AxialRead(5, 8), 3, 29)
        for bound, bits in ((1, 10), (5, 8), (115, 8)):
            lookup = AxialRead(bound, bits)
            cost = qft_grid.tabs._read(bound, bits)
            self.assertEqual(toffoli_class(gates(lookup)), cost.ands)
            for i in range(1 << bound.bit_length()):
                word = table_entry(i, bits) if i <= bound else 0
                self.assertEqual(run(lookup, i, 15), (i, word ^ 15))

    def test_enabled_circuits(self):
        # Check both against the actual optimized RRZ circuits. One AND
        # joins the level enable to each local predicate before the kick.
        for n in (5, 47, 130):
            p = Params.build(n, 1e-3)
            young = (gates(LadderStep(p))+fixed.kick_delta(p.b, 1)
                     +(-1)*fixed.pair(Hybrid().bloq(p.w, p.b)))
            growth = gates(GrowSlot(p))+fixed.kick_delta(p.b, -1)
            for gate, original in ((YoungStep(p.w, p.b), young), (GrowTurn(p.w, p.b), growth)):
                self.assertEqual(toffoli_class(gates(gate)), toffoli_class(original)+1)
                self.assertEqual(toffoli_class(gates(gate.adjoint())), toffoli_class(gates(gate)))

    def test_level_sums_and_precision(self):
        for b, bits in ((2, 8), (13, 14), (65, 25), (257, 12)):
            p = induction_parts(b, bits)
            w = (2*b).bit_length()
            g = GrowWidths.of(b, p.grow_bits, w)
            young_price = toffoli_class(gates(YoungStep(w, p.bits)))
            slot_price = toffoli_class(gates(GrowTurn(w, g.b)))
            young = growth = young_error = grow_error = step_sum = 0
            for j in range(2, b+1):
                k, waves = grow_slots(j), qft_grid.waves(j)
                step_sum += young_price + qft_grid.tabs._read(
                    min(b-1, (1 << (j-1).bit_length())-1), p.bits).ands
                young += waves*step_sum
                growth += 2*toffoli_class(gates(GrowthAngles(k, g)))+waves*k*slot_price
                young_error += 4*waves*(j+(j-1).bit_length())
                grow_error += 5*waves*(isqrt(k-1)+1)
            self.assertEqual((young, growth), (p.young, p.growth))
            error = Fraction(young_error, 1 << p.bits)+Fraction(grow_error, 1 << p.grow_bits)
            self.assertLessEqual(error, Fraction(1, 1 << bits))
            self.assertLessEqual(p.grow_bits, p.bits)
            if p.grow_bits > 8:
                self.assertGreater(error+Fraction(grow_error, 1 << p.grow_bits), Fraction(1, 1 << bits))

    def test_totals(self):
        for n in (1, 2, 100, 513, 1667, 9999):
            bits = 20
            before = qft_grid.child(n, Fraction(1, 1 << bits))
            after = Induction(n, bits)
            self.assertEqual(after.parts.prior, before.total)
            self.assertEqual(after.parts.control, before.control)
            self.assertEqual(after.parts.bits, before.bits)
            self.assertLessEqual(after.parts.total, before.total)
            self.assertEqual(toffoli_class(gates(after)), induction_cost(n, bits))
            self.assertEqual(gates(after).rotation, 2*before.controlled_h)

    def test_direct(self):
        with (qft_base.DATA / "interface.csv").open() as f:
            expected = next(csv.DictReader(f))
        row = direct_row(int(expected["n"]))
        for key, value in row.items():
            self.assertEqual(value, type(value)(expected[key]))
