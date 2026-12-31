"""Cross-check compressed counts against RRZ's locked Qualtran primitives."""
import csv
import importlib.util
import unittest

if any(importlib.util.find_spec(name) is None for name in ("snqft", "qualtran")):
    raise unittest.SkipTest("use the isolated RRZ v1.0.0 environment")

from snqft.grow import GrowWidths, grow_slots, oracles
from snqft.reversible import ProgramCompute
from snqft.schedule import k_amp

from experiments import qft_base
from experiments.qft_qualtran import phase_benchmark as bench
from experiments.qft_qualtran.resources import gates, toffoli_class


class PhasePrices(unittest.TestCase):
    def test_growth_programs(self):
        for n, g in ((2, 8), (10, 12), (55, 25), (1000, 31)):
            widths = GrowWidths.of(n, g, (2*n).bit_length())
            prices = []
            for oracle in oracles(widths):
                gate = ProgramCompute(oracle.kind, oracle.w, oracle.b)
                charged = toffoli_class(gates(gate)+gates(gate.adjoint()))
                self.assertEqual(charged, toffoli_class(gates(oracle)))
                prices.append(charged)
            step, add, angle = prices
            saved = 0
            for m in range(2, n+1):
                k = grow_slots(m)
                old = 4*k*(k-1)*step+4*(k-2)*add+2*k*angle
                new = k*(k-1)*step+(k-2)*add+k*angle
                saved += old-new
            self.assertEqual(saved, bench.growth(n, g)[0])

    def test_direct_multiplicities(self):
        with (qft_base.DATA/"verified_ladders.csv").open() as handle:
            ladders = list(csv.DictReader(handle))
        for n, row in bench.read(qft_base.DATA/"base.csv").items():
            if n > 10_000:
                break
            b = int(row["b"])
            steps = {int(z["gap_bits"]): int(z["angle_class"])
                     for z in ladders if int(z["n"]) == n}
            # Count in the forward direction, explicitly through every level.
            savings = running = 0
            for start, end in bench.groups(2, n-1):
                reduction = steps[max(4, end.bit_length())]-bench.read_price(end, b)
                self.assertGreaterEqual(reduction, 0)
                for i in range(start, end+1):
                    running += reduction
                    savings += (2*k_amp(i+1)+1)*running
            self.assertEqual(savings, bench.direct(row, ladders)["read_saved"])
