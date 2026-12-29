"""Boundary circuits and the analytical costs outside their call graphs."""
import importlib.util
import unittest
from itertools import combinations
from math import isqrt

if importlib.util.find_spec("qualtran") is None:
    raise unittest.SkipTest("use the pinned RRZ environment")

from experiments.open_cell_cost import toggles
from experiments.qft_qualtran.lean_boundary import (
    AxisGather, StripIntervals, interval_cost, run_cost, strip_cost, support_cost, transfer_cost,
)
from experiments.qft_qualtran.resources import gates, toffoli_class
from experiments.qft_recursion import _schedule
from experiments.qft_recursive_cost import ROOT
from experiments.shared_table_cost import run_histogram
from experiments.strip_frontier import intervals
from test_qft_qualtran import check_decomposition, pack, run
from test_strip_frontier import conjugate, partitions


class Boundaries(unittest.TestCase):
    def test_gather_writeback(self):
        check_decomposition(self, AxisGather(3, 2), 1, 2, 0x321, 0)
        for n, v in ((3, 1), (5, 5), (8, 4), (11, 5), (13, 2)):
            s = n.bit_length()+2
            b = AxisGather(n, v)
            price = 2*toffoli_class(gates(b))
            self.assertLessEqual(price, s*(min(6*((n-1).bit_length()*n+v), 8*n*v)+4*v))
            source = pack(range(1, n+1), 3*s)
            for start in range(n+1):
                size = min(n-start, v)
                opened = run(b, start, size, source, 0)
                self.assertEqual(opened[-1], pack(range(start+1, start+size+1), 3*s))
                change = int(size > 0) << (3*s-1)
                closed = run(b.adjoint(), *opened[:-1], opened[-1] ^ change)
                self.assertEqual(closed, (start, size, source ^ (change << (3*s*start)), 0))

    def test_interval_circuit(self):
        check_decomposition(self, StripIntervals(1, 2, 1, True), 4, 5, 7)
        n = 5
        k, s = 1+(isqrt(8*n+1)-1)//2, n.bit_length()+2

        def encode(vertex):
            return pack(((1 << (s-1))+t for t in vertex), s)

        # Every legal strip through size five, both orientations, including
        # empty strips, disappearing toggles, coincident keys and padding.
        for vertical in (False, True):
            b = StripIntervals(n, k, k, vertical)
            self.assertLessEqual(toffoli_class(gates(b)), interval_cost(k, k, s))
            for size in range(n+1):
                for outer in partitions(size, n):
                    upper = toggles(outer, n)
                    heights = outer if vertical else conjugate(outer)
                    for h in range(len(heights)+1):
                        for subset in combinations(range(len(heights)), h):
                            small = [x-(j in subset) for j, x in enumerate(heights)]
                            if any(a < z for a, z in zip(small, small[1:])):
                                continue
                            inner = tuple(filter(bool, small)) if vertical else conjugate(small)
                            lower = toggles(inner, n)
                            expected = intervals(lower, upper, n, vertical)
                            answer = pack((x for triple in expected for x in triple), s)
                            self.assertEqual(run(b, encode(lower), encode(upper), 13)[-1],
                                             answer ^ 13)

    def test_multiplicities(self):
        for n, m in ((5, 5), (43, 4), (9999, 5), (10000, 5)):
            g, c = _schedule(n, m, 4*ROOT)
            s, w = n.bit_length()+2, g.width
            h = [cap for cap, count in run_histogram(w) for _ in range(4*m*count)]
            self.assertEqual(len(h), 2*c.runs)
            self.assertEqual(sum(h), c.steps)
            self.assertEqual(strip_cost(g, c), sum(run_cost(c.mode_cap, x, s) for x in h))
            actions = [n]*4 + [w]*(8*m) + list(g.band_caps)*(4*m)
            self.assertGreater(transfer_cost(g), sum(support_cost(n, w, v) for v in actions))
            if n >= 9999:
                self.assertLess(transfer_cost(g)+strip_cost(g, c), 650_000_000_000)
