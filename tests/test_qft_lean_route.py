"""Optional Qualtran checks of private controls and mutable vertex routing."""
import importlib.util
import unittest
from random import Random

if importlib.util.find_spec("qualtran") is None:
    raise unittest.SkipTest("run with Qualtran 0.7.0")

from experiments import packed_pulses
from experiments.qft_qualtran.lean_route import (
    Compact, OrderedCopy, PageRoute, capacity, levels, trace)
from experiments.qft_qualtran.resources import gates, toffoli_class
from test_qft_qualtran import check_decomposition, pack, run, unpack


class RouteTests(unittest.TestCase):
    def test_bloqs(self):
        check_decomposition(self, Compact(4, 2), 6, 213)
        check_decomposition(self, Compact(4, 2, True), 10, 79)
        check_decomposition(self, OrderedCopy(4, 4, 2), 52758, 159)
        values = [15, 116, 39, 2, 5, 16, 1, 3]
        key = lambda x: x % 16
        data = pack(values, 7)
        want = pack(sorted(values, key=key), 7)
        self.assertEqual(run(OrderedCopy(8, 7, 4), data, 113), (data, want ^ 113))

    def test_switches(self):
        data = pack(range(8), 4)
        gate = Compact(8, 4)
        for mask in range(256):
            out = run(gate, mask, data)[1]
            live = [i for i in range(8) if mask >> i & 1]
            self.assertEqual(unpack(out, [4]*8)[:len(live)], tuple(live))
            # Change every selected vertex and verify all unselected words.
            changed = out ^ pack([15]*len(live), 4)
            dst = data ^ pack([15 if i in live else 0 for i in range(8)], 4)
            self.assertEqual(run(gate.adjoint(), mask, changed), (mask, dst))

    def test_cells(self):
        rng = Random(287)

        def shape(w):
            out = []
            for _ in range(w):
                i = rng.randint(0, len(out))
                if i == len(out):
                    out.append(0)
                out[i] += 1
            return tuple(sorted(out, reverse=True))

        def update(t, triple):
            a, b, c = triple
            return a, (a+b*c+t) % 65537, c

        for w in (1, 8, 31, 100):
            for q in (1, 8):
                for second in (False, True):
                    n = 3*w
                    seeds = [tuple(shape(w) for _ in range(3)) for _ in range(2)]
                    cmds = packed_pulses.program(*seeds, w, q, n+1, second)
                    positions = [p.column-p.row for p in cmds.pulses]
                    positions += (positions[-1:] or [1])*37
                    expected = list(range(2*n+1))
                    for t, j in enumerate(positions):
                        expected[j-1:j+2] = update(t, expected[j-1:j+2])
                    self.assertEqual(trace(n, positions, update), expected)
                    self.assertTrue(levels(n, len(positions)))

    def test_large(self):
        n, ticks = 10000, 150000
        self.assertEqual(capacity(n, 1), 3)
        self.assertLess(toffoli_class(gates(PageRoute(n, ticks, 4512))), ticks*1_100_000)
