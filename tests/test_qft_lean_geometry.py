"""Compare reversible cell kernels to the sparse Maya reference."""
import importlib.util
import unittest
from itertools import product
from math import isqrt
from random import Random

if importlib.util.find_spec("qualtran") is None:
    raise unittest.SkipTest("run with Qualtran 0.7.0")

from experiments.open_cell_cost import events, restore, subset, toggles
from experiments.qft_qualtran.lean_geometry import (
    Extract, LeanGeometry, Neighbors, Restore, Subset, WedgeDigits, boolean_costs, geometry_cost,
)
from experiments.qft_qualtran.resources import gates, toffoli_class
from test_qft_lean_star import partitions
from test_qft_qualtran import check_decomposition, pack, run


class GeometryTests(unittest.TestCase):
    def test_nodes_and_signed_subsets(self):
        rng = Random(921)
        phases, hits = set(), set()
        for n in (2, 3, 7, 11):
            k, d = (isqrt(8*n+1)+1)//2, (2*n).bit_length()

            def enc(word):
                return pack([(1 << d)+x for x in word], d+1)

            shapes = list(partitions(n, n))
            padded = [s+(0,)*(n+1-len(s)) for s in shapes]
            pairs = [(r, s) for r in padded for s in padded
                     if all(s[j]+1 >= r[j] >= s[j+1] for j in range(n))]
            valid = {toggles(s, n) for s in shapes}
            scan = Neighbors(k, d)
            for r, s in rng.sample(pairs, min(12, len(pairs))):
                a, b = [toggles(tuple(x for x in u if x), n) for u in (r, s)]
                geom = events(a, b)
                x, y = [[e.site for e in reversed(geom) if e.free(p)] for p in (True, False)]
                nodes = pack(x, d)+(pack(y, d) << (k*d))
                args = enc(a), enc(b)
                result = run(scan, *args, 0, 0, 0)
                records = result[2]
                self.assertEqual(result, (*args, records, nodes, len(x)))
                for peak in (False, True):
                    extract, build = Extract(k, d, peak), Restore(k, d, peak)
                    for mask in {0, (1 << len(x))-1, rng.randrange(1 << len(x))}:
                        ranks = tuple(i for i in range(len(x)) if mask >> i & 1)
                        middle, hit = restore(geom, ranks, peak=peak)
                        if middle not in valid:
                            continue
                        selected, sign = subset(geom, middle, peak=peak, hit=hit)
                        self.assertEqual(selected, ranks)
                        phases.add(sign)
                        hits.add(hit)
                        args = (records, enc(middle), hit)
                        self.assertEqual(run(extract, *args, 3, 1),
                                         (*args, 3 ^ mask, int(sign == 1)))
                        self.assertEqual(run(build, records, mask, enc(middle), hit),
                                         (records, mask, 0, 0))
        self.assertEqual(phases, {-1, 1})
        self.assertEqual(hits, {0, 1})

    def test_compaction(self):
        for k in range(2, 8):
            r = (k-1).bit_length()
            to_list, to_mask = Subset(k), Subset(k, True)
            for mask in range(1 << k):
                labels = pack([j for j in range(k) if mask >> j & 1], r)
                self.assertEqual(run(to_list, mask, 0, 0), (mask, labels, mask.bit_count()))
                self.assertEqual(run(to_mask, mask, labels, mask.bit_count()),
                                 (0, labels, mask.bit_count()))

    def test_wedge(self):
        for k in range(2, 6):
            r = (k-1).bit_length()
            sweep, erase = WedgeDigits(k), WedgeDigits(k, True)
            for v in range(k+1):
                xs = list(range(v))+[0]*(k-v)
                for digits in product(*(range(i+1) if i < v else (i,) for i in range(1, k))):
                    y = xs.copy()
                    for i in range(k-1, 0, -1):
                        y.insert(i, y.pop(digits[i-1]))
                    arg = pack(digits, r)
                    out = run(sweep, pack(xs, r), v, arg)
                    self.assertEqual(out, (pack(y, r), v, arg))
                    self.assertEqual(run(erase, *out), (pack(y, r), v, 0))

    def test_graph(self):
        check_decomposition(self, Neighbors(2, 2), 4, 4, 0, 0, 0)
        check_decomposition(self, WedgeDigits(3), 36, 3, 4)
        check_decomposition(self, WedgeDigits(3, True), 6, 3, 4)

        def cost(*ops):
            return sum(toffoli_class(gates(b)) for b in ops)

        for k, d in [(2, 2), (3, 5), (4, 4), (9, 8)]:
            price = boolean_costs(k, d)
            self.assertEqual(price["neighbors"], cost(Neighbors(k, d)))
            self.assertEqual(price["extract"], cost(Extract(k, d, False), Extract(k, d, True)))
            self.assertEqual(price["restore"], cost(Restore(k, d, False), Restore(k, d, True)))
            self.assertEqual(price["subsets"], 2*cost(Subset(k), Subset(k, True)))
            self.assertEqual(price["digits"], 2*cost(WedgeDigits(k), WedgeDigits(k, True)))
            for shared in (True, False):
                args = (k*(k-1)//2, k, d, 17)
                self.assertEqual(geometry_cost(*args, shared=shared),
                                 cost(LeanGeometry(*args, shared=shared)))
        args = (10_000, 141, 15, 48)
        self.assertEqual(geometry_cost(*args), 1_540_428)
        self.assertEqual(geometry_cost(*args, shared=False), 1_930_696)
