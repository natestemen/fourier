"""Run inside the pinned Qualtran environment via unittest discover."""
import importlib.util
import unittest
from math import isqrt

if importlib.util.find_spec("qualtran") is None:
    raise unittest.SkipTest("run with Qualtran 0.7.0")

from attrs import frozen

from experiments import gap_logs
from experiments.fast_log_masses import _log_entry
from experiments.qft_qualtran.boolean import BooleanBloq
from experiments.qft_qualtran.lean_star import LeanStar, choice, gap_bound, star_cost, term
from experiments.qft_qualtran.resources import gates
from test_qft_qualtran import check_decomposition, pack, run


def partitions(n, width):
    yield ()
    for i in range(1, min(n, width)+1):
        for tail in partitions(n-i, i):
            yield (i,)+tail


def stars(n):
    """All individually area-bounded neighbors satisfying weak interlacing."""
    shapes = [s+(0,)*(n+1-len(s)) for s in partitions(n, n)]
    for s in shapes:
        xs = {s[i]-i for i in range(n+1)}
        for r in shapes:
            if all(s[i]+1 >= r[i] >= s[i+1] for i in range(n)):
                ys = {r[i]-i-1 for i in range(n)}
                yield sorted(xs-ys), sorted(ys-xs)


@frozen
class Term(BooleanBloq):
    bound: int
    negative: bool

    @property
    def widths(self):
        return dict(gap=self.bound.bit_length(), result=15)

    def write(self, c, gap, result):
        for src, dst in zip(term(c, gap, self.bound, 9, 15, self.negative), result, strict=True):
            c.copy(src, dst)


class StarTests(unittest.TestCase):
    def test_gap_bound(self):
        for n in (3, 7, 11, 14):
            for x, y in stars(n):
                order = sorted(x+y)
                for j, right in enumerate(order):
                    for i, left in enumerate(order[:j]):
                        self.assertLessEqual(right-left, gap_bound(n, i, len(order)-j-1))

    def test_lookup(self):
        check_decomposition(self, Term(7, True), 5, 411)
        branches = set()
        for sign in (False, True):
            for bound in (2, 5, 31, 64, 91, 255, 433, 2046):
                oracle = Term(bound, sign)
                count, odd = choice(bound, 15, 6)
                branches.add(odd)
                self.assertEqual(oracle.profile.products, count)
                cases = range(bound+1) if bound < 100 else (0, 1, 3, 4, 92, bound-1, bound)
                for i in cases:
                    value = (-1 if sign else 1)*_log_entry(i, 9)
                    self.assertEqual(run(oracle, i, 117), (i, 117 ^ (value % (1 << 15))))
        self.assertEqual(branches, {True, False})

    def test_outputs(self):
        for n in (3, 6, 11, 16):
            k, d, b = (isqrt(8*n+1)+1)//2, (2*n).bit_length(), 6
            gate = LeanStar(n, k, b)
            self.assertEqual(run(gate, 3, 0, 17), (3, 0, 17))
            seen = set()
            for x, y in stars(n):
                a = len(x)
                if (a, x[0]) in seen:
                    continue
                seen.add((a, x[0]))
                left = [v+n for v in x]+[2*n]*(k-a)
                right = [v+n for v in y]+[2*n]*(k-a)
                args = pack(left+right, d), a, 17
                expected = gap_logs.logs(n, k, d, b, left, right, a)
                self.assertEqual(run(gate, *args)[-1], pack(expected, b+gate.layout[0].e) ^ 17)
        check_decomposition(self, LeanStar(2, 2, 3), pack([1, 3, 2], 3), 2, 9)

    def test_prices(self):
        for n, k, b in ((1, 1, 2), (37, 9, 13), (255, 19, 30), (10000, 141, 48)):
            self.assertEqual(gates(LeanStar(n, k, b)).and_bloq, star_cost(n, k, (2*n).bit_length(), b))
