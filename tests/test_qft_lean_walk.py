"""Check the mixed binary and ternary proposal in the RRZ environment."""
import importlib.util
import unittest
from fractions import Fraction
from itertools import combinations
from math import pi, prod, sin, sqrt

import numpy as np

if importlib.util.find_spec("qualtran") is None:
    raise unittest.SkipTest("requires Qualtran 0.7.0")

from experiments import gap_logs
from experiments.adjacent_boxes import launch
from experiments.fast_log_masses import _log_entry
from experiments.qft_qualtran.lean_walk import (
    LeanWalk, Offset, ParticleWalk, Select, TernaryCDF, TritCorrection,
    constant, rounds, row, use_trits, walk, walk_cost,
)
from experiments.qft_qualtran.resources import gates, toffoli_class
from test_qft_qualtran import check_decomposition, pack, run


def thresholds(k, d, b, gap, j, delta):
    _, groups, R = walk._widths(walk.plan(k, d), b)
    h, sig = walk.code(abs(gap))
    bound = walk.up._root(1 << (64*R+sig), 6) << h
    limits = [(bound+abs(gap)-1)//abs(gap), constant(k, R, j)]
    limits.extend(walk._group_word(delta >> (4*i) & 15, 4*i-b-1, R) for i in range(groups))
    return limits, R


class Ternary(unittest.TestCase):
    def test_bounds(self):
        for v in range(8, 16):
            sigma = walk.code(v)[1]
            self.assertLess(Fraction(v+1, 8)**64, 1 << (sigma+11))
        self.assertLess((1+Fraction(3, 1 << 16))**32, 4*Fraction(31, 32)**32)
        self.assertLess(Fraction(3, 2)**32, 1 << 19)
        for k in range(2, 1500):
            t = rounds(k)
            self.assertLess((242*k)**32 << 52, (147*(2*t+1)**2)**32)
            if use_trits(k, 15):
                self.assertLessEqual(k*((2*t+1)*(9+(k-1).bit_length())+3*k.bit_length()),
                                     walk.error_coefficient(k, 15))

    def test_native(self):
        check_decomposition(self, TernaryCDF(2, 3, 16), 34, 0, 1, 3, 0, 0, 1, 7, 9)
        check_decomposition(self, Select(2), 7, 18 << 7 | 5, 1, 1, 0)
        check_decomposition(self, TritCorrection(2, 3, 16), 2, 3, 0, 0, 0, 4, 0, 1, 0, 0)
        check_decomposition(self, Offset(7), 13, 2, 1, 0, 1)
        for a in range(6):
            self.assertEqual(run(Offset(7), 13, 8+a, 1, 0, 0)[-2:], (13, 1 << a))

    def test_words(self):
        k, d, b = 4, 4, 16
        x, y = [4, 6, 8], [5, 7]
        logs = gap_logs.logs(6, 3, d, b, x, y, 3)
        w, L = b+(4*d+4).bit_length(), (k-1).bit_length()+6
        kinds = set()
        for index, (col, yl) in enumerate(zip(y+[None], list(logs[3:])+[0])):
            out = run(TernaryCDF(k, d, b), pack(x, d), pack(logs[:3], w), 7, col or 0,
                      yl, index, col is None, 0, 0)
            powers, ends = [], [0]
            for xi, xl in zip(x, logs):
                gap = 1 if col is None else xi-col
                a, j, delta = row(k, b, gap, xl, yl)
                kinds.add(j)
                powers.append(a+(j << L.bit_length()))
                ends.append(ends[-1]+((2+j) << a))
                limits, R = thresholds(k, d, b, gap, j, delta)
                inputs = (xi, col or 0, xl, yl, col is None, powers[-1])
                oracle = TritCorrection(k, d, b)
                success = pack([v-1 for v in limits], R)
                self.assertEqual(run(oracle, *inputs, success, 1, 0, 0)[-2:], (0, gap < 0))
                for i, bound in enumerate(limits):
                    if bound < 1 << R:
                        self.assertEqual(run(oracle, *inputs, bound << (i*R), 1, 0, 0)[-2], 1)
            self.assertEqual(out[-2:], (pack(powers, L.bit_length()+1), pack(ends[1:]+ends[-1:], L)))
            for coin in range(1 << L):
                expected = next((i for i in range(3) if coin < ends[i+1]), None)
                self.assertEqual(run(Select(k), coin, out[-1], 1, 1, 0)[-2:],
                                 (1 ^ (expected or 0), expected is None))
        self.assertEqual(kinds, {0, 1})

    def test_all_small_stars(self):
        k, d, b = 4, 3, 16
        t = rounds(k)
        s = sin(pi/(4*t+2))
        D = 1 << ((k-1).bit_length()+6)

        def log(i, own, other):
            def total(nodes):
                return sum(_log_entry(abs(i-j), b+16) for j in nodes if j != i)
            return (total(other)-total(own)) >> 16

        for size in range(1, 9, 2):
            for nodes in combinations(range(8), size):
                x, y = nodes[::2], nodes[1::2]
                m = len(x)
                block = np.zeros((m, m))
                for h, col in enumerate(y+(None,)):
                    end = 0
                    for i, xi in enumerate(x):
                        gap = xi-col if col is not None else 1
                        yl = log(col, y, x) if col is not None else 0
                        a, j, delta = row(k, b, gap, log(xi, x, y), yl)
                        self.assertTrue(0 <= delta < 1 << (b+1+(3*d+4).bit_length()))
                        width = (2+j) << a
                        end += width
                        limits, R = thresholds(k, d, b, gap, j, delta)
                        p = prod(v / (1 << R) for v in limits)
                        block[i, h] = np.sign(gap)*sqrt(width/(D*k))*p
                    self.assertLess(end, D)
                target = launch(x, y).target
                self.assertLessEqual(np.linalg.norm(block-s*target, 2), 2.**(1-b))
                eye = np.eye(m)
                left = np.vstack((eye, np.zeros_like(eye)))
                right = np.vstack((block, np.linalg.cholesky(eye-block.T @ block).T))
                state = right.copy()
                for _ in range(t):
                    state -= 2*left @ (left.T @ state)
                    state = 2*right @ (right.T @ state)-state
                self.assertLessEqual(np.linalg.norm(state-left @ target, 2), 8*(2*t+1)*2.**-b)

    def test_costs(self):
        for k, d, b in ((2, 3, 16), (4, 4, 16), (15, 8, 29), (128, 15, 48), (141, 15, 48)):
            self.assertEqual(walk_cost(k, d, b), toffoli_class(gates(LeanWalk(k, d, b))))
        self.assertLess(walk_cost(141, 15, 48), .78*toffoli_class(gates(ParticleWalk(141, 15, 48))))
