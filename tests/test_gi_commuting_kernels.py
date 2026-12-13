"""Exact finite checks of the two-order obstruction; no floating arithmetic."""

from collections import Counter
from fractions import Fraction
from itertools import permutations, product
from random import Random

import pytest


def mul(a, b):
    return tuple(a[i] for i in b)


def wreath(x, y):
    a, b, c = x
    p, q, f = y
    if c:
        p, q = q, p
    return (mul(a, p), mul(b, q), c ^ f)


def swap(s):
    return (s, tuple(s.index(i) for i in range(len(s))), 1)


def rows(start, h, u):
    """Branch twice per coordinate, including multiplicities when h=u."""
    branches = [(x, wreath(x, h)) for x in start]
    outcomes = [[z for y in pair for z in (y, wreath(y, u))] for pair in branches]
    return Counter(product(*outcomes))


def tv(p, q):
    assert p.total() == q.total()
    return Fraction(sum(abs(p[x] - q[x]) for x in p.keys() | q.keys()), 2 * p.total())


@pytest.mark.parametrize("degree,copies", [(2, 2), (3, 1), (3, 2), (3, 3), (4, 1)])
def test_exhaustive_ordered_shift_pairs(degree, copies):
    group = list(permutations(range(degree)))
    start = [(group[i], group[-(i+1)], i % 2) for i in range(copies)]
    for s, u in product(group, repeat=2):
        h, k = swap(s), swap(u)
        p, q = rows(start, h, k), rows(start, k, h)
        expected = 0 if wreath(h, k) == wreath(k, h) else 1 - Fraction(3, 4)**copies
        assert tv(p, q) == expected


def test_worked_example_all_four_copy_outcomes():
    e, c = (0, 1, 2), (1, 2, 0)
    start = [(e, e, 0)] * 4
    p, q = rows(start, swap(e), swap(c)), rows(start, swap(c), swap(e))
    assert p.total() == len(p) == len(q) == 256
    assert len(p.keys() & q.keys()) == 81
    assert tv(p, q) == Fraction(175, 256)


def elements(m):
    return list(product(permutations(range(m)), permutations(range(m)), range(2)))


def pair_code(h, xs):
    """Coordinate-specific encoding in which h itself always toggles bit zero."""
    lookup = {}
    for x in xs:
        if x not in lookup:
            n = len(lookup)
            lookup[x], lookup[wreath(x, h)] = n, n + 1
    return lookup


def test_distinct_coordinates_can_support_noncommuting_exact_periods():
    xs = elements(3)
    h, k = swap((0, 1, 2)), swap((1, 2, 0))
    assert wreath(h, k) != wreath(k, h)
    a, b = pair_code(h, xs), pair_code(k, xs)
    d = (len(xs)-1).bit_length()
    def code(x, y):
        return a[x] | (b[y] << d)
    for x, y in product(xs, repeat=2):
        assert code(x, y) ^ 1 == code(wreath(x, h), y)
        assert code(x, y) ^ (1 << d) == code(x, wreath(y, k))


@pytest.mark.parametrize("seed", [0, 43])
def test_walsh_violation_rate_from_exact_encoded_coset_amplitudes(seed):
    xs = elements(3)
    bound = 1 << (len(xs)-1).bit_length()
    labels = list(range(bound))
    Random(seed).shuffle(labels)
    code = dict(zip(xs, labels))
    for s in permutations(range(3)):
        h = swap(s)
        # Walsh probabilities times |X|*bound, summing actual coset states.
        counts = []
        for w in range(bound):
            def sign(x):
                return (-1)**((w & code[x]).bit_count() % 2)
            counts.append(sum((sign(x) + sign(wreath(x, h)))**2 for x in xs) // 2)
        assert sum(counts) == len(xs)*bound
        diffs = Counter(code[x] ^ code[wreath(x, h)] for x in xs)
        for z in range(1, bound):
            odd = sum(c for w, c in enumerate(counts) if (w & z).bit_count() % 2)
            assert 2*odd == (len(xs)-diffs[z])*bound


def test_commuting_degree_equals_number_of_symmetric_group_involutions():
    for m in [2, 3, 4, 5]:
        ps = list(permutations(range(m)))
        identity = ps[0]
        involutions = sum(mul(p, p) == identity for p in ps)
        hs = [swap(p) for p in ps]
        for h in hs:
            assert sum(wreath(h, k) == wreath(k, h) for k in hs) == involutions
