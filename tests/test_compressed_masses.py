"""Geometry, translation and fixed-point checks for both residue geometries."""
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from math import comb, prod
from random import Random

import pytest

from experiments.compressed_masses import (
    Box, _convolve, _interact, _translate, geometry, residues,
)


def _check_tree(sites, d):
    tree = geometry(sites, d)
    m = len(sites)
    assert len(tree.pairs) <= 4 * (m - 1)
    assert len(tree.children) <= 10 * m
    members = {}
    for node, children in tree.children.items():
        direct = [t for t in sites if t >> node.level == node.index]
        assert direct
        if node.level:
            assert 1 <= len(children) <= 2
            assert sorted(t for c in children for t in members[c]) == direct
        members[node] = direct
    assert members[Box(d, 0)] == sites
    visits = Counter()
    for a, b in tree.pairs:
        assert a.level == b.level
        assert b.index - a.index in (2, 3)
        assert b.index // 2 - a.index // 2 == 1
        visits.update(product(members[a], members[b]))
    assert visits == Counter((i, j) for i, j in combinations(sites, 2) if j - i > 1)


def test_geometry_all_subsets_and_unary_spines():
    for length in range(1, 9):
        for sites in combinations(range(8), length):
            _check_tree(list(sites), 3)
    _check_tree([0, 1, (1 << 500) - 2, (1 << 500) - 1], 500)
    _check_tree([1 << i for i in range(65)], 65)
    _check_tree(list(range(129)), 8)
    rng = Random(37)
    for d in range(6, 28):
        _check_tree(sorted(rng.sample(range(1 << d), 42)), d)


def test_balanced_digits_for_signed_convolutions():
    rng = Random(64)
    for bits in (0, 1, 9, 320):
        for n, m in ((1, 1), (2, 7), (12, 11)):
            a = [rng.randint(-(1 << bits), 0) for _ in range(n)]
            b = [rng.randint(-(1 << bits), 1 << bits) for _ in range(m)]
            assert _convolve(a, b) == [
                sum(x * y for i, x in enumerate(a) for j, y in enumerate(b) if i + j == k)
                for k in range(n + m - 1)
            ]


@pytest.mark.parametrize("down", [False, True])
def test_compressed_translation_against_binomial_sum(down):
    rng = Random(13)
    frac = 96
    for index in (1, 16, 29, 31):
        a, b = Box(8, 0), Box(3, index)
        delta = Fraction(b.center2 - a.center2, 1 << a.level)
        ratio = Fraction(1 << b.level, 1 << a.level)
        v = [rng.randint(-(1 << frac), 1 << frac) for _ in range(12)]
        out = _translate(v, a, b, frac, down=down)
        expected = [Fraction(0)] * len(v)
        for k in range(len(v)):
            for i in range(k + 1):
                factor = comb(k, i) * delta**(k - i) * ratio**i
                expected[i if down else k] += factor * v[k if down else i]
        assert out == [val // 1 for val in expected]


@pytest.mark.parametrize("j", [-3, -2, 2, 3])
def test_total_degree_kernel_including_zero_net_charge(j):
    m = [0, -31, 6, -93, 122, 13, 43, -7]
    out = _interact(m, 6, j, 72)
    for k, value in enumerate(out):
        coeff = sum(
            Fraction((-1) ** (k + 1) * comb(k + i, k) * m[i],
                     (k + i) * (2 * j) ** (k + i))
            for i in range(len(m) - k) if k + i
        )
        assert value == coeff // 1


def _compare(sites, d, bits):
    star = len(sites) % 2
    x, y = sites[1 - star::2], sites[star::2]
    mx, my = residues(x, y, d, bits, capacity=17)
    for own, other, masses in ((x, y, mx), (y, x, my)):
        for t, n in zip(own, masses, strict=True):
            exact = Fraction(prod(abs(t - s) for s in other),
                             prod(abs(t - s) for s in own if s != t))
            computed = Fraction(n, 1 << (bits + 2 * d + 2))
            assert n > 0
            assert abs(computed - exact) * (1 << bits) <= exact


def test_relative_precision_dense_sparse_padded():
    for m in range(9):
        for points in combinations(range(8), m):
            _compare(points, 3, 5)
    _compare([0, 1, 2, 3, 1020, 1021, 1022, 1023], 10, 44)
    _compare([0, 1, 17, 2051, (1 << 21) - 1], 21, 56)


@pytest.mark.parametrize("x,y", [([3], [3]), ([2], [3]), ([0, 2], []),
                                 ([-1], []), ([8], []), ([2, 0], [1])])
def test_reject_invalid_sites(x, y):
    with pytest.raises(ValueError):
        residues(x, y, 3, 5)
