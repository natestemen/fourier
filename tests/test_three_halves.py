"""Exact public inequalities and moving-slab checks for docs/qft/routing/three-halves.md."""

from collections import Counter
from fractions import Fraction as F
from itertools import combinations_with_replacement
from math import isqrt
from pathlib import Path
from random import Random
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from three_halves import bands, corner_cap, layout, orientation, scales, slabs


@pytest.mark.parametrize("n", [1, 4, 11, 49, 101, 256, 997, 10**9, 2**120, 2**320 + 1])
def test_rounded_scale_distortions(n):
    size = min(n, 500)
    for b in sorted(set(range(1, size+1)) | {n, isqrt(n), n//2+1}):
        p = scales(n, b)
        l, w, z = p.rounding, p.long_row, p.target
        assert (l-1)**10 < n*b**4 <= l**10
        assert (w-1)**10*b**2 < n**7 <= w**10*b**2
        assert (z-1)**10 < n**3*b**2 <= z**10
        if p.direct:
            assert b <= z
        else:
            assert w <= 2*l*z and n <= w*z
            assert b*w <= 2*z*z*l
            assert l*l*n <= 4*b*b*z*z
            assert n*l*l <= 4*z**4 and b <= z*z
            assert corner_cap(n, b) <= 6*z+1


@pytest.mark.parametrize("k", [2, 3, 9, 100, 2**65+3])
def test_exact_join_of_direct_and_rounded(k):
    n, b = k**8, k**3
    p = scales(n, b)
    assert (p.rounding, p.long_row, p.target) == (k**2, k**5, k**3)
    assert p.direct and not scales(n, b+1).direct
    assert n**3*b**12 == (b*b)**10


def test_dyadic_pairs_and_run_subdivision():
    for b in (63, 1024, 2**23+7, 2**48, 2**80):
        w = b//3
        for n in (2*b, 4*b, b*b):
            z = scales(n, b).target
            for a, c in combinations_with_replacement(bands(w), 2):
                assert a[0]*c[1] <= w
                mode = orientation(n, b, a, c)
                if mode == "HH":
                    assert max(a[0], c[0])*z <= w
                elif mode == "VV":
                    assert max(a[1], c[1])*z <= w
                else:
                    assert a[0] < z and c[1] < z
                assert b <= z*z
        for h in range(1, min(w, 120)+1):
            z = scales(2*b, b).target
            pieces = (h+z-1)//z
            assert (pieces-1)*z < h <= pieces*z


def test_layout_calls_and_fixed_log_degree():
    # Separate the elementary constant C in (7). All dimensions are integers.
    assert F(3, 4) < F(19, 20)**5
    assert F(19, 20) + F(2, 256) < 1
    for log_m in (3, 20, 50):
        m = 1 << log_m
        for k in (1200, 2000, 8000, 12000):
            b = 2**k + 7
            t, w, j, u = layout(b, m)
            assert 32*w <= u*u and u*m*j <= 2*b
            assert m**5 * w**6 * m <= b**6
            # Fifth power of the secondary coefficient before the absolute constant.
            assert (m*m*t**5*j)**5 * u**6 * t**5 <= 64*m**4*b**6
            assert j == t**30


def test_both_seed_orders_are_standard_and_slab_is_straight():
    rng = Random(1881)
    for rows in [4, 14, 30, 55, 110, 180]:
        for _ in range(5):
            shape = sorted([rng.randint(1, 155) for _ in range(rows)], reverse=True)
            w = sum(shape)
            u = 2*isqrt(2*w)+3
            parts = list(slabs(shape, w, u))
            assert max(Counter(i for i, _ in parts).values()) <= 2*((w+u-1)//u)+1
            seed = []
            for _, slab in parts:
                assert len(slab) <= u
                top, left = min(r for r, _ in slab), min(c for _, c in slab)
                local = {(r-top, c-left) for r, c in slab}
                for r, c in local:
                    assert not r or (r-1, c) in local
                    assert not c or (r, c-1) in local
                step = rng.choice([1, -1])
                seed.extend(sorted(slab, key=lambda v: v[::step]))
            pos = {x: i for i, x in enumerate(seed)}
            assert len(pos) == len(seed) == w
            for (i, j), rank in pos.items():
                assert j < shape[i]
                assert not i or pos[i-1, j] < rank
                assert not j or pos[i, j-1] < rank


def test_random_deletions_at_rounded_cut():
    rng = Random(998)
    for _ in range(100):
        shape = sorted((rng.randint(1, 200) for _ in range(rng.randint(1, 150))),
                       reverse=True)
        n = sum(shape)
        b = rng.randint(1, n)
        p = scales(n, b)
        word = [v//p.rounding*p.rounding for v in shape]
        for _ in range(min(b, sum(word), 300)):
            i = rng.choice([i for i, v in enumerate(word)
                            if v and (i == len(word)-1 or v > word[i+1])])
            word[i] -= 1
        assert len(set(word)-{0}) <= corner_cap(n, b)
