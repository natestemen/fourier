"""Deterministic geometry and integer costs for joined and sparse passes."""
from math import isqrt
from random import Random

import pytest


def _transpose(rows):
    return tuple(sum(x > i for x in rows) for i in range(max(rows, default=0)))


@pytest.mark.parametrize("g,h,p", [(1, 4, 2), (2, 3, 1), (4, 3, 2), (7, 5, 3)])
def test_joined_pass_profiles(g, h, p):
    rng = Random(17+g)
    for _ in range(10):
        blocks = []
        level = 0
        for _ in range(g):
            level += 2*g*p+rng.randrange(3)
            blocks.append(level)
        ideal = tuple(x for x in reversed(blocks) for _ in range(h))
        initial_width = ideal[0]
        peak = ideal
        for j in range(g):
            q = len(ideal)
            assert q == (g-j)*h
            assert all(ideal[i]-ideal[i+h] >= 2*g*p for i in range(q-h))
            assert all(abs(x-y) <= j*p for x, y in zip(peak, ideal, strict=True))
            # Sorted coordinatewise deletions stay between peak-p and peak.
            mu = tuple(sorted((x-rng.randrange(p+1) for x in peak), reverse=True))
            assert all(x-p <= y <= x for x, y in zip(peak, mu, strict=True))
            width = ideal[0]+(j+1)*p
            cut = tuple(x+j*p for x in ideal[h:])
            assert all(peak[i+h] <= x <= peak[i] for i, x in enumerate(cut))
            assert 0 <= width*h-sum(peak)+sum(cut) <= (2*j+1)*p*q
            old, new = _transpose(cut), _transpose(peak)
            old += (0,)*(len(new)-len(old))
            for step in range(1, h+1):
                nxt = tuple(min(x+1, y) for x, y in zip(old, new, strict=True))
                assert nxt == tuple(sorted(nxt, reverse=True))
                old = nxt
            assert old == new
            lower = tuple(width-x for x in reversed(cut))
            reflected = tuple(width-x for x in reversed(mu))
            assert max(reflected[q-h:]) <= (2*j+2)*p
            start = tuple(sorted((max(0, x-rng.randrange(p+1))
                                  for x in reflected[:q-h]), reverse=True))
            floor = _transpose(tuple(max(0, x-p) for x in lower))
            for source in (start, lower):
                assert len(floor) <= len(_transpose(source))
                assert all(x <= y for x, y in zip(floor, _transpose(source)))
                assert 0 <= sum(source)-sum(floor) <= (2*j+2)*q*p
            peak = reflected[:q-h]
            ideal = tuple(width-x for x in reversed(ideal[h:]))
            assert width <= initial_width+g*g*p
        assert not ideal and not peak


@pytest.mark.parametrize("base", [2, 3, 7])
@pytest.mark.parametrize("degree", [1, 2, 3])
def test_sparse_pass_integer_charges(base, degree):
    # B=base^6, K=B^10, eta=degree/6. Every exponent here is integral.
    b = base**6
    k = b**10
    t = k//b
    ratio = base**degree
    narrow, short = t//(ratio*ratio), t//ratio
    windows = t//narrow
    budget = k*t*t//ratio
    assert k*t*short == budget
    assert windows*k*k <= budget
    assert t*t//ratio**3 == narrow*short
    corners = isqrt(k*k*narrow//t)
    assert windows*narrow*t*corners == budget
    assert windows*narrow*k*isqrt(narrow*t) == budget
    assert windows**3*k*(t*narrow)**4 <= budget**3
    assert windows**2*(t*narrow)**3 <= budget**2
