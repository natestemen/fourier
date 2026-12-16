"""Check the two stripe interfaces and where the unique-history proof stops."""

from fractions import Fraction
from itertools import combinations, product
from math import prod
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from fused_frontier import (compose, entropy, filter_weights, filtered_product,  # noqa: E402
                            layers, report, schedules)
from pieri_stream import strip  # noqa: E402
from strip_exchange import ribbons  # noqa: E402


def _blocks(grid, r, s, width, order=None):
    start = (3, 2, 1)
    if grid:
        end = {(2, 2): start, (1, 3): (3+width, 2+width, 1),
               (3, 1): (2, 1, 1) if width == 1 else (2,)}[r, s]
    else:
        end = (3+width, 2+width, 1+width, width)
    return list(layers(r, s, width, start, end, grid=grid, order=order))


@pytest.mark.parametrize("grid,width", product((False, True), (1, 2)))
def test_stripes_keep_all_new_vertices_and_all_probabilities(grid, width):
    for r, s in ((1, 3), (3, 1)):
        seq = _blocks(grid, r, s, width)
        assert len({p for _, p, _ in seq}) == r*s
        u, stochastic, multiplicities, bits = compose(seq)
        np.testing.assert_allclose(u.T @ u, np.eye(len(u)), atol=1e-12)
        assert multiplicities.max() == 1
        np.testing.assert_allclose(u*u, stochastic, atol=1e-13)
        assert bits == pytest.approx(entropy(u*u), abs=1e-12)


@pytest.mark.parametrize("grid,width", product((False, True), (1, 2)))
def test_wavefront_marginals_orders_and_the_first_hidden_vertex(grid, width):
    ref = None
    for order in schedules(2, 2):
        blocks = _blocks(grid, 2, 2, width, order)
        for key, pos, a in blocks:
            np.testing.assert_allclose((a*a).sum(axis=0), 1, atol=1e-12)
            np.testing.assert_allclose((a*a).sum(axis=1), 1, atol=1e-12)
        stats = {key: sorted((a*a).max(axis=0)) for key, _, a in blocks}
        if ref is None:
            ref = stats
        for key in stats:
            np.testing.assert_allclose(stats[key], ref[key], atol=1e-12)
        for part in (blocks[:3], blocks[1:]):
            assert report(part)["max_histories"] == 1
        u, stochastic, multiplicities, bits = compose(blocks)
        assert multiplicities.max() >= 2
        assert np.max(abs(stochastic-u*u)) > .001
        assert abs(bits-entropy(u*u)) > .001


@pytest.mark.parametrize("grid,end,change", [
    (False, (4, 3), Fraction(4, 81)), (True, (2, 1), Fraction(1, 54)),
])
def test_small_interference_values(grid, end, change):
    seq = list(layers(2, 2, 1, (2, 1), end, grid=grid))
    assert report(seq)["max_probability_change"] == pytest.approx(float(change), abs=1e-14)


def _entry_sq(x, y, t, s):
    return Fraction(prod(abs(j-s) for j in x if j != t)*prod(abs(i-t) for i in y if i != s),
                    prod(abs(j-t) for j in x if j != t)*prod(abs(i-s) for i in y if i != s))


def test_local_pattern_for_grid_inside_arbitrary_valid_surroundings():
    checked = 0
    for sites in combinations(range(9), 5):
        k = tuple(reversed(sites))
        for v0, v4, h0, h4 in product(range(2), repeat=4):
            v, h = (v0, 1, 0, 1, v4), (h0, 1, 0, 0, h4)
            r = tuple(a+b for a, b in zip(k, v))
            s = tuple(a+b for a, b in zip(k, h))
            assert strip(k, r, -1) and strip(k, s, 1)
            xs = {a-i for i, a in enumerate(s+(0,))}
            ys = {a-i-1 for i, a in enumerate(r)}
            x, y = xs-ys, ys-xs
            q, low, high = s[2]-2, r[2]-3, r[1]-2
            assert q in x and low in y and high in y and low+1 == q < high
            assert all(z <= low or z >= high or z == q for z in x | y)
            for p in (low, high):
                assert _entry_sq(x, y, q, p) >= Fraction(1, (abs(q-p)+1)**2)
            checked += 1
    assert checked == 2016


def test_panel_pattern_survives_zero_gaps_and_external_ribbons():
    checked = 0
    for gaps in product(range(3), repeat=6):
        shape = tuple(1+sum(gaps[i:]) for i in range(7))
        for a, b in product(range(3), repeat=2):
            v, h = (1, 0, 1, 0, 0, 0, 0), (a, 0, 0, 0, 1, 0, b)
            mid = tuple(x+y for x, y in zip(shape, v))
            end = tuple(x+y for x, y in zip(mid, h))
            if any(t < u for w in (mid, end) for t, u in zip(w, w[1:])) or not strip(mid, end, 1):
                continue
            z = ribbons(shape, end)
            low, high = end[4]-5, end[2]-3
            assert z.low.index(high) == z.low.index(low)+1
            assert all(z.high[z.low.index(i)] == i for i in (low, high))
            x = tuple(i+1 for i in z.high)
            for y in (low, high):
                assert _entry_sq(x, z.low, low+1, y) >= Fraction(1, (abs(low+1-y)+1)**2)
            checked += 1
    assert checked > 500


@pytest.mark.parametrize("grid", [False, True])
def test_positive_spacers_and_phase_marked_product(grid):
    start = (2, 1)
    end = start if grid else (4, 3, 2)
    seq = list(layers(2, 2, ((2, 1), (2, 1)), start, end, grid=grid))
    u, _, histories, _ = compose(seq)
    n = len(u)
    assert histories.max() == 2
    np.testing.assert_allclose(u.T @ u, np.eye(n), atol=1e-13)
    bad = np.eye(n, dtype=bool)[:4]
    filtered = filtered_product(seq, bad)
    # Integrate the matrix polynomial independently at roots of unity.
    samples = []
    for z in np.exp(2j*np.pi*np.arange(16)/16):
        a = np.eye(n)
        for (_, _, step), mask in zip(seq, bad, strict=True):
            a = step @ (np.where(mask, z, 1)[:, None] * a)
        samples.append(abs(1+z)**4 * a / 6)
    np.testing.assert_allclose(np.mean(samples, axis=0), filtered, atol=1e-13)
    assert np.linalg.norm(filtered - u) <= 4*np.sqrt(3)
    # With every input bad the degree is four, above the cutoff.
    np.testing.assert_allclose(filtered_product(seq, np.ones_like(bad)), 0)
    np.testing.assert_allclose(filtered_product(seq, np.zeros_like(bad)), u)


def test_filter_degree_and_second_moment_including_small_batches():
    for s in range(1, 161):
        m = s//4+1
        c = filter_weights(s)
        assert 2*(len(c)-1) <= s
        assert 3*c[0] == 2*m**3 + m
        assert c[0] - (c[1] if len(c) > 1 else 0) == m
