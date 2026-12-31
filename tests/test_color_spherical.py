"""Check the compact transfer against tensor words and angular coefficients."""

from fractions import Fraction
from itertools import product
from math import comb, factorial, prod, sqrt

import numpy as np
import pytest

from experiments.color_flag import act, factor, givens, spin_row, suffix_moment
from experiments.color_spherical import (
    count_amplitude, count_probability, ladder_mass, radial_mode, radial_probability,
    suffix_cdf,
)


def _counts(length, total):
    if length == 1:
        yield (total,)
        return
    for x in range(total+1):
        for rest in _counts(length-1, total-x):
            yield (x,)+rest


@pytest.mark.parametrize("p,d,u", [(1, 3, 0), (2, 5, 1), (3, 8, 8), (5, 6, 4), (7, 15, 3)])
def test_suffix_law_against_all_moments(p, d, u):
    theta = (d,)*p+(0,)
    actual = Fraction(0)
    for total in range(u+1):
        normalizer = Fraction(comb(d, u), comb(d+u+p, u))
        norm = Fraction(ladder_mass(p, u, total), comb(p+total-1, total))
        row = Fraction(0)
        for counts in _counts(p, total):
            weight = suffix_moment(theta, counts)
            amplitude_sq = normalizer*norm*weight/prod(map(factorial, counts))
            assert count_probability(d, u, counts) == amplitude_sq
            row += amplitude_sq
        assert row == radial_probability(p, d, u, total)
        actual += row
    assert actual == 1


@pytest.mark.parametrize("p,d,u", [
    (1, 1, 0), (1, 1, 1), (2, 6, 2), (6, 200, 3), (15, 23, 19),
    (57, 400, 385), (100, 400, 400),
])
def test_radial_mode_and_tails(p, d, u):
    row = [radial_probability(p, d, u, n) for n in range(u+1)]
    mode = radial_mode(p, d, u)
    assert row[mode] == max(row)
    assert sum(row) == 1
    assert all(y*y >= x*z for x, y, z in zip(row, row[1:], row[2:]))
    width = int(2/row[mode])+1
    for i, v in enumerate(row):
        assert v*2**(abs(mode-i)//width) <= row[mode]
    if p == 1:
        np.testing.assert_allclose([count_amplitude(d, u, (r,)) for r in range(u+1)],
                                   spin_row(d, u), atol=1.e-14)


def test_suffix_boundary_and_anisotropy():
    assert suffix_cdf(1, 8, 8, 0) == 1
    assert count_probability(3, 1, (0, 0, 1)) == Fraction(5, 2)*count_probability(3, 1, (1, 0, 0))
    assert count_probability(3, 1, (1, 1, 0)) == 0
    with pytest.raises(ValueError):
        radial_probability(2, 1, 2, 0)


def _replace(words, i, j):
    """Matrix of the sum of one-letter replacements on a weight space."""
    target = {}
    entries = []
    for col, w in enumerate(words):
        for slot, x in enumerate(w):
            if x == j:
                out = w[:slot]+(i,)+w[slot+1:]
                entries.append((target.setdefault(out, len(target)), col))
    matrix = np.zeros((len(target), len(words)))
    for row, col in entries:
        matrix[row, col] += 1
    return list(target), matrix


def _incoming(p, t):
    """Construct det^t by simple-root kernels, then split by slot transpositions."""
    q = p+1
    words = [w for w in product(range(q), repeat=q*t)
             if all(w.count(x) == t for x in range(q))]
    penalty = np.zeros((len(words), len(words)))
    for i in range(p-1):
        _, raising = _replace(words, i, i+1)
        penalty += raising.T @ raising
    vals, basis = np.linalg.eigh(penalty)
    det = basis[:, vals < 1.e-9]
    slots = np.zeros_like(penalty)
    for col, word in enumerate(words):
        for a in range(q*t):
            for b in range(a):
                swapped = list(word)
                swapped[a], swapped[b] = swapped[b], swapped[a]
                slots[words.index(tuple(swapped)), col] += 1.
    vals, basis = np.linalg.eigh(det.T @ slots @ det)
    for u in range(t+1):
        shape = (t+u,)+(t,)*(p-1)+(t-u,)
        content = sum(j-i for i, width in enumerate(shape) for j in range(width))
        sector = det @ basis[:, np.isclose(vals, content)]
        assert sector.shape[1]
        yield u, words, sector


@pytest.mark.parametrize("p,t,d", [(1, 4, 3), (2, 2, 1), (2, 2, 2), (3, 1, 3)])
def test_all_slot_copies_and_angular_phase(p, t, d):
    """Compare every compact column with the original complex shear.

    The direct reference applies a tensor power, without count expansion.
    The compact reconstruction expands each output in its ladder coordinates.
    """
    q = p+1
    theta = (d,)*p+(0,)
    g = np.eye(q)
    for i in range(p):
        g = g @ givens(q, i, p, .3+.12*i, .48+1.2*i)
    _, shear = factor(g)
    for u, words, incoming in _incoming(p, t):
        if u > d:
            continue
        count = incoming.shape[1]

        def indices(w):
            return np.ravel_multi_index(np.array(w).T, (q,)*(q*t))

        initial = np.zeros((q**(q*t), count))
        initial[indices(words)] = incoming
        angular = np.zeros_like(initial, dtype=complex)
        for total in range(t+1):
            for counts in _counts(p, total):
                output, target = incoming, words
                for i, r in enumerate(counts):
                    for step in range(1, r+1):
                        target, transfer = _replace(target, i, p)
                        output = transfer @ output/step
                if total > u:
                    np.testing.assert_allclose(output, 0., atol=1.e-12)
                    continue
                norm_sq = ladder_mass(p, u, total)/(comb(p+total-1, total)
                                                    *prod(map(factorial, counts)))
                compact = output/sqrt(norm_sq)
                np.testing.assert_allclose(compact.T @ compact, np.eye(count), atol=1.e-12)
                angular_factor = prod((-shear[i, -1])**r for i, r in enumerate(counts))
                angular_factor /= sqrt(suffix_moment(theta, counts))
                angular[indices(target)] += count_amplitude(d, u, counts)*angular_factor*compact
        reference = act(shear, q*t, initial)*sqrt(comb(d, u)/comb(d+u+p, u))
        np.testing.assert_allclose(angular, reference, atol=2.e-12)
