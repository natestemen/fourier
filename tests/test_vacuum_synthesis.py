from itertools import combinations, product
from math import comb, cosh, exp, pi, sin, sinh, sqrt
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from vacuum_synthesis import (  # noqa: E402
    balanced, direct_decoder, exact_masks, exact_slots_from_truth_table,
    interpolated_difference, pair_overlap, response_walk, shell_ratios, sign,
    spin_masses, walsh, whole_pairs,
)


@pytest.mark.parametrize("k", [4, 5, 6, 7, 8])
def test_exact_probe_affine_walsh_decoding(k):
    masks = exact_masks(k)
    assert max(min(s.bit_count(), 2 * k - s.bit_count()) for s in masks) == k - 1 - (k % 4 == 0)
    # Every allowed parity word occurs. Choose one balanced orientation per word.
    for p in range(1 << k):
        if (p.bit_count() - k) % 2:
            continue
        mixed = [i for i in range(k) if p >> i & 1]
        doubles = [i for i in range(k) if not p >> i & 1][:(k - len(mixed)) // 2]
        z = sum(1 << (2 * i) for i in mixed) + sum(3 << (2 * i) for i in doubles)
        amplitudes = walsh([(-1) ** ((s & z).bit_count()) for s in masks])
        word = int(np.argmax(abs(amplitudes)))
        assert abs(amplitudes[word]) == len(masks)
        if k % 4 == 2:
            word |= (word.bit_count() % 2) << (k - 1)
        assert (-1) ** ((k - word.bit_count()) // 2) == sign(z)


@pytest.mark.parametrize("k", [4, 5, 6])
def test_exact_lower_bound_from_all_balanced_pairs(k):
    slots, allowed = exact_slots_from_truth_table(2 * k)
    assert slots == k - 1 - (k % 4 == 0)
    expected = set(map(whole_pairs, range(1 << k)))
    if k % 4 == 0:
        transversal = sum(1 << (2 * i) for i in range(k))
        expected |= {e ^ transversal for e in expected}
    assert allowed == expected


@pytest.mark.parametrize("k", [4, 5, 6])
def test_pointwise_prediction_and_full_error_shells(k):
    n = 2 * k
    signs = np.array([sign(x) for x in range(1 << n)])
    weights = np.array([x.bit_count() for x in range(1 << n)])
    for d in range(k // 2 + 1):
        z = whole_pairs((1 << d) - 1) + sum(1 << (2 * i) for i in range(d, k - d))
        assert z in balanced(n)
        ratios = shell_ratios(n, z)
        assert ratios[0] == ratios[-1] == 1
        assert np.max(abs(ratios[1:-1])) <= 5 / (n + 1)
        rel_signs = signs[z] * signs[z ^ np.arange(1 << n)]
        np.testing.assert_allclose(np.bincount(weights, rel_signs) / np.bincount(weights), ratios)
        for t in range(k):
            probabilities = direct_decoder(n, t, z)
            q = 2 * sum(comb(n, j) for j in range(t + 1)) / (1 << n)
            assert probabilities.sum() == pytest.approx(1)
            assert probabilities[z] == pytest.approx(q)
            assert signs[z] * (probabilities @ signs) >= q - 5 / (n + 1) - 1e-13


def test_twisted_pair_matrix_element_and_angular_decay():
    def pair(a, b, t):
        return np.array([np.exp(-1j * t), b, a, -a * b * np.exp(1j * t)]) / 2

    for (a, b), s, theta, phi in product(
        product((-1, 1), repeat=2), (0, 0.17, 0.5), (0, 0.43, 2.9), (0, 1.2, 4.8)
    ):
        c, v = cosh(s / 2), sinh(s / 2)
        gate = np.array([[c, v], [v, c]])
        actual = np.vdot(pair(a, b, theta), np.kron(gate, gate) @ pair(a, b, phi))
        assert actual == pytest.approx(pair_overlap(a, b, theta, phi, s), abs=1e-13)
        assert abs(actual) <= cosh(s) * exp(-sin((theta - phi) / 2) ** 2 / 4) + 1e-13


@pytest.mark.parametrize("k", [3, 4, 5])
def test_slice_spin_projection_for_all_linear_twists(k):
    masses = spin_masses(2 * k)
    np.testing.assert_allclose(masses.sum(axis=0), 1, atol=1e-13)
    assert np.max(abs(masses[(k + 1) % 2::2, 0])) < 1e-13
    spins = np.arange(k + 1)
    assert (spins * (spins + 1)) @ masses[:, 0] == pytest.approx(
        k - k * k / ((2 * k - 1) * (2 * k - 3)))
    # Compare all twists with the exact spectrum of the unprojected Walsh amplitudes.
    for mask in range(1 << (2 * k)):
        data = np.zeros(1 << (2 * k))
        for z in balanced(2 * k):
            data[z] = sign(z) * (-1) ** ((mask & z).bit_count())
        x_law = walsh(data) ** 2 / (len(balanced(2 * k)) * len(data))
        second = sum((k - x.bit_count()) ** 2 * p for x, p in enumerate(x_law))
        assert second == pytest.approx((spins * (spins + 1)) @ masses[:, mask] / 2)
        for r in range(k + 1):
            assert masses[r:, mask].sum() <= 4 * sqrt(pi) * exp(-r * r / (5 * k))


@pytest.mark.parametrize("m", [2, 3, 4, 5])
def test_even_cube_and_address_walk(m):
    for x in range(1 << m):
        permutation = []
        for i in range(m):
            block = (2, 0, 1, 3) if x >> i & 1 else (0, 1, 2, 3)
            permutation.extend(4 * i + value for value in block)
        assert sum(a > b for a, b in combinations(permutation, 2)) % 2 == 0
        z = sum((value % 2) << i for i, value in enumerate(permutation))
        assert sum(((z >> i) & 3) == 3 for i in range(0, 4 * m, 2)) == x.bit_count()
        for d in (1, 2, 5, 9):
            ideal = np.cos(d * np.arccos(1 - 2 * x.bit_count() / m))
            assert response_walk(z, m, d) == pytest.approx(ideal, abs=1e-13)


@pytest.mark.parametrize("m", [24, 64, 126, 256, 1000])
def test_central_chebyshev_variation(m):
    for width in {1, m // 8, m // 4 - 1}:
        x = np.arange(-width, width + 2)
        for d in range(1, m // 8 + 1, 2):
            a = np.cos(d * np.arccos(-2 * x / m))
            assert np.mean(np.diff(a) ** 2) >= (d / (pi * m)) ** 2


@pytest.mark.parametrize("m", [12, 32, 64, 122])
def test_discrete_odd_part_interpolation(m):
    for j in (m // 4, m // 2, 3 * m // 4 - 1):
        for degree in range(1, m // 4 + 1):
            def poly(x):
                return (x + 1) ** degree - 3 * (x - 2) ** (degree // 2)
            assert interpolated_difference(poly, m, j, degree) == poly(j + 1) - poly(j)


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_radial_casimir_and_commutator(k):
    words = balanced(2 * k)
    counts = np.array([sum(((z >> i) & 3) == 3 for i in range(0, 2 * k, 2))
                       for z in words])
    radial = np.eye(k // 2 + 1)[counts]
    radial /= np.sqrt(radial.sum(axis=0))
    adjacency = np.array([[int((z ^ w).bit_count() == 2) for w in words] for z in words])
    casimir = radial.T @ (adjacency + k * np.eye(len(words))) @ radial
    expected = [2 * (i + 1) * sqrt((k - 2 * i) * (k - 2 * i - 1)) for i in range(k // 2)]
    np.testing.assert_allclose(np.diag(casimir, 1), expected, atol=1e-13)
    profile = np.cos(np.arange(k // 2 + 1) * 0.71)
    comm = casimir @ np.diag(profile) - np.diag(profile) @ casimir
    np.testing.assert_allclose(np.diag(comm, 1), np.diff(profile) * expected, atol=1e-13)


@pytest.mark.parametrize("b", [4, 8, 12, 16])
def test_long_row_growth_under_extension(b):
    from collections import defaultdict
    from fractions import Fraction
    from math import prod
    from plancherel_path import addable, growth

    for length in (b // 2, b):
        prefix = (length, b - length) if length < b else (length,)
        law = {prefix: Fraction(1)}
        for _ in range(b):
            new = defaultdict(Fraction)
            for shape, mass in law.items():
                r = shape[0]
                hooks = [r - j + sum(width >= j for width in shape) for j in range(1, r + 1)]
                row_prob = prod(Fraction(h, h + 1) for h in hooks)
                probabilities = growth(shape)
                assert row_prob == probabilities[r]
                assert row_prob <= Fraction(8, r // 2 + 9)
                for x, child in addable(shape).items():
                    new[child] += mass * probabilities[x]
            law = new
        assert sum(law.values()) == 1
        second = sum(p * (max(shape[0], len(shape)) - length) ** 2
                     for shape, p in law.items())
        assert second <= 64 + 64 ** 2
