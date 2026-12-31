"""Finite-dimensional checks for the fixed matching phase reduction."""

from fractions import Fraction
from itertools import combinations, permutations, product
from math import factorial
from random import Random

import numpy as np
import pytest

from experiments.frame_resource import fourier_blocks
from experiments.origins_major import (
    cycle_transition, cyclic_digits, decode, decode_by_resorting, major,
    naive_pair_test, phase_product, two_row_mass, walsh_bits,
)


def inversion_count(g):
    return sum(a > b for a, b in combinations(g, 2))


def test_digit_and_chord_conventions():
    for n in range(1, 8):
        for g in permutations(range(1, n+1)):
            digits = cyclic_digits(g)
            assert sum(digits) == major(g)
            p = []
            for size, a in enumerate(digits, 1):
                assert 0 <= a < size
                p = [1+(x-1-a) % size for x in p+[size]]
            assert tuple(p) == g
            if n % 2 == 0:
                chords = [sorted(g[i:i+2]) for i in range(0, n, 2)]
                crosses = sum(a < c < b < d or c < a < d < b
                              for (a, b), (c, d) in combinations(chords, 2))
                assert (crosses + inversion_count(g) - major(g)) % 2 == 0


def test_charge_projectors_against_direct_transform():
    n = 4
    blocks = fourier_blocks(n)
    digits = np.array([cyclic_digits(g) for g in permutations(range(1, n+1))])
    for charges in product(*(range(i) for i in range(1, n+1))):
        freq = np.asarray(charges) / np.arange(1, n+1)
        state = np.exp(-2j*np.pi * (digits @ freq)) / np.sqrt(factorial(n))
        for shape, b in blocks.items():
            np.testing.assert_allclose(cycle_transition(shape, charges), b @ state,
                                       atol=2e-14)


def test_simultaneous_comparison_masks_with_idle_slots():
    rand = Random(1931)
    n = 22
    for _ in range(24):
        g = rand.sample(range(n), n)
        q = rand.sample(range(n), 20)
        quads = [q[i:i+4] for i in range(0, len(q), 4)]
        bits = []
        for a, b, c, d in quads:
            u, v = inversion_count((g[a], g[b], g[c])), inversion_count((g[a], g[b], g[d]))
            bits.append((u+v) % 2)
        assert walsh_bits(g, quads) == bits
        for mask in range(1 << len(bits)):
            dot = sum(x for i, x in enumerate(bits) if mask >> i & 1)
            assert phase_product(g, quads, mask) == (-1)**dot


@pytest.mark.parametrize("n", [8, 16, 32, 64, 128])
def test_window_decoder_agrees_with_resorting(n):
    rand = Random(671+n)
    base = tuple(range(1, n+1))
    cases = [base, base[::-1], base[::2]+base[1::2]]
    cases.extend(tuple(rand.sample(base, n)) for _ in range(8))
    for g in cases:
        assert decode(g) == decode_by_resorting(g) == g


@pytest.mark.parametrize("n,expected", [(2, 1), (4, Fraction(8, 9)), (6, Fraction(34, 45))])
def test_matching_spectrum(n, expected):
    blocks = fourier_blocks(n)
    signs = np.array([(-1)**major(g) for g in permutations(range(n))])
    for b in blocks.values():
        assert np.linalg.matrix_rank(b @ signs, tol=1e-11) <= 1
    probs = naive_pair_test(n)
    m = n//2
    assert two_row_mass(m) == expected
    assert probs[m, m] == pytest.approx(float(expected))
    assert sum(p for shape, p in probs.items() if len(shape) <= 2) == pytest.approx(float(expected))
    assert sum(probs.values()) == pytest.approx(1)


def test_blinded_interval_makes_two_labels_indistinguishable():
    # All permutations just before the phase. Even allowing the central
    # labels to move anywhere within B, the blinded gate cannot tell.
    n = 8
    interval = range(3, 7)

    def blind(g):
        return sum(x > y for x, y in zip(g[::2], g[1::2])
                   if x not in interval or y not in interval) % 2

    misses = 0
    for g in permutations(range(1, n+1)):
        bit = blind(g)
        misses += bit != major(g) % 2
        for a, b in combinations(interval, 2):
            swap = tuple(a+b-v if v in (a, b) else v for v in g)
            assert blind(swap) == bit
    assert 0 < misses / factorial(n) <= len(list(combinations(interval, 2)))/(n-1)
