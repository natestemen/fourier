"""Exact monomial checks for the prime cyclic clock and its composite-size limit."""

from itertools import permutations, product
from math import comb

import numpy as np
import pytest


def _rooted_words(p):
    if p == 9:
        # Three copies each of 0, 3 and 6, rooted by fixing the last entry to 0.
        rows = sorted(set(permutations((0, 0, 3, 3, 3, 6, 6, 6))))
    else:
        rows = list(permutations(range(1, p)))
    return np.pad(np.array(rows), ((0, 0), (0, 1)))


class Actions:
    """Columns are pairs (destination, exponent), with phases exp(2 pi i e / p)."""

    def __init__(self, p):
        self.words = _rooted_words(p)
        self.index = {tuple(v): i for i, v in enumerate(self.words)}
        self.p = p
        self.identity = np.arange(len(self.words))
        self.zero = np.zeros(len(self.words), dtype=int)
        self.clock = self.indices(self.words * pow(2, -1, p) % p), self.zero

    def indices(self, words):
        return np.array([self.index[tuple(v)] for v in words])

    def action(self, a, twisted):
        moved = self.words[:, np.argsort(a)]
        rooted = (moved - moved[:, -1:]) % self.p
        exponent = (moved - self.words)[:, 1::2].sum(axis=1) % self.p
        return self.indices(rooted), exponent if twisted else self.zero

    def swap(self, i, j, twisted):
        a = np.arange(self.p)
        a[i], a[j] = j, i
        return self.action(a, twisted)

    def compose(self, *operators):
        image, phase = self.identity, self.zero
        for dest, exponent in reversed(operators):
            image, phase = dest[image], (phase + exponent[image]) % self.p
        return image, phase


@pytest.mark.parametrize("p", [5, 7, 9])
def test_local_relations_and_prime_boundary(p):
    m = Actions(p)
    left = [m.swap(i, i + 1, False) for i in range(p - 1)]
    other = [m.swap(i, i + 1, True) for i in range(p - 1)]
    for gens in (left, other):
        for i, u in enumerate(gens):
            np.testing.assert_equal(m.compose(u, u), (m.identity, m.zero))
            for j, v in enumerate(gens[:i]):
                if j == i - 1:
                    np.testing.assert_equal(m.compose(u, v, u), m.compose(v, u, v))
                else:
                    np.testing.assert_equal(m.compose(u, v), m.compose(v, u))
    for i in range(p - 2):
        np.testing.assert_equal(m.swap(i, i + 2, True), m.swap(i, i + 2, False))
    np.testing.assert_equal(m.compose(other[0], left[2]), m.compose(left[2], other[0]))
    b = m.compose(other[0], left[0])
    np.testing.assert_equal(b, (m.identity, (m.words[:, 1] - m.words[:, 0]) % p))
    for u in left:
        np.testing.assert_equal(m.compose(m.clock, u), m.compose(u, m.clock))
    np.testing.assert_equal(m.compose(m.clock, b), m.compose(b, b, m.clock))

    # Both actions are transitive on the basis, with the same underlying permutations.
    seen = {0}
    pending = [0]
    while pending:
        i = pending.pop()
        for image, _ in left:
            if image[i] not in seen:
                seen.add(image[i])
                pending.append(image[i])
    assert len(seen) == len(m.words)
    # Stabilizer of the initial word translates every entry by the same nonzero shift.
    shift = 3 if p == 9 else 1
    x = m.words[0]
    a = np.argsort((x + shift) % p, kind="stable")[np.argsort(np.argsort(x, kind="stable"))]
    image, phase = m.action(a, True)
    assert image[0] == 0
    assert phase[0] == (p // 2) * shift % p != 0  # excludes an invariant for T
    assert len(set(x)) == (3 if p == 9 else p)


def test_invariant_projections_in_a_mixed_basis():
    m = Actions(5)
    # A common basis change prevents checking only diagonal entries of the actions.
    size = len(m.words)
    mix = np.fft.fft(np.eye(size), norm="ortho")
    for twisted in (False, True):
        average = np.zeros((size, size), dtype=complex)
        for a in permutations(range(5)):
            image, phase = m.action(a, twisted)
            average += (mix[:, image] * np.exp(2j * np.pi * phase / 5)) @ mix.conj().T / 120
        expected = np.zeros((size, size))
        expected[0, 0] = int(not twisted)
        np.testing.assert_allclose(average, expected, atol=1e-13)


@pytest.mark.parametrize("p", [5, 7])
def test_clock_matching_control_and_relative_read(p):
    m = Actions(p)
    inverse_clock = np.argsort(m.clock[0]), m.zero
    adjacent = np.zeros((len(m.words), p - 1), dtype=int)
    for parity in (0, 1):
        sites = list(range(parity, p - 1, 2))
        for bits in product((0, 1), repeat=len(sites)):
            a = np.arange(p)
            expected = m.zero.copy()
            for i, bit in zip(sites, bits, strict=True):
                if bit:
                    a[i], a[i + 1] = i + 1, i
                    expected += (-1)**i * (m.words[:, i + 1] - m.words[:, i])
            gate = m.compose(m.action(a, True), m.action(a, False))
            if sum(bits) == 1:
                adjacent[:, sites[bits.index(1)]] = gate[1]
            for r in range(p.bit_length()):
                np.testing.assert_equal(gate, (m.identity, (2**r * expected) % p))
                gate = m.compose(m.clock, gate, inverse_clock)

    # Direct Fourier read for each edge, then root the path at the last vertex.
    phases = np.exp(2j * np.pi * adjacent[:, :, None] * np.arange(p) / p)
    amplitudes = np.fft.fft(phases, axis=2) / p
    labels = np.abs(amplitudes).argmax(axis=2)
    np.testing.assert_allclose(np.abs(amplitudes).max(axis=2), 1, atol=1e-13)
    rooted = np.zeros_like(m.words)
    for i in reversed(range(p - 1)):
        rooted[:, i] = (rooted[:, i + 1] - (-1)**i * labels[:, i]) % p
    np.testing.assert_equal(rooted, m.words)


@pytest.mark.parametrize("p", [5, 7])
def test_two_fixed_calls_at_all_path_controls(p):
    m = Actions(p)
    full = np.arange(p)
    full[:-1] ^= 1
    q = m.compose(m.action(full, True), m.action(full, False))
    q_inv = m.compose(m.action(full, False), m.action(full, True))
    np.testing.assert_equal(q[0], m.identity)
    k = p // 2
    alpha = (-1)**k / comb(p - 1, k)
    target = np.full(p, (1 - alpha) / p)
    target[0] += alpha
    np.testing.assert_allclose(np.bincount(q[1], minlength=p) / len(m.words),
                               target, atol=1e-14)

    differences = np.zeros((len(m.words), p - 2), dtype=int)
    for bits in product((0, 1), repeat=p - 2):
        swaps = [np.arange(p), np.arange(p)]
        expected = m.zero.copy()
        for i, bit in enumerate(bits):
            if bit:
                swaps[i % 2][i:i + 2] = (i + 1, i)
                expected += 2 * (m.words[:, i] - m.words[:, i + 1])
        odd, even = [m.action(a, False) for a in swaps]
        gate = m.compose(odd, q, odd, even, q_inv, even)
        np.testing.assert_equal(gate, (m.identity, expected % p))
        if sum(bits) == 1:
            differences[:, bits.index(1)] = gate[1]

    # Recover the rooted permutation without ever swapping the fixed last point.
    relative = np.zeros((len(m.words), p - 1), dtype=int)
    relative[:, 1:] = (-differences.cumsum(axis=1) * pow(2, -1, p)) % p
    decoded = (relative + relative.sum(axis=1, keepdims=True)) % p
    np.testing.assert_equal(decoded, m.words[:, :-1])
