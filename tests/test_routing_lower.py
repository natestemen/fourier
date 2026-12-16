"""Small exact checks of the rank-tag reductions in docs/qft/reductions/routing-lower.md."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import permutations, product
from pathlib import Path
from random import Random
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from streaming_induction import (  # noqa: E402
    direct_fourier_matrix, fourier_basis, transversal_words,
)


def ranks(g):
    return tuple(sum(y <= x for y in g[:i + 1]) for i, x in enumerate(g))


def inverse(g):
    return tuple(g.index(i) + 1 for i in range(1, len(g) + 1))


def decode(tags):
    """Insert successive indices into sorted value order at their stated ranks."""
    order = []
    for j, x in enumerate(tags, 1):
        assert 1 <= x <= j
        order.insert(x - 1, j)
    return inverse(order)


@pytest.mark.parametrize("n", range(1, 6))
def test_young_swap_inverts_rank_tags(n):
    f = direct_fourier_matrix(n)
    basis = fourier_basis(n)
    swap = [basis.index((shape, y, x)) for shape, x, y in basis]
    words = transversal_words(n)
    expected = np.zeros_like(f)
    for col, word in enumerate(words):
        g = decode(word)
        assert ranks(g) == word
        expected[words.index(ranks(inverse(g))), col] = 1
    np.testing.assert_allclose(f.conj().T @ f[swap], expected, atol=2e-14)


@pytest.mark.parametrize("m,extra", [(4, 0), (4, 7), (8, 3), (16, 0)])
def test_all_shift_settings_and_cleanup(m, extra):
    n = 3*m + extra
    rng = Random(n)
    payloads = (list(product(range(m//2), repeat=m)) if m == 4 else
                [tuple(rng.randrange(m//2) for _ in range(m)) for _ in range(16)])
    mask = m//2 - 1
    for shift in range(m):
        residuals = set()
        for payload in payloads:
            tags = ((1,)*m + tuple(m//2 + z for z in payload)
                    + tuple(range(2*m + 1, n + 1)))
            first = list(ranks(inverse(decode(tags))))
            assert first[2*m:] == list(range(2*m + 1, n + 1))
            for i in range(shift):
                first[2*m + i] ^= (2*m + i + 1) ^ (i + 1)
            result = list(ranks(inverse(decode(first))))
            assert tuple(result[shift:shift + 2*m]) == tags[:2*m]
            for i in range(shift):
                change = (result[m+i] ^ result[2*m+i]) & mask
                result[m+i] ^= change
                result[2*m+i] ^= change
            assert tuple(z & mask for z in result[m:2*m]) == (
                payload[-shift:] + payload[:-shift])
            for i in range(m, 2*m):
                result[i] &= ~mask
            residuals.add(tuple(result))
        assert len(residuals) == 1


def decoder(g, masks):
    """Give the true path probability and false weights at every suffix."""
    x, y = ranks(g), ranks(inverse(g))
    left = tuple(v & a for word in (x, y) for v, a in zip(word, masks))
    remaining = list(range(1, len(g) + 1))
    probability = Fraction(1)
    bad = {}
    for j in range(len(g), 0, -1):
        a = masks[j - 1]
        weights = {}
        for s, k in enumerate(remaining, 1):
            b = masks[k - 1]
            if (s ^ x[j - 1]) & a == 0 and (s ^ y[k - 1]) & b == 0:
                weights[k] = s << (a.bit_count() + b.bit_count())
        actual = weights[g[j - 1]]
        bad[g[j:]] = sum(weights.values()) - actual
        probability *= Fraction(actual, sum(weights.values()))
        remaining.remove(g[j - 1])
    return left, probability, bad


@pytest.mark.parametrize("n", range(2, 8))
def test_masked_decoder_conditional_weights(n):
    w = n.bit_length()
    rng = Random(n)
    full = (1 << w) - 1
    masks = [(1,)*n, (full,)*n, tuple([full, 0]*(n//2) + [1]*(n % 2))]
    masks += [tuple(rng.randrange(1 << w) for _ in range(n)) for _ in range(3)]
    for mask in masks:
        mass = defaultdict(Fraction)
        bad, count = Counter(), Counter()
        for g in permutations(range(1, n + 1)):
            left, probability, false = decoder(g, mask)
            mass[left] += probability
            bad.update(false)
            count.update(false.keys())
        assert max(mass.values()) <= 1
        assert all(bad[suffix] <= count[suffix] * (1 << (2*w + 1))
                   for suffix in count)
