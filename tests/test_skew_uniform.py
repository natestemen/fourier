"""Finite checks of the coherent-label simulation on and off the legal subspace."""

from itertools import product
from math import log, pi, prod, sqrt
from pathlib import Path
from random import Random
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from skew_uniform import (  # noqa: E402
    blocks, clipped_generator, commutator_coefficients, envelope, field, fields,
    generator, integral_check, label_slices, labels, telescoped,
)

EXAMPLES = [((-5, -4, 0, 1), 2), ((0, 1, 4, 5), 2),
            ((-9, 0, 1, 13), 3), ((-4, -2, 2, 4), 2)]


@pytest.mark.parametrize("x,length", EXAMPLES)
def test_smooth_tensor_defect(x, length):
    h = generator(x)
    slices = list(label_slices(x, length))
    assert np.linalg.norm(sum(w**2 for _, w, _ in slices)-1) < 1e-12
    for _, w, k in slices:
        np.testing.assert_allclose(k, k.T, atol=1e-14)
        np.testing.assert_allclose(k*w[None, :], h*w[None, :], atol=1e-14)
    for z in range(len(h)):
        row = labels(x, length, z)
        for i in range(len(x)):
            other = z ^ (1 << i)
            col = labels(x, length, other)
            first = fields(x, length, z)
            second = fields(x, length, other)
            expanded = telescoped(first, second)
            for key in set(row) | set(col) | set(expanded):
                assert expanded.get(key, 0) == pytest.approx(
                    row.get(key, 0)-col.get(key, 0), abs=1e-14)
            assert sum(abs(v) for v in expanded.values()) <= (
                2**(len(first)/2) * pi/2 *
                sum(abs(a-b) for a, b in zip(first, second)) + 1e-13)
            for label, w, k in slices:
                entry = k[other, z]*w[z]-w[other]*h[other, z]
                assert entry == pytest.approx(
                    h[other, z]*expanded.get(label, 0.0), abs=1e-13)


@pytest.mark.parametrize("x,length", EXAMPLES)
@pytest.mark.parametrize("time", [-.24, .49])
def test_exact_projected_duhamel(x, length, time):
    direct, main, correction, clipped = integral_check(x, length, time)
    assert clipped > 1e-9
    assert np.linalg.norm(correction) > 1e-6
    np.testing.assert_allclose(main + correction, direct, atol=3e-13, rtol=0)


@pytest.mark.parametrize("n", [7, 13, 26, 69])
def test_envelopes_and_sensitivity(n):
    rng = Random(n)
    step = max(2, int(log(n)))
    examples = (tuple(range(n)), tuple(i+i//step for i in range(n)),
                tuple(sorted(rng.sample(range(-n, n), n))),
                tuple(sorted(rng.sample(range(-10*n, 10*n), n))))
    for x in examples:
        for z in (0, (1 << (n//2))-1, rng.getrandbits(n), (1 << n)-1):
            m = [envelope(x, z, i) for i in range(n)]
            assert sum(m) <= 4*n*log(2*n)
            for length in (2, step, 8):
                q = dict(zip(blocks(x, length), fields(x, length, z)))
                assert sum(2**q[i//length] for i in x) <= 4*n*log(2*n)
                for i, site in enumerate(x):
                    b = site // length
                    assert abs(q[b]-field(x, length, z, b, site)) <= 2
                    total = sum(abs(v-u) for u, v in zip(q.values(), fields(
                        x, length, z ^ (1 << i))))
                    assert total <= 4*log(2*n)/length


@pytest.mark.parametrize("x,length", EXAMPLES)
def test_connected_xor_and_repeats(x, length):
    n = len(x)
    label = tuple(-1 for _ in blocks(x, length))
    terms = [clipped_generator(x, length, label, 1., [i]) for i in range(n)]
    for pivots in product(range(n), repeat=4):
        direct = terms[pivots[0]]
        for i in pivots[1:]:
            direct = direct @ terms[i]-terms[i] @ direct
        # commutator_coefficients uses [old, new] at each stage.
        actual = commutator_coefficients(terms, pivots)
        np.testing.assert_allclose(actual, direct, atol=1e-13)
        tree = prod(sum(1/(1+abs(x[i]-x[j])) for j in pivots[:k])
                    for k, i in enumerate(pivots) if k > 0)
        amplitudes = prod(max(1., np.max(abs(terms[i]))) for i in pivots)
        assert np.max(abs(direct)) <= 1024*amplitudes*tree



@pytest.mark.parametrize("x,length,strong", [
    ((-5, -4, -3, -2, -1, 0, 1), 3, {-1}),
    ((-9, -1, 0, 3, 6, 8), 4, {0}),
    ((0, 1, 3, 5, 7, 10), 3, {0, 3}),
])
def test_overlapping_taper_commutator(x, length, strong):
    from skew_uniform import taper, local_envelope

    n = len(x)
    coeffs = taper(x, length, strong)
    assert any(0 < a < 1 for a in coeffs)
    ell = tuple(1 if k in strong else 0 for k in blocks(x, length))
    terms = [clipped_generator(x, length, ell, .1, [i]) for i in range(n)]
    high = sum(a*h for a, h in zip(coeffs, terms))
    low = sum((1-a)*h for a, h in zip(coeffs, terms))
    actual = high @ low-low @ high
    expected = np.zeros_like(actual)
    for i, j in product(range(n), repeat=2):
        if coeffs[i] <= coeffs[j]:
            continue
        contribution = ((coeffs[i]-coeffs[j]) *
                        (terms[i] @ terms[j]-terms[j] @ terms[i]))
        expected += contribution
        for z in range(1 << n):
            other = z ^ (1 << i) ^ (1 << j)
            first = envelope(x, z, i)
            second = local_envelope(x, length, 0, z, j)
            assert abs(contribution[other, z]) <= (
                128 * first * second/(length+abs(x[i]-x[j])))
            assert local_envelope(x, length, 0, other, j) >= second/3
            assert envelope(x, other, i) >= first/3
    np.testing.assert_allclose(actual, expected, atol=1e-13)



@pytest.mark.parametrize("base,end,width,split", [
    ((2, 1), (5, 3), 2, 3),
    ((2, 1), (4, 3, 1), 2, 3),
    ((3, 2), (6, 4, 1), 3, 3),
    ((2, 1), (4, 2, 1), 3, 2),
    ((2, 1, 1), (5, 3, 1), 2, 3),
    ((2, 1), (3, 2, 1), 2, 2),
    ((3, 2), (5, 3, 2), 2, 3),
    ((2, 1), (5, 2, 1), 3, 2),
])
def test_rounded_suffix_no_virtual_prefix(base, end, width, split):
    from skew_uniform import rounded_check

    dimension, error = rounded_check(base, end, width, split)
    _, missing_sign = rounded_check(base, end, width, split, omit_sign=True)
    assert dimension >= 5
    assert error < 1e-13
    assert missing_sign > .5


@pytest.mark.parametrize("x", [1, 2, 5])
def test_active_lengths_must_be_erased_before_return_sweep(x):
    from skew_uniform import suffix_at_cut

    # One nonempty virtual strip of size one. On a single row the real
    # action is trivial and exchanging the two equal pieces swaps their hits.
    seed = ((3*x-1,), (3*x,))
    columns = suffix_at_cut((x,), seed, (x, x))
    target = (seed, (2*x,))
    amplitudes = {tuple(x-sum(side) for side in mask): states[target]
                  for (mask, _, _), states in columns.items()}
    assert len(columns) == len(amplitudes) == 3
    returns = {key: amp*amplitudes[key[::-1]] for key, amp in amplitudes.items()}
    # Different values in a surviving register are orthogonal.
    no_hit = returns[x, x]
    hit = returns[x-1, x] + returns[x, x-1]
    assert (no_hit + hit)**2 == pytest.approx(1)
    assert no_hit**2 + hit**2 == pytest.approx(5/9)
    assert sum(a*a for a in returns.values()) == pytest.approx(1/3)


@pytest.mark.parametrize("width", [2, 3, 4, 7, 9])
def test_rounded_paths_and_remaining_plateaus(width):
    from skew_uniform import rounded_chain, strip

    rng = Random(width)
    for _ in range(75):
        shape = tuple(sorted((rng.randint(1, 200) for _ in range(150)), reverse=True))
        chain = rounded_chain(shape, width)
        assert chain[-1] == shape
        assert all(strip(left, right, -1) for left, right in zip(chain, chain[1:]))
        current = list(chain[0])
        bound = 100
        count = sum(i > bound for i in current)
        plateaus = len({i for i in current if i <= bound})
        for d in range(100):
            assert len(set(current)-{0}) <= count+plateaus+sqrt(2*d*plateaus)
            removable = [j for j, y in enumerate(current)
                         if y > 0 and (j+1 == len(current) or current[j+1] < y)]
            current[rng.choice(removable)] -= 1



@pytest.mark.parametrize("base,end,split", [
    ((2, 1), (5, 3), 3),
    ((2, 1), (4, 3, 1), 3),
    ((3, 2), (6, 4, 1), 3),
    ((2, 1), (4, 2, 1), 2),
    ((2, 1, 1), (5, 3, 1), 3),
    ((2, 1), (3, 2, 1), 2),
    ((3, 2), (5, 3, 2), 3),
    ((2, 1), (5, 2, 1), 2),
])
def test_binary_compressed_conjugation_and_frontier(base, end, split):
    from skew_uniform import inverse_vertices, rounded_check

    dimension, error = rounded_check(base, end, 4, split, binary=True)
    assert dimension >= 10 and error < 1e-13
    for k in (split, sum(end)-sum(base)-split):
        visited = set()
        for i, shape, cap, missing in inverse_vertices(base, end, 4, k):
            visited.add(i)
            assert len(shape) <= len(cap)
            assert all(x <= y for x, y in zip(shape, cap))
            assert sum(cap)-sum(shape) <= missing
        assert visited == {0, 1, 2}


@pytest.mark.parametrize("width", [2, 4, 8, 16, 32, 64])
def test_binary_chain_plateaus(width):
    from skew_uniform import binary_chain, strip

    rng = Random(80+width)
    for _ in range(10):
        shape = tuple(sorted((rng.randint(1, 250) for _ in range(120)), reverse=True))
        chain = binary_chain(shape, width)
        assert len(chain) == width and chain[-1] == shape
        assert all(strip(left, right, -1) for left, right in zip(chain, chain[1:]))
        offset, level = 0, width//2
        while level:
            for j in range(level+1):
                row = chain[offset+j]
                assert len(set(row)) <= 2*(1+shape[0]//(2*level))
                assert all(0 <= a-b < 2*level for a, b in zip(
                    shape, row+(0,)*(len(shape)-len(row))))
            offset += level
            level //= 2
