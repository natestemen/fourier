"""Opposite signs remove the undesired common shapes exactly."""
from math import factorial, prod, sqrt

import numpy as np
import pytest
from scipy.linalg import polar

from experiments.frame_algebraic import rooks
from experiments.frame_resource import fourier_blocks
from experiments.merge_flow import rank_polar
from experiments.pieri_stream import transpose
from experiments.sign_grid import average, incidence, words
from experiments.strip_lift import representation, tableaux


def embedding(shape, column):
    histogram = transpose(shape) if column else shape
    seed = tuple(i+1 for i, count in enumerate(shape) for _ in range(count))
    if column:
        seed = tuple(i+1 for height in histogram for i in range(height))
    index = tableaux(shape).index(seed)
    matrix = []
    for w in words(histogram):
        canonical = tuple(i+1 for i in sorted(range(sum(shape)), key=w.__getitem__))
        matrix.append(representation(shape, canonical)[:, index])
    return np.array(matrix)*sqrt(len(tableaux(shape))/len(matrix)), index


@pytest.mark.parametrize("n", [2, 3, 4])
def test_exact_signed_incidence_on_both_axes(n):
    blocks = fourier_blocks(n)
    whole = np.zeros((factorial(n),)*2)
    for shape, b in blocks.items():
        e = incidence(shape)
        left, row = embedding(shape, False)
        right, col = embedding(shape, True)
        direct = np.einsum("ai,bj,ijg->abg", left, right, b)
        np.testing.assert_allclose(e, direct, atol=1e-14)
        np.testing.assert_array_equal(np.count_nonzero(e, axis=(0, 1)), factorial(n))
        volume = prod(factorial(j) for j in shape+transpose(shape))
        np.testing.assert_array_equal(np.count_nonzero(e, axis=2), volume)
        whole += np.einsum("abg,abh->gh", e, e)
        seed = np.outer(left[:, col], right[:, row])
        np.testing.assert_allclose(np.einsum("abg,g->ab", e, b[col, row]), seed, atol=1e-14)
    np.testing.assert_allclose(whole, np.eye(factorial(n)), atol=1e-14)


def test_twirl_with_unknown_work_and_cleanup():
    n = 4
    rng = np.random.default_rng(1447)
    for shape, b in fourier_blocks(n).items():
        e = incidence(shape)
        size = (3, *e.shape)
        trial = rng.normal(size=size) + 1j * rng.normal(size=size)
        trial /= np.linalg.norm(trial)
        vec = np.einsum("abg,zabg->z", e, trial) / len(b)**2
        actual = average(shape, trial)
        np.testing.assert_allclose(actual, vec[:, None, None, None]*e, atol=1e-14)
        # Restrict to the promised shape before the polar (arbitrary inactive block).
        basis = b.reshape(len(b)**2, -1).T
        normalized = polar(actual.reshape(-1, factorial(n)) @ basis)[0] @ basis.T
        left, row = embedding(shape, False)
        right, col = embedding(shape, True)
        seed = np.einsum("z,a,b->zab", vec/np.linalg.norm(vec), left[:, col], right[:, row])
        np.testing.assert_allclose(normalized.conj().T @ seed.ravel(), b[col, row], atol=1e-12)


def test_residual_singular_values_of_a_signed_replacement():
    # The 2 by 2 square leaves dimension two after at most one removal.
    # Two removed cells can leave the one-dimensional partition (2).
    n = 4
    b = fourier_blocks(n)[(2, 2)]
    u = rank_polar(n, 1/sqrt(n))[:, -factorial(n):]
    coeff = np.einsum("xg,ijg->xij", u, b)/len(b)
    weight = {h: 0. for h in range(n+1)}
    for record, block in zip(rooks(n), coeff):
        h = n-len(record)
        singular = np.linalg.svd(block, compute_uv=False)
        weight[h] += singular @ singular
        if h <= 1:
            assert singular[0] == pytest.approx(singular[1], abs=1e-13)
        else:
            assert singular[1] < 1e-13
    assert sum(weight.values()) == pytest.approx(1.)
    assert min(weight[h] for h in (0, 1, 2)) > .01
    assert weight[3]+weight[4] < 1e-24
