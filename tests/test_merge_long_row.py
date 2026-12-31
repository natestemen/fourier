"""Compare the compressed skew fork with uncompressed Young calculations."""
from itertools import permutations
from math import factorial, sqrt

import numpy as np
import pytest

from experiments import merge_long_row as lr, mark_continuation as mc
from experiments import square_recoupling as sr


CASES = [
    ((1,), (3, 1), 2),
    ((2, 1), (4, 2, 1), 2),
    ((2, 1), (4, 3, 1), 3),
    ((2, 1), (4, 3, 1), 2),
    ((1,), (4,), 3),
    ((1,), (3, 1), 3),
    ((3, 1, 1), (5, 2, 1, 1), 1),
    ((2, 1), (5, 1, 1, 1), 4),
]


@pytest.mark.parametrize("a,t,r", CASES)
def test_mark_jm_on_a_symmetric_prefix(a, t, r):
    c = lr.compression(a, t, r)
    np.testing.assert_allclose(c.T @ c, np.eye(c.shape[1]), atol=1e-12)
    full = mc.intrinsic_jm(sr.generators(a, t), c.shape[0])
    small = lr.compressed_jm(a, lr.compressed_paths(a, t, r), r)
    for j in range(r):
        np.testing.assert_allclose(full[j] @ c, j*c, atol=1e-12)
    for x, y in zip(full[r:], small, strict=True):
        np.testing.assert_allclose(x @ c, c @ y, atol=1e-12)


@pytest.mark.parametrize("a,t,r", CASES)
def test_compressed_connection_including_strip_scalar(a, t, r):
    g = .15
    c = lr.compression(a, t, r)
    q = lr.compression(a, t, r, g)
    small = lr.compressed_fork(a, t, r, g)
    np.testing.assert_allclose(mc.skew_fork(a, t, g) @ q, c @ small, atol=1e-9, rtol=0)


@pytest.mark.parametrize("a,b,t,count", [
    ((2, 1), (3, 1), (4, 2, 1), 2),
    ((2, 1), (3, 2), (4, 3, 1), 2),
    ((2, 1), (2, 2, 1), (4, 3, 1), 1),
])
def test_polar_and_arbitrary_carrier_by_group_action(a, b, t, count):
    cols, svals = lr.fixed_columns(a, b, t, 4*np.log(sum(t)+2))
    row = tuple(i for i, width in enumerate(b, 1) for _ in range(width))
    start = sr.words((), b).index(row)
    reference = np.column_stack([p[:, start] for p in sr.subduction(a, b, t)])
    assert len(svals) == count and min(svals) > .75
    np.testing.assert_allclose(cols @ cols.conj().T, reference @ reference.T, atol=1e-11)
    # The group key after inverse action and Fourier analysis has the
    # old tableau on one wire. The other two form a common entangled pair.
    d, n = sr.dim(b), sum(b)
    gauge = reference.T @ cols
    carrier = np.stack(sr.subduction(a, b, t), axis=-1) @ gauge
    display = np.zeros((d, d, len(cols), count), complex)
    for w in permutations(range(n)):
        mat = sr.action((), b, w)
        image = sr.action(a, t, w).T @ cols
        display += sqrt(d)/factorial(n)*np.einsum("ij,kl->ijkl", mat, image)
    np.testing.assert_allclose(display[start], carrier.swapaxes(0, 1)/sqrt(d), atol=1e-11)
    np.testing.assert_allclose(np.delete(display, start, axis=0), 0, atol=1e-11)


@pytest.mark.parametrize("r", [4, 100, 10**6])
def test_dropping_the_long_prefix_loses_macroscopic_mixing(r):
    a, t = (r,), (r+r//2, r//2+1)
    x, y = t[0]-1, t[1]-2
    v = np.sqrt([lr.last_weight(a, t, z) for z in (x, y)])
    np.testing.assert_allclose(v @ v, 1., atol=1e-13)
    assert v[0]*v[1] > .4
