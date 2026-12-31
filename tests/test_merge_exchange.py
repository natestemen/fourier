"""Single-cell Cartan exchange, averaged score and half-crossing witnesses."""
from itertools import permutations, product
from math import comb, factorial, sqrt

import numpy as np
import pytest

from experiments import merge_telescope as tel, square_recoupling as sr


def half_swap(n):
    group = list(permutations(range(2*n)))
    idx = {w: j for j, w in enumerate(group)}
    return np.array([idx[tuple((x+n) % (2*n) for x in w)] for w in group])


def fourier_columns(t):
    d = sr.dim(t)
    return np.array([sr.action((), t, w).ravel() for w in permutations(range(sum(t)))])*sqrt(
        d/factorial(sum(t)))


def cartan_columns(t):
    """Physical columns of the two embeddings in (2), with line phase one."""
    total = tuple(2*x for x in t)
    n = sum(t)
    c = tel._embedding(t, t, total)
    return np.stack([(c.T @ sr.action((), total, w) @ c).ravel()
                     for w in permutations(range(2*n))])*sqrt(sr.density(total))


@pytest.mark.parametrize("mode", ["plain", "phase"])
def test_physical_cell_equal_and_unequal_types(mode):
    group = list(permutations(range(4)))
    small = list(permutations(range(2)))
    ids = [group.index(a+tuple(2+x for x in b)) for a, b in product(small, repeat=2)]
    lift = tel.physical(4, 2, 2, mode)[:, ids]
    block = lift.conj().T @ lift[half_swap(2)]
    target = np.zeros_like(block)
    for shape in sr.shapes(2):
        v = fourier_columns(shape)
        pair = np.kron(v, v)
        target += pair @ pair.T
        assert abs(np.vdot(cartan_columns(shape), lift @ pair)) == pytest.approx(1.)
    np.testing.assert_allclose(block, target, atol=1e-13)


def test_nonscalar_half_swap_and_overlap_bound():
    # Each single child has two independent tableaux here.
    d = 2
    u = cartan_columns((2, 1))
    swap = half_swap(3)
    np.testing.assert_allclose(u.T @ u, np.eye(d**4), atol=2e-13)
    # Embedding order groups left factors then right factors.
    s = np.arange(d**4).reshape((d,)*4).transpose(1, 0, 2, 3).ravel()
    np.testing.assert_allclose(u[swap], u[:, s], atol=2e-13)
    # One extra work bit carries a negative-eigenspace component.
    bit = np.array([1. if w[0]<3 else -1. for w in permutations(range(6))])
    trial = np.vstack((.8*u, .6*bit[:, None]*u))
    hu = np.vstack((trial[:len(u)][swap], trial[len(u):][swap]))
    t = np.vdot(trial[:, s], hu)/d**4
    assert t == pytest.approx(2*.8**2-1, abs=2e-13)
    assert t == pytest.approx(1-np.linalg.norm(hu-trial[:, s])**2/(2*d**4))


@pytest.mark.parametrize("n", [1, 2, 3])
def test_extreme_shape_crossing_distributions(n):
    k = [sum(x>=n for x in w[:n]) for w in permutations(range(2*n))]
    for shape in [(n,), (1,)*n]:
        v = cartan_columns(shape).ravel()
        p = np.bincount(k, weights=v**2)
        ideal = ([comb(n, j)**2/comb(2*n, n) for j in range(n+1)] if shape == (n,)
                 else np.full(n+1, 1/(n+1)))
        np.testing.assert_allclose(p, ideal, atol=2e-13)
        for cap in range(n+1):
            truncated = v*(np.array(k)<=cap)
            truncated /= np.linalg.norm(truncated)
            t = truncated @ truncated[half_swap(n)]
            probs = np.bincount(k, weights=truncated**2)
            assert t**2+(1-2*np.dot(k, truncated**2)/n)**2 <= 1+1e-12
            assert abs(t) <= np.sqrt(probs*probs[::-1]).sum()+1e-12
            if 2*cap < n:
                assert t == pytest.approx(0., abs=1e-13)
