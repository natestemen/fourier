"""Compare collective hit transfer with the normalized kernel on every invariant."""

from itertools import product
from math import factorial, prod, sqrt

import numpy as np
import pytest

from experiments.color_kernel import dim, kernel
from experiments.color_pulse import histogram, invariant, pairs, pulse, suffix_raise


CASES = [
    ((), (2, 1), (2, 1)), ((1,), (2, 1), (2, 1)),
    ((2, 1), (2, 1), (2, 1)), ((2, 1), (2, 1), (3,)),
    ((3, 2, 1), (2, 1), (3,)), ((2, 2), (2, 1), (2, 1)),
]


@pytest.mark.parametrize('mu,beta,alpha', CASES)
def test_all_normalized_histograms(mu, beta, alpha):
    m, k = sum(beta), 1+len(set(mu))
    slots = tuple(range(m))
    basis, L, _ = pulse(mu, slots, beta, alpha)
    assert basis.shape[1]
    eig = np.linalg.eigvalsh(1j*(L-L.T))
    np.testing.assert_allclose(eig, eig.round(), atol=2e-13, rtol=0)
    assert np.max(abs(eig)) <= m+1e-12
    actual = histogram(mu, slots, beta, alpha, basis)
    gram = np.zeros((basis.shape[1], basis.shape[1]))
    peaks = sorted({v[-1] for v, h in pairs(mu, m)})
    for z in {tuple(c.count(j) for j in range(k)) for c in product(range(k), repeat=m)}:
        K = np.concatenate([kernel(mu, peak, z).ravel() for peak in peaks])
        scale = factorial(m)/sqrt(prod(factorial(t) for t in z))
        expected = scale*np.kron(np.eye(dim(beta)*dim(alpha)), K) @ basis
        np.testing.assert_allclose(actual.get(z, 0.), expected, atol=2e-13, rtol=0)
        gram += expected.T @ expected
    np.testing.assert_allclose(gram, np.eye(basis.shape[1]), atol=2e-13, rtol=0)


@pytest.mark.parametrize('mu,beta,alpha', CASES)
def test_two_local_contractions_on_every_level(mu, beta, alpha):
    m = sum(beta)
    slots = tuple(range(m))
    _, L, _ = pulse(mu, slots, beta, alpha)
    R = [invariant(mu, slots, t, beta, alpha) for t in range(m+1)]
    cut = np.cumsum([0]+[A.shape[1] for A in R])
    for t in range(m):
        F, G, T = suffix_raise(mu, t, beta, alpha)
        np.testing.assert_allclose(T @ T.T, np.eye(len(T)), atol=2e-13, rtol=0)
        raised = (m-t)*sqrt(t+1)*T @ F @ R[t]
        expected = G @ R[t+1] @ L[cut[t+1]:cut[t+2], cut[t]:cut[t+1]]
        np.testing.assert_allclose(raised, expected, atol=2e-13, rtol=0)


def test_adjoint_can_leave_invariants():
    mu = beta = alpha = (2, 1)
    slots = (0, 1, 2)
    F, G, T = suffix_raise(mu, 0, beta, alpha)
    before = F @ invariant(mu, slots, 0, beta, alpha)
    raw = T.T @ G @ invariant(mu, slots, 1, beta, alpha)
    assert np.linalg.norm(raw-before @ (before.T @ raw), ord=2) > .99
