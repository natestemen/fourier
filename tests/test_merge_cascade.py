"""Small physical instances of the third-bracket and two-level sweep formulas."""
import numpy as np
import pytest
from scipy.linalg import expm

from experiments import merge_cascade as ca, merge_sweep as sw


@pytest.mark.parametrize("k", [2, 3, 4])
def test_transfer_and_distinguished_fold(k):
    left, right = set(range(0, k, 2)), set(range(1, k, 2))
    c = sw.batch_maps(k, left)[0]
    f = sw.batch_maps(k, right)[0]
    m, holes, jump = ca.transfer(k, left, right)
    np.testing.assert_allclose(k*ca.comm(c, f.T), m, atol=1e-13)
    np.testing.assert_allclose(ca.comm(m, f), c @ holes-jump, atol=1e-13)
    np.testing.assert_allclose(ca.comm(m, c), 0, atol=1e-13)
    np.testing.assert_allclose(ca.marked_erasure(k, left, right), jump.T, atol=1e-13)


@pytest.mark.parametrize("k", [2, 3, 4])
def test_target_phase_without_marked_type(k):
    _, _, s = sw.batch_maps(k, set(range(k)))
    h = np.array([k-len(x) for x in sw.rooks(k)])
    x = (s.T @ s-np.diag(k-h))/k
    create = sw.batch_maps(k, set(range(k)))[0]
    y, z = create-create.T, 1j*(create+create.T)
    q = ca.comm(y, z)
    deletion = create.T
    mask = (h[:, None]-h[None, :]) == 1
    expected = ca.comm(x, deletion)
    estimate = -mask.astype(float)*ca.comm(q, y)/(4j)+deletion*(h+1)/k
    np.testing.assert_allclose(estimate, expected, atol=1e-13)
    p = expm(.7*q/4) @ np.diag(np.exp(-.35j*(k-h-h*h)/k))
    u = expm(.7j*x)
    np.testing.assert_allclose(p @ deletion @ p.conj().T,
                               u @ deletion @ u.conj().T, atol=2e-13)


@pytest.mark.parametrize("k", [2, 3])
def test_commutator_pulse(k):
    c = sw.batch_maps(k, set(range(k)))[0]
    y, z = c-c.T, 1j*(c+c.T)
    t = .19
    expected = expm(t*t*ca.comm(y, z))
    direct = ca.bracket_rotation(y, z, t, [1])
    improved = ca.bracket_rotation(y, z, t, [1, 2, 4, 8, 16, 32])
    assert np.linalg.norm(direct-expected, 2) > .001
    assert np.linalg.norm(improved-expected, 2) < 1e-8


@pytest.mark.parametrize("k", [2, 3])
def test_nested_palindromic_sweep(k):
    y, = sw.generators(k, [set(range(k))])
    expected = expm(.35*y)
    direct = ca.nested_rotation(k, .35, [1])
    improved = ca.nested_rotation(k, .35, [1, 2, 4, 8, 16])
    assert np.linalg.norm(direct-expected, 2) > .0001
    assert np.linalg.norm(improved-expected, 2) < 1e-8


@pytest.mark.parametrize("k", [2, 3, 4])
def test_exact_folded_first_box_spectrum(k):
    from math import prod
    from experiments import merge_angular as ma, square_recoupling as sr

    for n in range(1, k+1):
        blocks = ca.fold_spectrum(k, n)
        for mu in sr.shapes(n-1):
            for beta, alpha in ma.margin_pairs(k, mu):
                carrier = ma.carrier(k, mu, beta, alpha)
                strip = ma.difference(alpha, mu)
                for c, matrix in blocks.items():
                    expected = prod(1+1/(y-c) for y in strip if y != c) if c in strip else 0
                    np.testing.assert_allclose(matrix @ carrier, expected*carrier, atol=1e-12)
