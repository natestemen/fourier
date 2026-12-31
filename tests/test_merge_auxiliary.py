"""Small independent matrix checks for all-orders commutator construction."""
import numpy as np
import pytest
from scipy.linalg import expm

from experiments import merge_auxiliary as aux, merge_vacuum as mv
from experiments.merge_angular import labels


@pytest.mark.parametrize("k,slots", [(1, 3), (2, 2)])
def test_auxiliary_matrix_commutators(k, slots):
    root = np.exp(2j*np.pi*np.arange(slots)/slots)
    errs = aux.open_indices(k, root, root[::-1]*np.arange(1, slots+1)/slots)
    assert max(errs) < 1e-12


@pytest.mark.parametrize("k,w", [(2, 1), (2, 2), (3, 2), (3, 3)])
def test_full_and_corrected_conjugations(k, w):
    names, x, h, extra, b = aux.enlarged(k, w)
    assert np.linalg.norm((b[:, None]-b)*h) < 1e-12
    # Include all old ranks, with the extras initially blank.
    vacuum = np.flatnonzero(b == 0)
    def conjugated(a):
        u = expm(1.29j*a)
        return u @ extra @ u.conj().T
    np.testing.assert_allclose(conjugated(x)[:, vacuum], conjugated(h)[:, vacuum], atol=1e-12)
    for s in [.53, 1.]:
        weighted = aux.filtered(h, extra, k, s)
        comm = s*s*(extra.T @ weighted-weighted @ extra.T)
        assert np.linalg.norm(comm[np.ix_(b != 0, vacuum)]) < 1e-12
        for n in range(k+1):
            ids = [names.index(x) for x in labels(k, n)]
            np.testing.assert_allclose(comm[np.ix_(ids, ids)], w/k*mv.vacuum(k, n, s),
                                       atol=1e-12)


@pytest.mark.parametrize("a,b", [(7, 1), (9, 2), (6, 3), (5, 4)])
def test_rectangular_obstruction(a, b):
    from experiments.merge_product import deletion

    k = a*b
    rect = (a,)*b
    labels = [rect[:-1]+(a-j,) for j in range(a)]+[rect[:-1]]
    e = np.zeros((a+1, a+1))
    for j in range(a):
        e[j+1, j] = np.sqrt((k-j)/k)*deletion(labels[j], labels[j+1], rect, rect)
    q = e.T @ e-e @ e.T
    direct = e
    j = np.arange(a)
    entry = np.sqrt((a-j)*(j+b)*(j+1)/k)
    for r in range(5):
        np.testing.assert_allclose(np.diag(direct, -1),
                                   entry*((2*(a-b-1)-6*j)/k)**r, atol=1e-10)
        direct = q @ direct-direct @ q
