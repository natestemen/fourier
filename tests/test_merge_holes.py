"""Critical one-row removals with hidden nontrivial tails."""
from itertools import combinations
from math import prod, sqrt

import numpy as np
import pytest

from experiments import merge_flow as mf, frame_algebraic as fa
from experiments import square_recoupling as sr


@pytest.mark.parametrize('a,h', [((3,), 1), ((4,), 2), ((3, 1), 1), ((3, 1), 2)])
def test_critical_column(a, h):
    k = sum(a)
    lam = (a[0]-h,)+a[1:]
    names = fa.rooks(k)
    ids = {y: j for j, y in enumerate(names)}
    holes = np.array([k-len(y) for y in names])
    z = mf.incidence(k, 1/sqrt(k))
    u = mf.rank_polar(k, 1/sqrt(k))
    e = np.linalg.inv(z.T)
    full = [x for x in names if len(x) == k]
    v = np.stack([sr.action((), a, tuple(dict(x)[i] for i in range(k))).ravel()
                  for x in full])*sqrt(sr.density(a))
    # Read sources as first coordinates of edges.
    d = np.zeros((len(names), len(v.T)))
    via_holes = np.zeros_like(d)
    for I in combinations(range(k), h):
        active = list(range(k))
        f = e[:, holes == 0] @ v
        for l, i in enumerate(I):
            jm = np.zeros_like(z)
            active.remove(i)
            for c, y in enumerate(names):
                for j in active:
                    jm[ids[fa.swap(y, 0, i, j)], c] += 1
            eig, b = np.linalg.eigh(jm)
            sel = b[:, np.isclose(eig, a[0]-1-l)]
            f = sel @ (sel.T @ f)
        # On this sector deleting the designated edges forgets a uniform permutation.
        for j, x in enumerate(full):
            y = tuple(pair for pair in x if pair[0] not in I)
            d[ids[y]] += f[ids[x]]/sqrt(fa.falling(k, h))
        via_holes += f*np.array([not set(I).intersection(dict(y)) for y in names])[:, None]
    np.testing.assert_allclose(e @ d, (-1)**h*via_holes, atol=1e-11)
    np.testing.assert_allclose(d.T @ d, np.eye(len(v.T))*sr.dim(lam)/sr.dim(a), atol=1e-11)
    comp = u.T @ e @ d
    expected = prod((k+h-a[0]+i+1)/(k+i+1) for i in range(h))
    gram = prod((k+h+i)/(k+h+i-r) for i, r in enumerate(lam, 1))
    expected *= sqrt(fa.falling(k+h, h)/fa.falling(k, h)/gram)
    np.testing.assert_allclose(comp[holes == h]*expected, d[holes == h], atol=1e-11)
    np.testing.assert_allclose(comp[holes > h], 0, atol=1e-11)
