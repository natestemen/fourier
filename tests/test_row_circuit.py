"""Graph reflection tests, including the missing address problem."""
from math import ceil, log2, sqrt

import numpy as np
import pytest

from experiments.row_circuit import graph, source_resolvent, top_sector, zero_test_overlap


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-9, rtol=0)


@pytest.mark.parametrize("h,w", [(1, 2), (1, 3), (2, 3)])
def test_average_address_and_reflect(h, w):
    r, det, g = top_sector(h, w)
    n, d = det.shape
    assert d > 0
    insert = np.eye(len(r))[:, -n:]
    v = np.linalg.solve(r, insert @ det)
    close(v.conj().T @ v, np.eye(d))
    # Renaming the two residual colors transports the polar coordinates too.
    tag_swap = np.kron(np.eye(2), np.eye(h)[::-1])
    swap = np.kron(tag_swap, g)
    close(swap @ r, r @ swap)
    mv = np.vstack([(-1)**(w-1)*swap @ v, v])/sqrt(2) if h == 2 else v
    l = graph(r, h)
    start = np.vstack([mv, np.zeros_like(det)])
    target = np.vstack([np.zeros_like(mv), det])
    close(l @ (start+target), 0)
    gram = l @ l.conj().T
    assert np.linalg.eigvalsh(gram)[0] >= 1/(104*h)
    reflected = start-2*l.conj().T @ np.linalg.solve(gram, l @ start)
    close(reflected, target)
    close(reflected.conj().T @ reflected, np.eye(d))
    if h == 2:
        # A single inverse column is isometric on the det subspace, but
        # the adjoint alone need not land there. Test the actual off-block.
        single = np.linalg.solve(r, insert)
        assert np.linalg.norm(single.conj().T @ v-det) > 1e-4


@pytest.mark.parametrize("h,w", [(1, 2), (1, 3), (2, 3)])
def test_physical_address_resolvent(h, w):
    column, det, _ = top_sector(h, w)
    l = graph(column, h)
    j = -l[:, -len(det):] @ det
    gram = l @ l.conj().T
    identity = np.eye(len(gram))
    for t in [0, -0.5, -7, 0.3j, 0.45+0.1j, 2+3j]:
        projected = j.conj().T @ np.linalg.solve(gram-t*identity, j)
        close(projected, source_resolvent(h, w, t)*np.eye(det.shape[1]))
    # The clean source has half its probability in the graph kernel.
    lifted = np.linalg.solve(l[:, :-len(det)], j)
    clean = np.vstack([lifted, np.zeros_like(det)])
    close(l @ clean, j)
    close(clean.conj().T @ clean, np.eye(det.shape[1]))
    support = l.conj().T @ np.linalg.solve(gram, j)
    close(support.conj().T @ support, 0.5*np.eye(det.shape[1]))


@pytest.mark.parametrize("h", [8, 32, 128, 512, 2048])
def test_resolvent_moment_orders(h):
    # Cauchy integration extracts coefficients without subtracting close values.
    t = np.exp(2j*np.pi*np.arange(32)/32)/(32*h)
    for w in (h+1, 8*h, h*h):
        f = source_resolvent(h, w, t)
        first = np.mean(f/t).real
        second = np.mean(f/(t*t)).real
        assert 0.01 < first/sqrt(h) < 5
        assert 0.01 < second/h**1.5 < 5
        y = np.geomspace(1/h, 1/8, 16)
        damped = 1-2*source_resolvent(h, w, -y)
        assert np.all((0.01 < damped/np.sqrt(y)) & (damped/np.sqrt(y) < 5))


@pytest.mark.parametrize("h", [1, 2, 3, 16, 64, 127])
def test_uniform_power_walk_and_uncomputation(h):
    gap = 1/sqrt(104*h*(6*h+1))
    size = 1 << ceil(log2(4/gap))
    assert zero_test_overlap(0, size) == 1
    for x in np.geomspace(gap, 1., 13):
        amp = zero_test_overlap(x, size)
        assert abs(amp) <= 1/(size*x)+1e-11
        assert 2*abs(amp)**8 <= 2*0.25**8
