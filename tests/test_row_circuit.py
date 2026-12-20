"""Graph reflection tests, including the missing address problem."""
from math import ceil, log2, sqrt

import numpy as np
import pytest

from experiments.row_circuit import graph, top_sector, zero_test_overlap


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


@pytest.mark.parametrize("h", [1, 2, 3, 16, 64, 127])
def test_uniform_power_walk_and_uncomputation(h):
    gap = 1/sqrt(104*h*(6*h+1))
    size = 1 << ceil(log2(4/gap))
    assert zero_test_overlap(0, size) == 1
    for x in np.geomspace(gap, 1., 13):
        amp = zero_test_overlap(x, size)
        assert abs(amp) <= 1/(size*x)+1e-11
        assert 2*abs(amp)**8 <= 2*0.25**8
