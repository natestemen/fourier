"""Numerical checks on reduced PBW columns and the two-step spin signs."""
from math import sqrt

import numpy as np
import pytest

from experiments.higher_carry import Local, increment, partition, roots
from experiments.spin_phase import gamma


def checked_step(model, mu):
    src, dst, u, a, b = model.step(mu)
    np.testing.assert_allclose(a @ a, a, atol=5e-10)
    np.testing.assert_allclose(b @ b, b, atol=5e-10)
    np.testing.assert_allclose(u.conj().T @ u, a, atol=5e-10)
    np.testing.assert_allclose(u @ u.conj().T, b, atol=5e-10)
    return src, dst, u


@pytest.mark.parametrize('t', range(3))
def test_three_row_rectangle_terminal(t):
    x, y, z, w = gamma(4)
    beta = (6, 4, 2)
    model = Local(increment(beta, t, -1), [x, y, z], w)
    _, dst, u = checked_step(model, (4, 4, 4))
    expected = np.diag([float(label == (t, roots(3, 1))) for label in dst])
    assert np.trace(expected) == 1
    np.testing.assert_allclose(u @ u.conj().T, np.kron(expected, np.eye(4)), atol=1e-10)


def compose(shape, mu, diagonal, z, w):
    p, d = len(shape), len(z)
    first = Local(shape, diagonal, z)
    second = {}
    blocks = {}
    for k in range(p):
        middle = increment(mu, k, -1)
        if not partition(middle):
            continue
        src, dst, a = checked_step(first, middle)
        for r, (t, mid) in enumerate(dst):
            if t not in second:
                axes = diagonal if shape[t] else [*diagonal, z]
                model = Local(increment(shape, t), axes, w)
                second[t] = checked_step(model, mu)
            src2, dst2, b = second[t]
            if (k, mid) not in src2:
                continue
            s = src2.index((k, mid))
            prod = b[:, s*d:(s+1)*d] @ a[r*d:(r+1)*d]
            for i, (j, initial) in enumerate(src):
                for l, (u, final) in enumerate(dst2):
                    key = ((t, u, final), (j, k, initial))
                    block = prod[l*d:(l+1)*d, i*d:(i+1)*d]
                    blocks[key] = blocks.get(key, 0) + block
    rows = sorted({a for a, _ in blocks})
    cols = sorted({b for _, b in blocks})
    return cols, rows, np.block([[blocks.get((r, c), 0*z) for c in cols] for r in rows])


@pytest.mark.parametrize('shape,mu', [
    ((4, 2, 0), (4, 2, 2)),  # birth of the third dummy axis
    ((5, 3, 1), (5, 4, 2)),  # three active rows, repeated weight labels
    ((5, 3, 1), (4, 4, 3)),  # ordinary wall and null Gram directions
    ((5, 3, 2), (4, 4, 4)),  # two legal terminal shifted paths
    ((8, 6, 4, 2), (9, 6, 4, 3)),  # all four rows active
])
def test_adjacent_intertwiner(shape, mu):
    count = sum(bool(x) for x in shape)
    axes = gamma(count+2)
    z, w = axes[-2:]
    src, dst, u = compose(shape, mu, list(axes[:count]), z, w)
    d = len(z)
    v = (w-z)/sqrt(2)
    ordinary = np.zeros((u.shape[1],)*2, complex)
    shifted = np.zeros((u.shape[0],)*2, complex)

    def block(i):
        return slice(d*i, d*(i+1))

    for i, (j, k, subset) in enumerate(src):
        gap = (mu[k]-1-k) - (mu[j]-1-(j == k)-j)
        ordinary[block(i), block(i)] = v/gap
        if (k, j, subset) in src and k != j:
            ind = src.index((k, j, subset))
            ordinary[block(i), block(ind)] = sqrt(1-1/gap**2)*v

    for i, (t, r, subset) in enumerate(dst):
        x, y = shape[t], shape[r]+(r == t)
        a, b = x*(x+1)/2, y*(y+1)/2
        shifted[block(i), block(i)] = (sqrt(b)*w-sqrt(a)*z)/(b-a)
        if (r, t, subset) in dst and r != t:
            ind = dst.index((r, t, subset))
            shifted[block(i), block(ind)] = sqrt(1-(b+a)/(b-a)**2)*v

    assert np.linalg.norm(u)**2 > 1.5*d
    np.testing.assert_allclose(u @ ordinary, shifted @ u, atol=5e-10)
    np.testing.assert_allclose(u @ u.conj().T @ u, u, atol=5e-10)


@pytest.mark.parametrize('shape,rank', [
    ((5, 3, 1), 2),
    ((4, 2, 1), 1),
    ((3, 2, 1), 0),
])
def test_same_weight_two_odd_subsets(shape, rank):
    """Q_31 and Q_21 Q_32 have identical weight and different parity."""
    x, y, z, w = gamma(4)
    model = Local(shape, [x, y, z], w)
    weight = increment(increment(shape, 0, -1), 2)
    columns = list(model.carry(weight).values())
    assert len(columns) == 2
    projector = model.gram(columns, columns)
    expected = np.repeat([0, 1], [4*(2-rank), 4*rank])
    np.testing.assert_allclose(np.linalg.eigvalsh(projector), expected, atol=5e-10)
