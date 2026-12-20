"""Direct tensor and reduced carry checks of the Cholesky gauge."""
from itertools import combinations
from math import comb, sqrt

import numpy as np
import pytest

from experiments.higher_carry import Local, increment, roots
from experiments.mixed_spin import double_staircase
from experiments.rectangle_spin import frame, volume
from experiments.spin_phase import gamma
from experiments.square_frame import gram
from experiments.triangular_gauge import (
    add, determinant, last, norm2, odd, terminal_prediction,
)


@pytest.mark.parametrize("p,q", [(2, 2), (2, 3), (2, 5), (3, 3)])
def test_raising_word_on_colored_determinant(p, q):
    state = add(determinant(p, q), determinant(p, q, 3), 2j)
    flipped = last(state)
    for a, b in combinations(range(p), 2):
        before = norm2(state)
        state = odd(state, a, b)
        flipped = odd(flipped, a, b)
        assert norm2(state) == pytest.approx((q+b-2*a-1)*before)
    predicted = terminal_prediction(state, p, q)
    assert norm2(state) > 0
    assert norm2(add(predicted, flipped, -(-1)**comb(p, 2))) < 1e-18 * norm2(state)


@pytest.mark.parametrize("p,q", [(2, 2), (2, 4), (3, 4)])
def test_terminal_axis_through_independent_carry_gate(p, q):
    beta = double_staircase(p, q)
    factor = np.linalg.cholesky(frame(p, q-p) if q > p else gram(p))
    axes = gamma(2*(p//2+1))
    n = len(axes[0])
    for t in range(p):
        shape = increment(beta, t, -1)
        x = shape[t]
        z = axes[p] if x else axes[p-1]
        local = Local(shape, axes[:p], z)
        src, dst, u, _, _ = local.step((q,)*p)
        row = dst.index((t, roots(p, 1)))
        v = u[row*n:(row+1)*n]
        bare = np.kron(np.eye(len(src)), z)
        target = np.einsum("i,iab->ab", factor[p-1-t], axes[:p][::-1])
        if q > p:
            target += (q-p)/sqrt(x*(x+1))*z
        if comb(p, 2) % 2:
            target = -axes[0] @ target @ axes[0]
        np.testing.assert_allclose(v @ bare @ v.conj().T, target, atol=3e-10)


@pytest.mark.parametrize("p", [2, 4, 6, 8])
def test_public_copy_frame_orientation(p):
    axes = gamma(p+2)
    full = volume(axes)
    z = axes[0] if comb(p, 2) % 2 else np.eye(len(full))
    public = [z @ (1j*full @ c) @ z for c in axes[:p][::-1]]
    np.testing.assert_allclose(volume(public), volume(axes[:p]), atol=1e-13)


@pytest.mark.parametrize("p", [2, 3, 4, 5, 8, 25, 64])
@pytest.mark.parametrize("c", [0, 1, 9, 1003])
def test_cartan_signs_and_uniform_axis(p, c):
    factor = np.linalg.cholesky(frame(p, c) if c else gram(p))
    beta = double_staircase(p, p+c)
    assert np.max(np.tril(factor, -1)) == 0
    np.testing.assert_allclose(factor @ np.sqrt(beta[::-1]), np.ones(p), atol=1e-11)
