"""Independent checks for a common error that moves hidden labels."""
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from threshold_coherence import (  # noqa: E402
    effects, evolve, example, grid, lengths, multiproduct, weights,
)


def test_actual_noncommuting_boundary_and_cancellation():
    q, right, left = example(4)
    eye = np.eye(len(q))
    e = effects(q, right)
    for cut, mat in e.items():
        ev = np.linalg.eigvalsh(mat)
        assert min(ev) >= -1e-12 and max(ev) <= 1+1e-12
        outside = abs(q-cut) > 2
        np.testing.assert_array_equal(mat[outside], np.diag(q >= cut)[outside])
    err = sum(e.values()) - 3*eye - np.diag(q)
    np.testing.assert_allclose(err, eye[right]/4-eye/2)
    np.testing.assert_allclose(err[np.ix_(left, left)], err)
    assert np.linalg.norm(err @ np.diag(q)-np.diag(q) @ err) > .1
    a = err+np.diag(q)
    b = a[np.ix_(left, left)]
    target = np.diag((-1.)**(q-q[left]))
    assert np.linalg.norm(evolve(a, np.pi) @ evolve(b, -np.pi)-target) > .1
    np.testing.assert_allclose(evolve(a-b, np.pi), target, atol=1e-13)


def test_grid_effects_and_local_propagation():
    # A path of levels with a genuine, overlapping nearest-neighbor perturbation.
    q = np.arange(109)
    e = effects(q, q)
    eye = np.eye(len(q))
    for i in range(len(q)-1):
        e[i][i, i+1] = e[i][i+1, i] = .24
    stops = list(range(-3, 124, 12))
    f, total = grid(e, stops, .19)
    assert np.linalg.norm(e[9] @ e[10]-e[10] @ e[9]) > .01
    np.testing.assert_allclose(sum(f), eye, atol=1e-12)
    for effect in f:
        assert min(np.linalg.eigvalsh(effect)) > -1e-12
    a = sum(e.values()) - 3*eye
    np.testing.assert_allclose(total, evolve(a, .19), atol=1e-12)
    # Putting the same effect on both sides instead would not be unitary.
    assert np.linalg.norm(sum(m @ m for m in f)-eye) > .1


@pytest.mark.parametrize("order", [2, 3, 7, 12, 20])
def test_exact_stable_extrapolation(order):
    l = lengths(order)
    c = weights(l)
    assert sum(c) == 1
    assert sum(map(abs, c)) <= 8
    for d in range(1, order):
        assert sum(x*Fraction(1, m)**d for x, m in zip(c, l, strict=True)) == 0


@pytest.mark.parametrize("size", [6, 12, 30])
def test_interaction_picture_subtraction(size):
    # Modest interpolation nodes let this check run in machine precision.
    rng = np.random.default_rng(88)
    q = np.arange(size)
    q2 = q//2
    k = np.diag(rng.normal(size=size)/10)
    k += np.diag(np.ones(size-1)/3, 1) + np.diag(np.ones(size-1)/3, -1)
    a = np.diag(q)+k
    b = np.diag(q2)+k
    t = .17
    want = evolve(np.diag(q-q2), t)
    errors = [np.linalg.norm(multiproduct(a, b, t, [1 << i for i in range(m)])-want, 2)
              for m in [1, 2, 3, 4]]
    assert all(y < x/10 for x, y in zip(errors[:-1], errors[1:], strict=True))
    assert errors[-1] < 1e-7


def test_one_tableau_marker_on_every_six_point_permutation():
    from itertools import permutations
    from threshold_coherence import oriented_decoder

    for pi in permutations(range(6)):
        assert oriented_decoder(pi) == pi
