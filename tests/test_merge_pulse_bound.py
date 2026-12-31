"""Pieri cell in the physical basis and the balanced pulse obstruction."""
from itertools import permutations

import numpy as np
import pytest

from experiments import merge_pulse_bound as mp
from experiments import merge_telescope as mt
from experiments import square_recoupling as sr


@pytest.mark.parametrize("n", range(3, 9))
def test_required_line_has_small_overlap_from_an_independent_four_leaf_contraction(n):
    r, s = mp.hard_pair(n)
    high = (2,)+(1,)*(n-3)
    low = (1,)*(n-2)
    t = mp.arrow(r, s, high, 2*n)
    assert t == (n+2,)+(1,)*(n-2)
    assert mp.arrow(r, s, low, 2*n) == (n+1, 2)+(1,)*(n-3)
    inp = sr.Input(high, (1,), (1,), (n-1,), 0, 0, 0, 0)
    out = sr.Output(t, 0, 0)
    args = r, s, (n,), (n,), inp, out
    v = sr.overlap(*args)
    assert float(sr.factor_squared(*args))*v**2 == pytest.approx(2/(n+1), abs=1e-12)


@pytest.mark.parametrize("m", range(2, 8))
def test_growth_rule_against_all_permutations(m):
    checked = 0
    for w in permutations(range(m)):
        # All four cuts are genuine. The array order is R, S, alpha, beta.
        for a in range(1, m):
            if tuple(sorted(w[a:])) != w[a:]:
                continue
            for c in range(1, m):
                if tuple(i for i in w if i >= c) != tuple(range(c, m)):
                    continue
                (r, s, h, b), inp, out = mt._arrow(w, a, c)
                assert h == (m-c,) and b == (m-a,)
                assert mp.arrow(r, s, inp.kappa, m) == out.t
                checked += 1
    assert checked


@pytest.mark.parametrize("m,r,s", [
    (4, (2,), (2,)), (5, (2, 1), (2,)),
    (6, (2, 1), (2, 1)), (6, *mp.hard_pair(3)), (6, (2, 2), (2, 1)),
])
def test_physical_encoders_and_identity_extension(m, r, s):
    e, f, cross, p = mp.encoders(m, r, s)
    d = sr.dim(r)*sr.dim(s)
    eye = np.eye(e.shape[1])
    np.testing.assert_allclose(e.T @ e, eye, atol=2e-13)
    np.testing.assert_allclose(f.T @ f, eye, atol=2e-13)
    np.testing.assert_allclose(f.T @ e, np.kron(cross, np.eye(d)), atol=2e-13)
    np.testing.assert_allclose(p.T @ p, np.eye(len(p)), atol=1e-14)
    rng = np.random.default_rng(m+sum(r))
    vectors = rng.normal(size=(len(e), 3))+1j*rng.normal(size=(len(e), 3))
    labels = e.T @ vectors
    outside = vectors-e @ labels
    image = outside+f @ np.kron(p, np.eye(d)) @ labels
    np.testing.assert_allclose(e.T @ image, np.kron(cross.T @ p, np.eye(d)) @ labels,
                               atol=2e-13)
    np.testing.assert_allclose(image-f @ (f.T @ image), outside, atol=2e-13)
    np.testing.assert_allclose(image.conj().T @ image, vectors.conj().T @ vectors,
                               atol=2e-11)


@pytest.mark.parametrize("n", [3, 4, 10, 10**3, 10**6])
def test_normalized_central_progress(n):
    delta = 2/(n+1)
    scale = n*(2*n-1)
    p = np.diag([1., 0.])
    q = np.array([[delta, np.sqrt(delta*(1-delta))],
                  [np.sqrt(delta*(1-delta)), 1-delta]])
    eye = np.eye(2)
    z = (3*n*q+(2*n-1)*(eye-q))/scale
    speed = np.sqrt(2*(n-1))/scale
    assert np.linalg.norm(z @ p-p @ z, 2) == pytest.approx(speed, rel=1e-12, abs=1e-22)
    root = np.sqrt(1-(3*n/scale)**2)*q+np.sqrt(1-((2*n-1)/scale)**2)*(eye-q)
    walk = np.block([[z, root], [root, -z]])
    lifted = np.kron(eye, p)
    assert np.linalg.norm(walk @ lifted-lifted @ walk, 2) <= 1.25*speed


def test_character_pair_from_ordinary_young_matrices():
    for cycles in sr.shapes(6):
        permutation = []
        for length in cycles:
            i = len(permutation)
            permutation.extend(range(i+1, i+length))
            permutation.append(i)
        actual = tuple(np.trace(sr.action((), t, tuple(permutation)))
                       for t in ((5, 1), (4, 2)))
        np.testing.assert_allclose(actual, mp.witness_characters(3, cycles), atol=1e-12)


@pytest.mark.parametrize("n", [4, 7, 8, 10, 12, 14])
def test_maximizing_class_changes_to_transpositions(n):
    a, b = mp.witness_characters(n, (1,)*(2*n))
    best = (0, ())
    for cycles in sr.shapes(2*n):
        x, y = mp.witness_characters(n, cycles)
        best = max(best, (abs(x*b-y*a), cycles))
    assert tuple(x for x in best[1] if x > 1) == ((3,) if n < 8 else (2,))
    if n >= 8:
        assert best[0]*n*(2*n-1) == a*b*(n+1)
