"""Wire order, stars, group cocycle and derivative of the first-letter constraint."""
from itertools import permutations

import numpy as np
import pytest

from experiments.merge_cocycle import Separated, crossings, left_of


COUNTS = [(1, 1, (1,)), (2, 2, (2,)), (2, 2, (1, 1)), (3, 1, (2, 1))]


def test_local_wire_queries_require_no_outside_positions():
    for g in permutations(range(6)):
        actual = list(g)
        for i, j in crossings(g):
            q = actual.index(j)
            assert actual[q+1] == i
            for v in range(len(g)):
                if v not in (i, j):
                    assert left_of(g, i, j, v) == (v in actual[:q])
            actual[q], actual[q+1] = i, j
        assert actual == list(range(6))


@pytest.mark.parametrize("counts", COUNTS)
def test_final_label_rotation_and_its_exact_derivative(counts):
    p = Separated(*counts)
    z, eps = .047, 1.e-6
    for g in permutations(range(p.r)):
        w, c = p.frame(g, z)
        np.testing.assert_allclose(w @ p.direct(g, 0.), p.direct(g, z), atol=3.e-13)
        derivative = (p.direct(g, z+eps)-p.direct(g, z-eps))/(2*eps)
        np.testing.assert_allclose(c @ p.direct(g, z), derivative, atol=1.e-9)
        np.testing.assert_allclose(c+c.T, 0., atol=1.e-13)
        for i, j in crossings(g):
            delta, b = p.event(g, i, j)
            np.testing.assert_allclose(delta @ b, b @ delta, atol=1.e-13)


@pytest.mark.parametrize("counts", COUNTS)
def test_cocycle_intertwines_and_residual_commutes_with_every_exchange(counts):
    p = Separated(*counts)
    z, eps = .031, 1.e-6
    a = p.cocycle(z)
    h = p.width(z)
    residual = (p.width(z+eps)-p.width(z-eps))/(2*eps) - (a @ h-h @ a)
    for i in range(p.r-1):
        mat = p.adjacent(i, z)
        derivative = (p.adjacent(i, z+eps)-p.adjacent(i, z-eps))/(2*eps)
        np.testing.assert_allclose(a @ mat-mat @ a, derivative, atol=1.e-9)
        np.testing.assert_allclose(h @ mat, mat @ h, atol=2.e-13)
        np.testing.assert_allclose(residual @ mat, mat @ residual, atol=2.e-9)


@pytest.mark.parametrize("counts", COUNTS)
def test_zero_separation_parameter_recovers_collective_rotation(counts):
    p = Separated(*counts)
    leading = sum((p.n[i]-p.n[j]) @ p.swap(i, j)/2
                  for j in range(p.r) for i in range(j))
    np.testing.assert_allclose(p.cocycle(0.), leading, atol=3.e-13)


@pytest.mark.parametrize("counts", COUNTS)
def test_nested_commutator_series_converges_at_small_parameter(counts):
    p = Separated(*counts)
    z = .01
    g = tuple(reversed(range(p.r)))
    coeff = p.series(g, 12)
    true = p.frame(g, z)[1]
    full = np.polynomial.polynomial.polyval(z, coeff)
    short = np.polynomial.polynomial.polyval(z, coeff[:3])
    assert np.linalg.norm(true-short) > 1.e-7
    np.testing.assert_allclose(full, true, atol=5.e-12)


@pytest.mark.parametrize("h,m,rho", [(2, 2, (1,)), (2, 1, (2, 1)), (2, 2, (3,))])
def test_local_frame_matches_independent_coset_average(h, m, rho):
    from experiments import merge_joint_transport as joint

    p = Separated(h, m, rho)
    z = .05
    assert tuple(w for w, _ in p.paths) == joint.words(p.r, rho)
    a, _, ham, _ = joint.generators(z, h, p.r, rho)
    np.testing.assert_allclose(p.cocycle(z), a, atol=5.e-13)
    np.testing.assert_allclose(p.width(z), ham, atol=5.e-13)
