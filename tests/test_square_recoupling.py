"""Checks of the realignment, normalizing density and multiplicity gauges."""
from fractions import Fraction
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import square_recoupling as sr  # noqa: E402


@pytest.mark.parametrize("r,s,v,h,n", [
    ((), (), (1,1,1), (1,1,1), 6),
    ((2,1), (2,1), (2,1), (1,2), 19),
    ((2,1), (2,1), (2,1,0), (1,2), 19),
    ((2,1), (2,1), (2,2), (2,2), 29),
    ((1,), (2,), (2,1), (1,1,2), 15),
    ((2,1), (2,1), (1,1,1), (1,1,1), 82),
    ((2,1), (2,1), (2,1,1), (1,2,1), 135),
    ((3,2,1), (3,2,1), (2,1), (2,1), 51),
])
def test_all_three_orthogonal_factors_against_grid(r, s, v, h, n):
    size, _, err, diff = sr.check(r, s, v, h)
    assert n == size
    assert max(err, diff) < 3e-13


def test_three_spectator_indices_and_true_outer_multiplicities():
    sides = ((2,1),)*4
    inputs, outputs, x = sr.kernel(*sides)
    assert len(inputs) == len(outputs) == 10
    assert {(j.x,j.y) for j in outputs if j.t == (3,2,1)} == set(product(range(2), repeat=2))
    assert {sum(i.omega) for i in inputs} == set(range(4))
    np.testing.assert_allclose(x.T @ x, np.eye(10), atol=2e-13)
    # The unweighted realignment has the right shape but is far from unitary.
    raw = sr.kernel(*sides, rescale=False)[2]
    assert np.linalg.norm(raw.T @ raw-np.eye(10)) > 10
    for a, b in product(inputs, outputs):
        dims = tuple(sr.dim(shape) for shape in a[1:4])
        for idx in product(*(range(d) for d in dims)):
            assert sr.overlap(*sides, a, b, idx) == pytest.approx(sr.overlap(*sides, a, b),
                                                                 abs=2e-13)


def test_multiplicity_two_restriction_is_a_pair_of_orthogonal_intertwiners():
    source, target = (2,1), (3,2,1)
    maps = sr.subduction(source, source, target)
    assert len(maps) == 2
    for p, q in product(range(2), repeat=2):
        np.testing.assert_allclose(maps[p].T @ maps[q], (p == q)*np.eye(2), atol=2e-13)
        for big, small in zip(sr.generators(source, target), sr.generators((), source), strict=True):
            np.testing.assert_allclose(big @ maps[p], maps[p] @ small, atol=2e-13)


def test_projection_loss_on_square_carriers():
    for side in (1, 2):
        a = (side,)*side
        r, s = (2*side,)*side, (side,)*(2*side)
        i = sr.Input(a, a, a, (), 0, 0, 0, 0)
        o = sr.Output(r+a, 0, 0)
        probability = sr.projection_success(side)
        assert sr.factor_squared(r, s, a, a, i, o) * probability == 1
        assert sr.overlap(r, s, a, a, i, o)**2 == pytest.approx(float(probability), abs=2e-13)
    for side in (4, 8, 16):
        assert sr.projection_success(side) < Fraction(8, 9)**(side**2)
