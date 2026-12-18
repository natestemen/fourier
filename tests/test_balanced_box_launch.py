"""Numerical isometries and exact public counts for the balanced box walk."""

from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from balanced_box_launch import boxes, launch, plan, sweep
from slab_crossover import compare


@pytest.mark.parametrize("capacity", [1, 2, 3, 4, 5, 15, 16, 17, 1414, 2**51+1])
def test_integer_schedule(capacity):
    for d in [1, 2, 3, 4, 8, 9, 21, 100]:
        p = plan(capacity, d)
        assert p.sign_bound == 1+(capacity-1).bit_length()
        assert 4*p.sign_bound*p.scale < 1
        assert 7*(p.rounds-1) < 22*p.sign_bound <= 7*p.rounds
        e = p.terms
        assert 8*capacity*9**e <= 16**e
        assert 8*capacity*9**(e-1) > 16**(e-1)
        assert 1 << (p.descriptor_bits-1) < 4*d <= 1 << p.descriptor_bits
        assert p.per_particle == (2*p.rounds+1)*(2*(p.descriptor_bits+d)+1)


def test_gaps_use_box_boundaries_even_when_endpoints_are_unoccupied():
    # Width 4, sign offset +2. The actual distance is 11 but the
    # closest possible points in [8,11] and [0,3] are 8 and 3.
    block, = boxes((11,), (0,), 4)
    assert block.gap == 5
    result = launch((11,), (0,), bits=4)
    assert result.envelope[0, 0] == pytest.approx(11/5)
    assert np.linalg.norm(result.right[1]) > 0


def _check(x, y, capacity, d):
    k = len(x)
    model = launch(x, y, capacity=capacity, bits=d)
    p = model.schedule
    # The physical ordering leaves the star last. Moving it first
    # gives the common lower-triangular sign pattern in both cases.
    a = model.target
    reordered = np.roll(a, 1, axis=1) if k > len(y) else a
    assert np.array_equal(reordered > 0, np.tri(k, dtype=bool))
    assert np.allclose(a.T @ a, np.eye(k), atol=3e-14, rtol=0)
    c = model.envelope
    assert np.all(c >= abs(a)-1e-14)
    assert np.all(c <= 3*abs(a)+1e-14)
    assert np.linalg.norm(c, 2) <= 3*p.sign_bound

    # Independent dense witness. Checking the residual alone would
    # not distinguish the intended series from a much longer iteration.
    h = np.block([[np.zeros_like(c), c], [c.T, np.zeros_like(c)]])*p.scale
    z = np.ones(2*k)
    term = z.copy()
    for _ in range(p.terms-1):
        term = h @ term
        z += term
    np.testing.assert_allclose(np.r_[model.u, model.v], z, rtol=1e-14)
    assert np.max(1+h @ z-z) <= .5
    assert np.all(h @ z <= z-.5)

    visits = np.zeros((k, k), dtype=int)
    for block in boxes(x, y, d):
        visits[np.ix_(block.rows, block.columns)] += 1
        assert block.descriptor < 4*d-1
    assert np.all(visits == 1)
    for dist, unitary in ((model.left_descriptors, model.left),
                          (model.right_descriptors, model.right)):
        assert np.all(dist >= 0)
        assert np.all(dist[:, 4*d-1] > 0)
        assert np.all(dist[:, 4*d:] == 0)
        np.testing.assert_allclose(dist.sum(axis=1), 1, atol=1e-14, rtol=0)
        np.testing.assert_allclose(unitary.T @ unitary, np.eye(k), atol=1e-14, rtol=0)
    np.testing.assert_allclose(model.left.T @ model.right, p.scale*a, atol=1e-14, rtol=0)
    # Include all failure rows and the relative sign of the final state.
    np.testing.assert_allclose(model.walk(), model.left @ a, atol=1e-13, rtol=0)


def test_every_nonempty_interlacing_geometry_in_three_bits():
    for count in range(1, 9):
        for points in combinations(range(8), count):
            x, y = points[::2], points[1::2]
            if count % 2 == 0:
                x, y = y, x
            _check(x, y, len(x), 3)


def test_padded_geometry_and_skewed_gaps():
    _check((0,), (), 3, 1)
    _check((1,), (0,), 8, 1)
    _check((1, 4, 5_000, 56_789), (0, 2, 4_999, 50_000), 32, 17)
    _check((1, 3, 8, 9_999, 65_535), (2, 4, 5_000, 60_000), 100, 20)


def test_selected_angle_proxy_against_separate_chunk_layouts():
    low, high = sweep(200_000), sweep(250_000)
    assert low.grid.chunks == high.grid.chunks == 13
    assert 1.05 < low.total/low.grid.direct < 1.06
    assert .90 < high.total/high.grid.direct < .91
    row = sweep(1_000_000)
    assert row.schedule.per_particle == 4389
    assert row.grid.chunks == 25
    assert .36 < row.total/row.grid.direct < .37
    trial = sweep(1000, 12)
    candidates = [compare(1000, m) for m in range(2, 13)]
    assert trial.total == min(g.transfers+trial.schedule.per_particle*g.particles
                              for g in candidates)


@pytest.mark.parametrize("x,y,cap,d", [
    ((), (), 1, 1), ((1,), (1,), 1, 1), ((2,), (3,), 1, 2),
    ((1, 5), (), 2, 3), ((1, 5), (3,), 1, 3), ((1, 5), (3,), 2, 2),
    ((1,), (-1,), 1, 1), ((1,), (0,), True, 1), ((1,), (0,), 2, 0),
])
def test_invalid_geometries_and_caps(x, y, cap, d):
    with pytest.raises(ValueError):
        launch(x, y, capacity=cap, bits=d)
