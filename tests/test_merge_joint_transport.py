"""Joint velocity on each entire active carrier, including its sign."""
from itertools import combinations

import numpy as np
import pytest

from experiments import merge_joint_transport as mt
from experiments import merge_spin_frame as spin
from experiments.merge_pulse_bound import _induce


CASES = [
    (4, 1, (), ()), (6, 2, (), (2,)), (7, 1, (2, 1), (2, 1)),
    (4, 1, (1,), (2,)), (5, 1, (1,), (1, 1)),
    (6, 1, (2,), (2, 1)), (7, 1, (2, 1), (3, 1)),
    (8, 2, (2,), (2, 2)), (8, 2, (2,), (3, 1)),
    (8, 2, (1, 1), (3, 1)), (9, 2, (2, 1), (3, 2)),
]


@pytest.mark.parametrize("k,h,rho,eta", CASES)
def test_all_columns_match_literal_young_shuffle(k, h, rho, eta):
    true = mt.young_target(k, h, rho, eta)
    result = mt.transport(k, h, rho, eta)
    np.testing.assert_allclose(true.T @ true, np.eye(true.shape[1]), atol=1.e-12)
    np.testing.assert_allclose(result, (-1)**sum(rho)*true, atol=1.e-10, rtol=0.)


@pytest.mark.parametrize("h,rho,eta", [
    (1, (1,), (2,)), (2, (2,), (3, 1)), (2, (2, 1), (3, 2)),
])
def test_infinite_seed_is_all_down_on_each_mask(h, rho, eta):
    l, r = sum(rho), sum(eta)
    frame = spin.reverse_frame(h, l, r-l)
    data = mt.initial(h, rho, eta)
    d = len(mt._paths((), rho))
    for j, mask in enumerate(combinations(range(r), l)):
        holes = tuple(i for i in range(r) if i not in mask)
        ideal = _induce(rho, eta, holes).T
        for q in range(d):
            offset = (j*d+q)*len(frame)
            bits = frame @ data[offset:offset+len(frame)]
            np.testing.assert_allclose(bits[0], ideal[q], atol=1.e-13)
            np.testing.assert_allclose(bits[1:], 0., atol=1.e-13)


@pytest.mark.parametrize("x", [0., .0123, .074, .111])
def test_joint_differential_equations_with_interacting_letters(x):
    h, r, rho = 2, 5, (2, 1)
    a, b, H, dH = mt.generators(x, h, r, rho)
    ops, _ = mt.matrices(x+1.e-18j, h, r, rho)
    np.testing.assert_allclose(a+a.T, 0., atol=1.e-12)
    np.testing.assert_allclose(b+b.T, 0., atol=1.e-12)
    for z in ops:
        np.testing.assert_allclose(a@z.real-z.real@a, z.imag/1.e-18, atol=5.e-12)
        np.testing.assert_allclose(b@z.real-z.real@b, 0., atol=5.e-12)
    vals, u = np.linalg.eigh(H)
    assert np.count_nonzero(vals < 1.e-9) == 20
    # The half-gap is a large-row bound. Test the unrelaxed estimate too.
    assert vals[20] >= 1-r*x/(1-(r-1)*x)-1.e-12
    if (3*r-1)*x <= 1:
        assert vals[20] >= .5-1.e-12
    else:
        assert vals[20] == pytest.approx(1-3*x/(1-4*x))
    ker = u[:, vals < 1.e-9]
    np.testing.assert_allclose((dH+H@(a+b)) @ ker, 0., atol=2.e-11)
    assert np.linalg.norm((dH+H@a) @ ker) > 1.


def test_matching_the_action_alone_loses_output_amplitudes():
    args = 9, 2, (2, 1), (3, 2)
    full = -mt.young_target(*args)
    partial = mt.transport(*args, amplitude=False)
    assert np.linalg.norm(partial-full) == pytest.approx(.9280084239, abs=1.e-8)



@pytest.mark.parametrize("k,h,rho,eta,surplus", [
    (6, 1, (2,), (2, 1), 1), (6, 1, (1,), (2,), 3), (7, 2, (1,), (3,), 2),
])
def test_positive_spectator_surplus(k, h, rho, eta, surplus):
    true = mt.young_target(k, h, rho, eta, surplus)
    result = mt.transport(k, h, rho, eta, surplus=surplus)
    np.testing.assert_allclose(result, (-1)**sum(rho)*true, atol=1.e-10, rtol=0.)


@pytest.mark.parametrize("args", [(8, 2, (2,), (2, 2)), (9, 2, (2, 1), (3, 2))])
def test_filtered_rotation_also_recovers_the_outgoing_frame(args):
    true = mt.young_target(*args)
    result = mt.transport(*args, cutoff=96)
    assert np.linalg.norm(result-(-1)**sum(args[2])*true) < 1.e-8


@pytest.mark.parametrize("left,right", [
    ((2,), (1, 1)), ((1,), (2,)), ((1, 1), (1,)), ((2,), (2,)),
])
def test_paired_axes_match_physical_incidence_polar(left, right):
    from experiments.merge_flow import rank_polar
    src, dst = mt.paired_physical(4, 1, (1,), left, right)
    assert src.shape == dst.shape == (209, 1)
    assert np.linalg.norm(src) == pytest.approx(1.)
    assert np.linalg.norm(rank_polar(4, .5) @ src-dst) < 1.e-10
