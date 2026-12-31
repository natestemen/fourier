"""Physical exit, mixed-mask signs and routing in true Young coordinates."""
import numpy as np
import pytest

from experiments import merge_exit as ex


@pytest.mark.parametrize("top,tail", [
    ((4, 3), (1,)), ((6, 4), (3, 1)), ((9, 8), (4, 3, 2)),
    ((111, 97), (9,)*7), ((1200, 1100), (40,)*10),
])
def test_joint_placement_changes_only_two_hook_rows(top, tail):
    ratio, predicted = ex.placement_squared(top, tail)
    assert ratio == predicted
    assert ratio >= np.exp(-2*sum(tail)/(top[1]-tail[0]+1))


@pytest.mark.parametrize("k,h,rho", [
    (4, 1, (1,)), (5, 1, (1, 1)), (6, 1, (2,)), (6, 1, (2, 1)),
    (7, 1, (2, 1)),
])
def test_whole_shared_tail_and_two_sided_sign(k, h, rho):
    _, exact = ex.outgoing(k, h, rho, rho)
    anchor = ex.anchor(k, h, rho)
    np.testing.assert_allclose(exact, (-1)**sum(rho)*anchor, atol=2.e-13)
    np.testing.assert_allclose(anchor.T @ anchor, np.eye(anchor.shape[1]), atol=1.e-13)


@pytest.mark.parametrize("pattern", [
    (True, False, False), (False, True, False), (True, True, False),
    (True, False, True), (True, True, False, False),
])
def test_physical_routing_has_only_the_fully_crossed_component(pattern):
    k = 7
    l = sum(pattern)
    paths = ex._paths((k-len(pattern),), (k+2, k-2-l, l))
    actual, predicted = ex.stable_sort(paths, k, pattern)
    assert actual.size > 0
    np.testing.assert_allclose(actual, predicted, atol=1.e-13)
    assert np.all(np.linalg.norm(actual, axis=0) > .5)


@pytest.mark.parametrize("k,h,rho,eta", [
    (4, 1, (1,), (2,)), (5, 1, (1,), (1, 1)),
    (6, 1, (2,), (3,)), (6, 1, (2,), (2, 1)),
    (6, 1, (1, 1), (2, 1)), (6, 1, (1, 1), (1, 1, 1)),
    (6, 2, (1,), (2, 1)), (6, 2, (1,), (3,)),
    (7, 2, (2,), (2, 2)), (7, 1, (2, 1), (3, 1)),
])
def test_exact_sorted_component_has_the_same_sign_for_every_eta(k, h, rho, eta):
    exact, seed = ex.sorted_component(k, h, rho, eta)
    scalar = np.vdot(seed, exact)/np.vdot(seed, seed)
    assert (-1)**sum(rho)*scalar > 0
    np.testing.assert_allclose(exact, scalar*seed, atol=2.e-13)


def test_uniform_mask_fails_for_symmetric_two_step_input():
    paths, values = ex.outgoing(4, 1, (1,), (2,))
    pairs = {w: (c, v[0]) for (w, c), v in zip(paths, values, strict=True)}
    checked = 0
    for w, (c, x) in pairs.items():
        if w[-2] != 3 or abs(x) < 1e-10:
            continue
        y = pairs[w[:-2]+(w[-1], w[-2])][1]
        gap = c[-1]-c[-2]
        low_first = x*x/(x*x+y*y)
        assert low_first > .5
        assert low_first == pytest.approx(.5*(1+1/gap))
        checked += 1
    assert checked > 2


@pytest.mark.parametrize("k,r,rho", [
    (16, 4, (1,)), (20, 5, (2,)), (24, 6, (2, 1)), (13, 5, (1, 1, 1)),
])
def test_one_collective_commutator_fixes_every_adjacent_exchange(k, r, rho):
    from scipy.linalg import expm
    masks, bits, swaps, gen = ex.pair_rotation(r, k, rho)
    np.testing.assert_allclose(gen+gen.T, 0., atol=1.e-13)
    unitary = expm(gen)
    for i in range(r-1):
        swap = swaps[i, i+1]
        first = (bits[i]-bits[i+1])/k
        np.testing.assert_allclose(gen @ swap - swap @ gen, first, atol=1.e-13)
        error = unitary @ swap @ unitary.T - swap - first
        assert np.linalg.norm(error, 2) <= r/k**2


@pytest.mark.parametrize("k,h,rho,eta", [
    (5, 1, (1,), (2,)), (5, 1, (1,), (1, 1)),
    (6, 1, (2,), (3,)), (6, 1, (2,), (2, 1)),
    (6, 1, (1, 1), (2, 1)), (6, 1, (1, 1), (1, 1, 1)),
    (6, 2, (1,), (2, 1)), (6, 2, (1,), (3,)),
    (7, 1, (2, 1), (3, 1)), (8, 2, (2,), (2, 2)), (8, 2, (2,), (3, 1)),
])
def test_corrected_angular_overlap_against_full_young_action(k, h, rho, eta):
    true, raw, corrected = ex.corrected_overlap(k, h, rho, eta)
    for mat in (true, raw, corrected):
        np.testing.assert_allclose(mat.T @ mat, np.eye(mat.shape[1]), atol=1.e-12)
    scale = (-1)**sum(rho)/true.shape[1]
    old, new = [scale*np.vdot(true, x) for x in (raw, corrected)]
    # These are finite examples. The bound does not require pointwise improvement.
    assert .9 < old < new < 1


def test_sorting_all_masks_requires_separated_shapes():
    with pytest.raises(ValueError, match="not separated"):
        ex.corrected_overlap(7, 2, (2,), (2, 2))


@pytest.mark.parametrize("k,h", [(4, 1), (5, 1), (8, 2), (10, 2)])
def test_two_high_branches_must_be_reweighted_as_well_as_rotated(k, h):
    w, exact, angle_only, repaired = ex.two_path_repair(k, h)
    assert w == pytest.approx((k-h-1)*(h+2)/((k-1)*(2*h+2)))
    assert np.linalg.norm(exact+angle_only) > .001
    np.testing.assert_allclose(exact, -repaired, atol=2.e-13)
