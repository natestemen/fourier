"""Hit dynamics without explicit Littlewood–Richardson bases."""
from fractions import Fraction

import numpy as np
import pytest
from scipy.linalg import expm

from experiments import ferrers_hits as fh
from experiments.streaming_induction import partitions, remove_row, tableaux


def test_integer_boundary_duality():
    for n in range(1, 14):
        for shape in map(tuple, partitions(n)):
            for r, (i, _) in enumerate(fh.turns(shape)):
                mu = remove_row(shape, i+1)
                p = Fraction(fh.hook_dimension(shape), n*fh.hook_dimension(mu))
                for s in range(len(fh.turns(shape))):
                    assert fh.boundary(shape, r, s) == (p if r == s else 0)


@pytest.mark.parametrize("n", range(2, 6))
def test_integer_corner_lift(n):
    a, b = range(0, n, 2), range(n//2)
    c = fh.code(n)
    h = fh.lift(n, a, b)
    assert (h-h.T).nnz == 0
    true = np.diag(fh.hit_counts(n, a, b))
    np.testing.assert_allclose((c.T@h@c).toarray(), true, atol=2.e-13)
    if n >= 3:
        wrong = fh.lift(n, a, b, correction=False)
        assert np.linalg.norm((c.T@wrong@c).toarray()-true) > 0.1


@pytest.mark.parametrize("n", range(2, 7))
def test_both_ends_of_monotone_path_formula(n):
    for sh in map(tuple, partitions(n)):
        for i, j in fh.turns(sh):
            mu = remove_row(sh, i+1)
            keep = np.array([[int(q+(i+1,)==p) for p in tableaux(sh)]
                             for q in tableaux(mu)])
            for column in (False, True):
                hist = fh.transpose(sh) if column else sh
                d = fh.boundary_map(hist, j if column else i, column=column)
                source = fh.visible(sh, column)
                out = fh.visible(mu, column)
                np.testing.assert_allclose(d@source, out@keep, atol=2.e-13)
                np.testing.assert_allclose(d.T@out, source@keep.T, atol=2.e-13)


def test_need_both_corrections():
    sh = (3, 2, 1)
    r = 1
    bare, left, right = fh.boundary_map(sh, r, parts=True)
    w = float(fh.dual_weights(sh, r)[r])
    src = fh.visible(sh)
    tail = fh.visible((3, 1, 1))
    np.testing.assert_allclose((w*right-bare)@src, 0., atol=1.e-13)
    np.testing.assert_allclose((left-bare).T@tail, 0., atol=1.e-13)
    assert np.linalg.norm((left-bare)@src) > 0.1
    assert np.linalg.norm((w*right-bare).T@tail) > 0.1


@pytest.mark.parametrize("n", range(2, 6))
def test_full_phase_including_leakage(n):
    values, positions = range(1, n, 2), range(n//2)
    y = fh.hybrid_code(n)
    counts = fh.hit_counts(n, values, positions)
    h = fh.hybrid_lift(n, values, positions)
    charge = fh.hybrid_charge(n)
    np.testing.assert_allclose(y.T@h@y, np.diag(counts), atol=2.e-13)
    np.testing.assert_allclose(charge@y, 0., atol=2.e-13)
    assert np.linalg.norm(h@y-y*counts) > .6
    if n == 2:
        err = np.linalg.norm(expm(1j*np.pi*h)@y-y*(-1.)**counts)
        assert err == pytest.approx(np.sqrt(8/3))
    for fixed in (fh.resonant(h, charge), fh.repaired_hybrid(n, values, positions)):
        np.testing.assert_allclose(fixed@y, y*counts, atol=2.e-13)
        np.testing.assert_allclose(expm(1j*np.pi*fixed)@y, y*(-1.)**counts, atol=2.e-12)


def test_long_paths_can_matter_at_small_size():
    sh = (3, 2, 1)
    r = 0
    full = fh.boundary_map(sh, r)
    short = fh.boundary_map(sh, r, cutoff=1)
    assert np.linalg.norm((short-full)@fh.visible(sh)) > .05
    np.testing.assert_array_equal(full, fh.boundary_map(sh, r, cutoff=2))


@pytest.mark.parametrize("hist, column", [
    ((3, 2, 1), False), ((3, 2, 1), True), ((4, 3), False), ((4, 3), True),
    ((3, 3, 1), False),
])
def test_collective_cap_on_both_endpoints(hist, column):
    sh = fh.transpose(hist) if column else hist
    for i, j in fh.turns(sh):
        r = j if column else i
        stats = []
        exact = fh.boundary_map(hist, r, column=column)
        capped = fh.clipped_map(hist, r, column=column, stats=stats)
        np.testing.assert_allclose(fh.clipped_map(hist, r, column=column, clip=False),
                                   exact, atol=2.e-13)
        if hist == (4, 3):
            assert any(s > bound + .1 for s, bound in stats)
            assert np.linalg.norm(exact-capped) > .01
        src = fh.visible(sh, column)
        tail = fh.visible(remove_row(sh, i+1), column)
        np.testing.assert_allclose((exact-capped)@src, 0., atol=2.e-13)
        np.testing.assert_allclose((exact-capped).T@tail, 0., atol=2.e-13)
