"""Check the scalar physical trial criterion and the role of unmatched phases."""
from itertools import permutations, product

import numpy as np
import pytest

from experiments import merge_average as avg, merge_telescope as tel
from experiments import square_recoupling as sr
from experiments.merge_crystal import inverse_rsk, lr_rows
from experiments.recoupling_tree import tree


def test_incorrect_carriers_can_be_averaged():
    args = (5, 2, 3)
    trial = avg.trial(*args)
    twirled = avg.averaged(*args)
    assert np.linalg.norm(twirled-trial) > 1
    errors = []
    for src, dst in avg.frames(*args).values():
        raw = dst.conj().T @ trial @ src
        expected = np.trace(raw)/len(raw)*np.eye(len(raw))
        errors.append(np.linalg.norm(raw-expected))
        np.testing.assert_allclose(dst.conj().T @ twirled @ src, expected, atol=1e-13)
    assert max(errors) > .01


def test_parallel_score_has_no_fixed_mask_requirement():
    actual, expected = avg.layer()
    assert np.ptp(abs(expected)) > .1
    np.testing.assert_allclose(actual, expected, atol=1e-13)


def test_monomial_exchange_with_nontrivial_child_and_arbitrary_phases():
    # At six letters, (1,1,1) and (2,1) join maximally at (3,2,1).
    # All couplings on these two root edges are unique in the tested columns.
    group = list(permutations(range(6)))
    index = {w: i for i, w in enumerate(group)}
    half = [index[tuple((x+3) % 6 for x in w)] for w in group]
    tr = tree(6)
    rng = np.random.default_rng(57)
    phases = np.exp(1j*rng.normal(size=len(group)))
    def column(w):
        return phases[index[w]]*tel.endpoint(w, tr, tr, "phase")

    rect = (1, 1, 1)
    shape = (2, 1)
    suffix, = lr_rows(shape, rect, (3, 2, 1))
    for p, q in product(sr.words((), shape), repeat=2):
        u = (2, 1, 0)+tuple(x+3 for x in inverse_rsk(p, q))
        out = inverse_rsk(p+suffix, (1, 2, 3)+q)
        moved, target = column(u)[half], column(out)
        assert abs(np.vdot(target, moved)) == pytest.approx(1., abs=1e-12)


@pytest.mark.parametrize("n", range(2, 8))
def test_unmatched_sign_has_uniformly_large_purity(n):
    for t in sr.shapes(n):
        z = avg.sign_matrix(t)
        assert np.linalg.matrix_rank(z) <= 2
        s = 0.
        if t[0]-2 >= (t[1] if len(t)>1 else 0):
            smaller = tuple(x for x in (t[0]-2,)+t[1:] if x)
            s = sr.dim(smaller)/len(z)
        assert avg.purity(z) == pytest.approx(1-8*s**2*(1-s)**2)
        assert avg.purity(z) >= .5-1e-12
