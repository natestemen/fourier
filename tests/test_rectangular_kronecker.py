"""Uniform operator estimate, cutoffs, and opaque polar recovery."""
from itertools import combinations
from math import factorial, prod
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from rectangular_kronecker import (  # noqa: E402
    central_word, clipped_product, occupations, schedule,
)
from one_sided import decode, irreducible_frames  # noqa: E402
from seed_both import reference  # noqa: E402


def test_small_areas_and_simultaneous_success_budget():
    for b in range(2,53):
        sizes = list(schedule(b))
        assert len(sizes)==b-1
        n_min = 2**(b-1)+1
        fail = 0.
        for a,h,d,w in sizes:
            assert 2**b <= d*w <= 64*n_min
            for alphabet in (a,h):
                assert d>=alphabet
                count = alphabet+(1<<b)//alphabet
                fail += 2.**min(0,count+w*np.log2(.8))
        assert fail <= .25


def test_compressed_moments_with_complex_phases():
    v = np.array([1+2j,3j,1,-4,2+5j],complex)
    v /= np.linalg.norm(v)
    letters = (4,1,0,3)
    for h in range(5):
        m = occupations(letters,v,h)
        expected = factorial(h)*sum(prod(abs(v[x])**2 for x in s)
                                    for s in combinations(letters,h))
        np.testing.assert_allclose(m.sum(axis=0),expected,atol=2e-14)
        assert np.linalg.norm(m,2) <= 1+1e-13


@pytest.mark.parametrize("groups",[((0,1),(0,1)),((0,1,2),(0,1),(0,)),((0,1,2),(0,1,2))])
def test_central_compression(groups):
    d = 1+max(max(g) for g in groups)
    z = central_word(groups,.25)
    assert np.linalg.eigvalsh(z)[-1] <= 2**(d+len(groups))


@pytest.mark.parametrize("n,d,drop",[(3,2,(True,False)),(4,2,(True,False)),(5,4,(True,True))])
def test_polar_and_decoder_even_after_actual_truncation(n,d,drop):
    e,k,v,s,ops = clipped_product(n,d,drop)
    assert .5 < min(s) < .95
    assert np.linalg.norm(k.T @ k-np.eye(len(s))) > .25
    np.testing.assert_allclose(v.T @ v,np.eye(len(s)),atol=2e-13)
    for op in ops:
        np.testing.assert_allclose(op @ v, v @ (e.T @ op @ e),atol=2e-13)
    f = irreducible_frames(n,ops)
    blocks = {shape:frame @ v for shape,frame in f.items()}
    np.testing.assert_allclose(decode(n,blocks),reference(n),atol=2e-13,rtol=0)


def test_overaggressive_clip_can_kill_a_direction():
    _,_,_,s,_ = clipped_product(4,2)
    assert min(s)<1e-13
