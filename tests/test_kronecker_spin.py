from math import sqrt
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from kronecker_spin import (  # noqa: E402
    bells, compare_actions, edge_frames, levels, physical_frame, spin_strings, spin_up,
)


@pytest.mark.parametrize("p,r",[(1,7),(2,3),(3,2),(3,3),(3,5),(4,4),(4,6),(5,5)])
def test_bell_edge_overlap_is_the_exterior_spin_ladder(p,r):
    n = p*r
    for k in range(n):
        a,b = edge_frames(p,r,k)
        for x in (a,b):
            np.testing.assert_allclose(x.T @ x,np.eye(x.shape[1]),atol=3e-14,rtol=0)
        np.testing.assert_allclose(b.T @ a*sqrt((k+1)*(n-k)),spin_up(p,r,k),
                                   atol=3e-14,rtol=0)


@pytest.mark.parametrize("p,r",[(2,5),(3,3),(3,5),(4,4),(4,5),(5,5)])
def test_coherent_copies_and_polar_action(p,r):
    n = p*r
    strings = dict(spin_strings(p,r))
    if p==r==4:
        assert strings[4][4].shape[1]==2
    for k in range(n):
        a,b = edge_frames(p,r,k)
        diff = a-b @ (b.T @ a)
        u,s,v = np.linalg.svd(diff,full_matrices=False)
        polar = (u*(s>1e-8)) @ v
        cols = []
        for j,string in strings.items():
            if k not in string:
                continue
            x = string[k]
            cols.append(x)
            y = diff @ x
            z = sqrt(j*(n+1-j)/((k+1)*(n-k)))
            np.testing.assert_allclose(polar.T @ y,z*x,atol=1e-12,rtol=0)
            if k+1 in string:
                np.testing.assert_allclose(b.T @ (a @ x),sqrt(1-z*z)*string[k+1],
                                           atol=3e-12,rtol=0)
        frame = np.column_stack(cols)
        np.testing.assert_allclose(frame @ frame.T,np.eye(len(levels(p,r)[k])),
                                   atol=2e-11,rtol=0)


@pytest.mark.parametrize("p,r",[(1,4),(2,3),(3,2),(2,5),(3,3)])
def test_orthogonalized_frame_spans_all_physical_two_block_states(p,r):
    frame,indices = physical_frame(p,r)
    np.testing.assert_allclose(frame.T @ frame,np.eye(len(indices)),atol=1e-12,rtol=0)
    for k in range(p*r+1):
        v = bells(p,r,k)
        np.testing.assert_allclose(frame @ (frame.T @ v),v,atol=1e-12,rtol=0)


@pytest.mark.parametrize("p,r",[(2,2),(2,3),(3,2),(2,4),(3,3)])
def test_all_signed_young_matrix_elements(p,r):
    n = p*r
    rng = np.random.default_rng(589)
    for swaps in (range(1,n),rng.integers(1,n,size=2*n),[n//2]):
        observed,target = compare_actions(p,r,swaps)
        np.testing.assert_allclose(observed,target,atol=3e-12,rtol=0)
