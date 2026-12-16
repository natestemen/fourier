"""Checks for the single-rectangle induction reduction."""
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from blade_group import (  # noqa: E402
    extend, frames, generators, highest_split, padded_frames, plus,
    rectangle_merge, recursive, row_shuffle, shuffles, split_digits, templates,
)
from one_sided import decode, seeds  # noqa: E402
from seed_both import reference  # noqa: E402
from streaming_induction import tableaux, young_generator  # noqa: E402


def check_merge(a,b,oracle):
    ops = generators(a,b)
    stacked = np.vstack([v.reshape(-1,len(ops[0])) for v in oracle.values()])
    np.testing.assert_allclose(stacked.conj().T @ stacked,np.eye(len(ops[0])),
                               atol=5e-12,rtol=0)
    for s,v in oracle.items():
        for i,op in enumerate(ops,1):
            target = np.einsum('ij,jab->iab',young_generator(s,i),v)
            np.testing.assert_allclose(v @ op,target,atol=5e-12,rtol=0)


@pytest.mark.parametrize("j",range(11))
def test_dyadic_envelope_and_lr_row_cap(j):
    m = 2**j
    rects,profile,big = templates(m)
    assert all(sum(r)==m and len(set(r))==1 for r in rects)
    assert sum(profile)==m*(j+1)
    assert all(m//i <= h <= 2*m//i for i,h in enumerate(profile,1))
    assert all(2*profile[(i-1)//2] == big[i-1] for i in range(1,2*m+1))
    assert sum(big)==4*m*(j+1)
    assert len(set(big))==j+1


@pytest.mark.parametrize("b,j",[(3,4),(5,3),(7,3),(11,2),(21,2)])
def test_higher_radix_and_fixed_envelope_lower_bound(b,j):
    m = b**j
    rects,profile,big = templates(m,b)
    assert all(sum(r)==(b-1)*m for r in rects)
    assert len(set(big))==j+1
    assert all(m//i <= h for i,h in enumerate(profile,1))
    assert sum(big)==4*sum(profile)==4*(b-1)*m*(j+1)
    assert sum(profile) >= m*(j+1)/2*((m+1)**(1/(j+1))-1)


@pytest.mark.parametrize("m",[4,8,16,32,64,128,256])
def test_first_star_can_visit_wide_blocks_at_m_different_positions(m):
    from math import isqrt
    from streaming_induction import addable_rows, removable_rows
    _,_,big = templates(m)
    d = isqrt(m)
    for t in range(m):
        s = (d+t,)+tuple(range(d-1,0,-1))
        assert all(x <= y for x,y in zip(s,big))
        assert len(removable_rows(s))==d and len(addable_rows(s))==d+1


@pytest.mark.parametrize("a,b",[
    ((1,),(1,)), ((2,1),(2,)), ((2,1),(1,1)), ((2,1),(2,1)), ((1,),(2,2)),
])
def test_exact_row_copy_including_nonscalar_factors(a,b):
    s = plus(a,b)
    seed = row_shuffle(a,b)
    oracle = frames(a,b)
    assert oracle[s].shape[1]==1
    split = highest_split(a,b,oracle)
    np.testing.assert_allclose(split[:,tableaux(s).index(seeds(s)[0])],seed,
                               atol=3e-12,rtol=0)
    np.testing.assert_allclose(split.T.conj() @ split,np.eye(len(tableaux(s))),
                               atol=3e-12,rtol=0)
    for i,op in enumerate(generators(a,b),1):
        np.testing.assert_allclose(op @ split,split @ young_generator(s,i),atol=3e-12,rtol=0)


@pytest.mark.parametrize("a,b,c,d",[
    ((1,),(1,),(2,1),(2,)), ((2,),(1,1),(2,1),(1,1)),
    ((1,1),(1,),(2,1),(2,1)), ((2,1),(1,),(3,1),(1,1)),
])
def test_full_padding_intertwiner_and_reverse_supply(a,b,c,d):
    embed = extend(a,b,c,d)
    for old,new in zip(generators(a,b),generators(c,d)):
        np.testing.assert_allclose(new @ embed,embed @ old,atol=1e-14,rtol=0)
    oracle = padded_frames(a,b,c,d)
    check_merge(a,b,oracle)
    np.testing.assert_allclose(highest_split(a,b,oracle),highest_split(a,b,frames(a,b)),
                               atol=5e-12,rtol=0)


@pytest.mark.parametrize("a,b,c",[
    ((1,),(1,),(1,1)), ((2,),(2,),(1,1)), ((2,1),(1,),(1,1)),
])
def test_split_and_reassociate_without_lr_basis_change(a,b,c):
    oracle = rectangle_merge(a,b,c)
    check_merge(a,plus(b,c),oracle)
    if a == (2,1):
        assert np.linalg.matrix_rank(oracle[(3,2,1)][0],tol=1e-9)==2


@pytest.mark.parametrize("n",[2,3,4,5])
def test_opaque_unsigned_merges_recover_both_standard_indices(n):
    oracle = recursive(n)
    f = reference(n)
    actual = decode(n,oracle)
    np.testing.assert_allclose(actual,f,atol=4e-12,rtol=0)
    group = tuple(permutations(range(n)))
    b = n//2
    even = tuple(range(1,n,2))
    # Inverse identifies h. Read h^{-1}E on the transposed column, then restore.
    masks = [shuffles(n-b,b).index(split_digits(tuple(np.argsort(h)),even)[0])
             for h in group]
    for j,x in enumerate(shuffles(n-b,b)):
        got = (actual[:,np.equal(masks,j)] @ actual[:,np.equal(masks,j)].conj().T) @ f
        want = f * np.array([tuple(i for i,y in enumerate(h) if y in even)==x for h in group])
        np.testing.assert_allclose(got,want,atol=5e-12,rtol=0)
