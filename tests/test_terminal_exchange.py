"""Amplitude, reverse-selector and terminal layout checks for the reduced word."""
from itertools import combinations, permutations
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from terminal_exchange import (  # noqa: E402
    codebook, coded_blocks, crossing, degree_blocks, recode, schedule, wire_order,
)
from skew_unit import actions  # noqa: E402


CASES = [
    (((0,120),(60,60),(120,0)), (2,1,0)),
    (((0,400),(0,401),(1,0)), (1,1,0)),
    (((0,501),(0,502),(1,501),(2,0)), (1,1,1,0)),
    (((0,600),(0,601),(1,0),(2,0)), (1,1,0,0)),
    (((0,3),(0,4),(1,3)), (0,0,0)),
]


@pytest.mark.parametrize("b",range(1,7))
def test_constant_record_time_and_order(b):
    for g in permutations(range(b)):
        steps = dict(schedule(g))
        prev = tuple(range(b))
        assert wire_order(g,0) == prev
        for t in range(b*b):
            nxt = wire_order(g,t+1)
            if t in steps:
                j = steps[t]
                assert t == crossing(g,*prev[j:j+2])
                assert prev[:j]+prev[j:j+2][::-1]+prev[j+2:] == nxt
            else:
                assert prev == nxt
            prev = nxt


@pytest.mark.parametrize("cells,tags",CASES)
def test_forward_backward_codes_preserve_weights(cells,tags):
    w,book = codebook(cells,tags)
    assert sum(book.values()) <= 4*w <= 1/2
    for rows in set(permutations(tags)):
        for c,mass in book.items():
            out,back,indices = recode(rows,c)
            assert book[back] == mass
            assert recode(out,back) == (rows,c,indices)


@pytest.mark.parametrize("cells,tags",CASES)
def test_truncation_and_clean_one_round_amplification(cells,tags):
    w,book = codebook(cells,tags)
    n = len(cells)
    direct = actions(cells)
    for dest in permutations(range(n)):
        ideal = direct[tuple(i+1 for i in dest)]
        blocks = degree_blocks(cells,tags,dest,len(schedule(dest)))
        np.testing.assert_allclose(blocks.sum(axis=0),ideal,rtol=0,atol=3e-14)
        for d,x in enumerate(blocks):
            assert np.linalg.norm(x,ord=2) <= float(sum(book.values())**d)+1e-13
            half = blocks[:d+1].sum(axis=0)/2
            good = 3*half-4*half @ half.T @ half
            gap = float((4*w)**(d+1)/(1-4*w))
            assert np.linalg.norm(good-ideal,ord=2) <= 6*gap+1e-13


@pytest.mark.parametrize("cells,tags",CASES)
def test_coded_path_sum_against_literal_reduced_word(cells,tags):
    n = len(cells)
    for g in {tuple(reversed(range(n))),tuple((i-n//2)%n for i in range(n))}:
        d = 3 if n <= 3 else 2
        actual = coded_blocks(cells,tags,g,d)
        np.testing.assert_allclose(actual,degree_blocks(cells,tags,g,d),atol=3e-14,rtol=0)


def test_dense_staircase_and_sparse_rim():
    for k in (8,16,32,64):
        rim = tuple((i,k-1-i) for i in reversed(range(k)))
        assert codebook(rim,tuple(range(k)))[0] >= (k-1)/2
        gap = 8*k*(1+k.bit_length())
        spaced = tuple((gap*i,gap*(k-1-i)) for i in reversed(range(k)))
        assert codebook(spaced,tuple(range(k)))[0] <= 1/8


@pytest.mark.parametrize("cells,tags",[
    (((0,90),(1,61),(2,32),(3,3)),(3,2,1,0)),
    (((0,90),(0,91),(1,90),(2,2)),(1,1,1,0)),
    (((0,6),(0,7),(1,4),(2,2)),(1,1,0,0)),
    (((0,0),(0,1),(0,2),(1,1)),(0,0,0,0)),
])
def test_shifted_spin_interaction_frame_and_pin_sign(cells,tags):
    from terminal_exchange import shifted_layers
    n = len(cells)
    for dest in permutations(range(n)):
        d = len(schedule(dest))
        direct = shifted_layers(cells,tags,dest,d,False)
        moving = shifted_layers(cells,tags,dest,d,True)
        np.testing.assert_allclose(moving,direct,atol=8e-14,rtol=0)
        op = direct.sum(axis=0)
        np.testing.assert_allclose(op.T.conj() @ op,np.eye(len(op)),atol=8e-14,rtol=0)


@pytest.mark.parametrize("b",range(2,7))
def test_public_pin_sign_recursion(b):
    from terminal_exchange import short_lift
    from mixed_spin import gamma
    axes = gamma(b)
    for dest in permutations(range(b)):
        sign,pairs = short_lift(dest)
        assert len(pairs)<b
        short = sign*np.eye(len(axes[0]))
        long = np.eye(len(axes[0]))
        for u,v in pairs:
            short = short @ ((axes[v]-axes[u])/np.sqrt(2))
        for _,j in schedule(dest):
            long = ((axes[j+1]-axes[j])/np.sqrt(2)) @ long
        np.testing.assert_allclose(long,short,atol=3e-14,rtol=0)


@pytest.mark.parametrize("b",range(2,7))
def test_restricted_stage_positions_at_partial_time_boundaries(b):
    from terminal_exchange import restricted_schedule
    rng = np.random.default_rng(817+b)
    for _ in range(250):
        dest = tuple(rng.permutation(b))
        group = set(rng.choice(b,size=rng.integers(1,b+1),replace=False))
        lo,hi = sorted(rng.integers(b*b+1,size=2))
        direct = []
        for t,j in schedule(dest):
            if lo <= t < hi:
                w = wire_order(dest,t)
                if w[j] in group and w[j+1] in group:
                    direct.append((t,sum(i in group for i in w[:j])))
        assert list(restricted_schedule(dest,group,lo,hi)) == direct
