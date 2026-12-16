from itertools import permutations
from pathlib import Path
from random import Random
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from exchange_phase import (  # noqa: E402
    Rectangles, crossing_moments, direct_moments, layer_change,
    mask_edges, matching_code, query_change, shifts, split_direct,
    split_rectangular, two_sign, witness,
)
from mask_phase import alternating, image, permutation, sign, walsh  # noqa: E402


@pytest.mark.parametrize("n",[3,5,7,9,11,17,33,65,127])
def test_complement_pair_code_and_two_layers(n):
    rng = Random(347)
    e = alternating(n)
    code = matching_code(n)
    assert len({tuple((x>>i)&1 for x in code) for i in range(n)})==n
    for x in code:
        swaps = [i for i in range(0,n-1,2) if (x>>i)&1]
        assert image(permutation(n,swaps),e)==x
        for _ in range(35):
            mask = rng.getrandbits(n)
            g = rng.sample(range(n),n)
            flip,(a,b) = mask_edges(n,mask)
            assert mask==(((1<<n)-1)*flip ^ image(permutation(n,a),e) ^
                          image(permutation(n,b),e))
            assert two_sign(g,mask,x)==sign(g,mask,x)


@pytest.mark.parametrize("n",[3,5])
def test_two_calls_copy_each_column_and_erase_it(n):
    w = walsh(n)
    for g in permutations(range(n)):
        for column in matching_code(n):
            phase = np.array([two_sign(g,m,column) for m in range(1<<n)])
            unit = (w*phase) @ w
            expected = np.eye(1<<n)[:,np.arange(1<<n)^image(g,column)]
            np.testing.assert_allclose(unit,expected,atol=2e-14,rtol=0)


@pytest.mark.parametrize("b",range(2,12))
def test_one_cyclic_column_uses_only_a_cycle_on_the_right(b):
    code = shifts(b)
    n = (1<<b)-1
    assert all(x.bit_count()==1<<(b-1) for x in code)
    words = {sum(((x>>i)&1)<<j for j,x in enumerate(code)) for i in range(n)}
    assert words==set(range(1,1<<b))


@pytest.mark.parametrize("case",[
    Rectangles(1,1,1,1,2), Rectangles(2,2,2,2,2), Rectangles(1,1,1,1,3),
    Rectangles(2,1,1,0,2), Rectangles(2,2,1,1,2), Rectangles(2,2,1,1,2,1),
    Rectangles(2,1,2,1,1), Rectangles(3,2,1,0,1), Rectangles(3,2,2,1,2),
])
def test_parity_exterior_matches_actual_signed_crossing(case):
    u = split_rectangular(case)
    np.testing.assert_allclose(u,split_direct(case),atol=3e-13,rtol=0)
    np.testing.assert_allclose(u @ u,np.eye(len(u)),atol=3e-13,rtol=0)


@pytest.mark.parametrize("n",range(3,8))
def test_parity_moments_of_both_routing_witnesses(n):
    for w in [witness(n,cut=(n+1)//2),witness(n,width=1),witness(n,width=n//2)]:
        alpha,mean,variance = crossing_moments(w)
        vec,out = direct_moments(w)
        assert abs(out @ vec-mean)<1e-13
        assert abs(np.dot(out-alpha*vec,out-alpha*vec)-variance)<1e-13
        assert alpha<=.5+1e-14


@pytest.mark.parametrize("n",[15,18,31,48,65,128])
def test_local_changes_and_concentration(n):
    k = n//2
    w = witness(n,cut=k)
    assert query_change(w,(1<<k)-1)==0
    assert max(layer_change(w,i) for i in range(n-1))<=14/k**2
    for length in (1,2,3,n//4,n//2,n-1):
        w = witness(n,width=length)
        assert max(layer_change(w,i) for i in range(n-1))<=24/(length*n)
        assert max(query_change(w,(1<<i)-1) for i in range(n))<=10*length/n
        alpha,_,variance = crossing_moments(w)
        assert alpha<=.5+1e-14 and variance<20/(n*length)


@pytest.mark.parametrize("p,r",[(1,3),(2,2),(2,3),(3,3),(3,4),(4,4)])
def test_equal_rectangle_site_parity_selection_rule(p,r):
    case = Rectangles(r,r,r,r,p)
    u = split_rectangular(case)
    counts = np.array([sum(i%2 for i in x) for x in case.subsets()])
    matched = (p-counts) if (r+p-1)%2 else counts
    np.testing.assert_allclose(u[counts[:,None]!=matched[None,:]],0,rtol=0,atol=1e-13)
    np.testing.assert_allclose(u @ u,np.eye(len(u)),atol=2e-13,rtol=0)
