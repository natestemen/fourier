"""Single fixed double-coset phase, coherent mask recovery and exact cleanup."""
from itertools import permutations
from pathlib import Path
from random import Random
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
import mask_phase as mp  # noqa: E402
from one_sided import decode  # noqa: E402
from seed_both import reference  # noqa: E402
from streaming_induction import fourier_basis  # noqa: E402


@pytest.mark.parametrize("n",[2,3,5,6,7,9,11,15,62,63,127])
def test_fixed_nine_call_schedule(n):
    rng = Random(n)
    for _ in range(100):
        g = tuple(rng.sample(range(n),n))
        a,b = rng.getrandbits(n),rng.getrandbits(n)
        for subset in (a,b):
            layers,flip = mp.layers(n,subset)
            term = 0
            for edges in layers:
                if edges is None:
                    continue
                assert all(j-i>=2 for i,j in zip(edges,edges[1:]))
                term ^= mp.image(mp.permutation(n,edges),mp.alternating(n))
            assert term == subset ^ (flip*((1<<n)-1))
        assert mp.nine_sign(g,a,b) == mp.sign(g,a,b)


@pytest.mark.parametrize("n",[2,3])
def test_actual_young_conjugations(n):
    f = reference(n)
    gs = tuple(permutations(range(n)))
    for a in range(2**n):
        for b in range(2**n):
            d = mp.synthesized_matrix(n,a,b)
            np.testing.assert_allclose(d @ f,f*[mp.sign(g,a,b) for g in gs],
                                       atol=2e-14,rtol=0)


@pytest.mark.parametrize("n",[3,4,5])
def test_both_walsh_queries(n):
    eye = np.eye(2**n)
    for g in permutations(range(n)):
        inv,forward = mp.bv_masks(g,exact_oracle=n!=3)
        perm = [mp.image(g,a) for a in range(2**n)]
        np.testing.assert_allclose(forward,eye[:,perm],atol=1e-14,rtol=0)
        np.testing.assert_allclose(inv,eye[perm],atol=1e-14,rtol=0)
        np.testing.assert_allclose(forward @ inv,eye,atol=1e-14,rtol=0)


@pytest.mark.parametrize("n,size",[(2,3),(3,3),(3,4),(4,4),(5,5)])
def test_common_hidden_register_and_restriction(n,size):
    data = mp.one_sided(n,size)
    np.testing.assert_allclose(decode(n,data),reference(n),atol=2e-13,rtol=0)


@pytest.mark.parametrize("n",[4,5,6])
def test_hook_doubling_of_actual_phase(n):
    index = fourier_basis(n)
    for a,b in [(0,1),(1,0),(1,1)]:
        source = [i for i,(s,_,_) in enumerate(index) if len(s)<=a or s[a]<=b]
        forbidden = [i for i,(s,_,_) in enumerate(index) if len(s)>2*a and s[2*a]>2*b]
        block = mp.fixed_matrix(n)[np.ix_(forbidden,source)]
        np.testing.assert_allclose(block,0.,atol=2e-13,rtol=0)


@pytest.mark.parametrize("n",[2,3,4,5,6,7])
def test_restricted_order_sign(n):
    e = mp.alternating(n)
    odd = ((1 << n)-1) ^ e
    for g in permutations(range(n)):
        total = mp.shuffle_sign(g,(1 << n)-1)
        left = mp.shuffle_sign(g,e)
        right = mp.shuffle_sign(g,odd)
        assert mp.sign(g,e,e) == (-1)**(n//2)*total*left*right
        if n%2==0:
            r_g = tuple(x^1 for x in g)
            assert right == mp.shuffle_sign(r_g,e)


@pytest.mark.parametrize("n",[2,4,6])
def test_dummy_eigenstate(n):
    group = tuple(permutations(range(n)))
    x = np.array([mp.image(g,mp.alternating(n)) == (1 << (n//2))-1
                  for g in group],dtype=float)
    state = reference(n) @ (x / np.linalg.norm(x))
    forbidden = [i for i,(s,_,_) in enumerate(fourier_basis(n)) if len(s)>2]
    np.testing.assert_allclose(state[forbidden],0.,atol=1e-13,rtol=0)
    np.testing.assert_allclose(mp.fixed_matrix(n) @ state,(-1)**(n//4)*state,
                               atol=1e-13,rtol=0)


@pytest.mark.parametrize("n",[2,3,4,5,6])
def test_unrestricted_point_projector_and_degree(n):
    from fourier_extension import extension
    w = extension(n-1,n)
    cols = [i for i,g in enumerate(permutations(range(n))) if g[-1]==n-1]
    emb = reference(n)[:,cols]
    proj = w @ w.T
    np.testing.assert_allclose(proj,emb @ emb.T.conj(),atol=1e-13,rtol=0)
    shapes = [s for s,_,_ in fourier_basis(n)]
    row = np.array([s[0] for s in shapes])
    np.testing.assert_allclose(proj[abs(row[:,None]-row[None,:])>1],0.,
                               atol=1e-13,rtol=0)


@pytest.mark.parametrize("n",[2,3,4,5,6])
def test_unrestricted_second_row_moment(n):
    law = mp.mask_spectrum(n)
    k = n//2
    assert sum(law.values()) == pytest.approx(1.)
    assert sum(p for s,p in law.items() if len(s)>2) < 1e-24
    mean = sum((n-s[0])*(1+s[0])*p for s,p in law.items())
    assert mean == pytest.approx(4*k*k*(n-k)**2/(n*(n-1)))
    assert sum((k-n+s[0])**2*p for s,p in law.items()) <= n/4 + 1e-12


@pytest.mark.parametrize("n",[3,4,5])
def test_suffix_reflection_commutators(n):
    for m in range(n+1):
        drift,comm = mp.query_drift(m,n)
        assert drift <= np.sqrt(6) + 1e-13
        assert comm <= 2*drift + 1e-13


@pytest.mark.parametrize("n",[8,15,20,28])
def test_high_first_row_tail(n):
    import plancherel_path as path
    for m in range(n-n//4,n):
        for s in path.shapes(m):
            if s[0] < n-n//4:
                continue
            second = s[1] if len(s)>1 else 0
            q = path.growth(s)[s[0]]
            assert q*(s[0]-second+1) <= 1
            assert q*n <= 2


@pytest.mark.parametrize("n",[3,4,5,6])
def test_signed_transpose_and_restricted_sign_support(n):
    def transpose(tab):
        return tuple(tab[:i+1].count(row) for i,row in enumerate(tab))

    def reading_sign(tab):
        return (-1)**sum(x>y for i,x in enumerate(tab) for y in tab[i+1:])

    group = tuple(permutations(range(n)))
    labels = fourier_basis(n)
    indexed = {(p,q):i for i,(_,p,q) in enumerate(labels)}
    f = reference(n)
    target = f*[mp.shuffle_sign(g,(1<<n)-1) for g in group]
    for i,(_,p,q) in enumerate(labels):
        row = indexed[transpose(p),transpose(q)]
        np.testing.assert_allclose(target[row],reading_sign(p)*reading_sign(q)*f[i],
                                   atol=1e-13,rtol=0)
    phase = [mp.shuffle_sign(g,mp.alternating(n)) for g in group]
    restricted = (f*phase) @ f.T.conj()
    for a,b in [(1,0),(0,1),(1,1),(2,0)]:
        source = [i for i,(s,_,_) in enumerate(labels) if len(s)<=a or s[a]<=b]
        out = [i for i,(s,_,_) in enumerate(labels) if len(s)>a+b and s[a+b]>a+b]
        np.testing.assert_allclose(restricted[np.ix_(out,source)],0.,atol=1e-13,rtol=0)


@pytest.mark.parametrize("n",[2,3,4,5])
def test_mixed_input_correlation(n):
    for actual,expected in mp.mixed_character_checks(n):
        assert actual == pytest.approx(expected,abs=1e-13)


@pytest.mark.parametrize("n",[8,12,15,18,25])
def test_wide_row_residues(n):
    from fractions import Fraction
    from math import prod
    import plancherel_path as path
    for s in path.shapes(n):
        growth = path.growth(s)
        x = [w+len(s)-i-1 for i,w in enumerate(s)]
        for c in range(1,s[0]+1):
            wide = [u for u,w in zip(x,s,strict=True) if 2*w>=c]
            residue_sum = sum(prod(1+Fraction(1,u-v) for v in wide if v!=u)
                              for u in wide)
            assert residue_sum == len(wide)
            prob = sum(growth.get(w-i,0) for i,w in enumerate(s) if w>=c)
            assert prob*c*c <= 4*n
