"""All-shape regular spin embeddings and packet estimates."""
from itertools import permutations
from math import exp, factorial
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from spin_padding import (  # noqa: E402
    arm_span, full_regular, intersection, mixed_regular, random_walk, regular_leaf,
    signed_preimage, transfer, translated_projective, walk_bound,
)
from spin_phase import gamma, signed_swap, spin_bell, spin_lifts  # noqa: E402
from seed_both import reference  # noqa: E402
from streaming_induction import fourier_basis, partitions, tableaux, young_generator  # noqa: E402


@pytest.mark.parametrize("n",range(2,18))
def test_ordinary_hook_fit(n):
    for shape in map(tuple,partitions(n)):
        assert max(intersection(shape,r) for r in range(n)) == arm_span(shape)
        for r in range(n):
            h = (n-r,)+(1,)*r
            assert intersection(shape,r) == sum(map(min,shape,h))


@pytest.mark.parametrize("n",[2,4])
def test_point_leaf_without_fourier_transform(n):
    for j in range(n):
        u = regular_leaf(n,j)
        for g,col in zip(permutations(range(n)),reference(n).T,strict=True):
            spin = gamma(n)[g.index(j)]
            inputs = np.kron(col[:,None],np.eye(len(spin)))
            np.testing.assert_allclose(u @ inputs,inputs @ spin,atol=1e-13,rtol=0)


@pytest.mark.parametrize("n",[2,4,6])
def test_three_selector_writing_and_erasing_every_mask(n):
    group = tuple(permutations(range(n)))
    for g in group[::max(1,len(group)//24)]:
        np.testing.assert_allclose(transfer(g),spin_bell(n) @ signed_preimage(g),
                                   atol=1e-13,rtol=0)


@pytest.mark.parametrize("n",[2,4])
def test_complementary_projective_action_all_shapes(n):
    for lam in map(tuple,partitions(n)):
        e = mixed_regular(lam)
        flat = e.reshape(-1,e.shape[-1]*e.shape[-2])
        np.testing.assert_allclose(flat.conj().T @ flat,np.eye(flat.shape[1]),
                                   atol=1e-13,rtol=0)
        for j,spin in enumerate(spin_lifts(gamma(n))):
            raw = np.kron(young_generator(lam,j+1),spin.conj())
            expected = flat @ raw
            got = translated_projective(lam,j).reshape(flat.shape)
            np.testing.assert_allclose(got,expected,atol=1e-13,rtol=0)


@pytest.mark.parametrize("n",[2,4])
def test_direct_exterior_coupling_all_shapes(n):
    basis = fourier_basis(n)
    for lam in map(tuple,partitions(n)):
        data = full_regular(lam).reshape(factorial(n),1<<n,-1)
        flat = data.reshape(-1,data.shape[-1])
        np.testing.assert_allclose(flat.conj().T @ flat,np.eye(flat.shape[1]),
                                   atol=1e-13,rtol=0)
        for j in range(n-1):
            raw = np.kron(young_generator(lam,j+1),signed_swap(n,j))
            for mu in map(tuple,partitions(n)):
                for right in tableaux(mu):
                    ids = [a for a,(s,p,q) in enumerate(basis) if s==mu and q==right]
                    block = data[ids]
                    target = np.einsum("ij,jab->iab",young_generator(mu,j+1),block)
                    np.testing.assert_allclose(block @ raw,target,atol=1e-13,rtol=0)


@pytest.mark.parametrize("n",range(2,11))
def test_hypercube_rank_bound(n):
    for t in (1,2,3,n,3*n):
        walks = random_walk(n,t)
        assert sum(walks)==n**t
        assert (1<<n)*max(walks)<=walk_bound(n,t)
        assert walk_bound(n,t)/n**t <= 2*(1+exp(-2*t/n))**n+1e-13


@pytest.mark.parametrize("n",[2,4,6,8])
def test_fixed_clifford_column_read_and_cleanup(n):
    from spin_padding import decode_clifford
    rng = np.random.default_rng(499+n)
    for _ in range(12):
        g = tuple(rng.permutation(n))
        decoded, sign = decode_clifford(g)
        assert decoded == g and abs(sign-1) < 1e-13


@pytest.mark.parametrize("n",range(6,32,2))
def test_relative_words_recover_anchor_and_whole_permutation(n):
    from spin_padding import even_split, relative_decode
    rng = np.random.default_rng(313+n)
    for _ in range(52):
        g = tuple(rng.permutation(n))
        assert relative_decode(g) == g
        z = rng.integers(2,size=n-1).tolist()
        mask = [sum(z)%2]+z
        a,b = even_split(mask)
        assert [i^j for i,j in zip(a,b,strict=True)] == mask


@pytest.mark.parametrize("n",[2,4,6,8])
def test_selected_conjugate_by_one_known_blade(n):
    from spin_phase import blade
    w = gamma(n)
    even = sum(1<<i for i in range(1,n,2))
    conjugator = blade(w,even^((even.bit_count()%2)*((1<<n)-1)))
    for op in w:
        np.testing.assert_allclose(conjugator @ op @ conjugator.conj().T,op.conj(),
                                   atol=2e-13,rtol=0)


@pytest.mark.parametrize("n",[2,4,6])
def test_information_witness_in_an_arbitrary_redundant_body_encoding(n):
    from spin_phase import blade
    rng = np.random.default_rng(527+n)
    d = 1<<(n//2)
    axes = gamma(n)
    encoded = rng.normal(size=(2*d,d))+1j*rng.normal(size=(2*d,d))
    v = np.linalg.qr(encoded)[0]
    for i,op in enumerate(axes):
        for p in range(1,2+n//2):
            r = 1<<p
            local = rng.normal(size=(r,r))+1j*rng.normal(size=(r,r))
            k = np.linalg.qr(local)[0]
            packet = np.kron(k,np.eye(2*d//r))
            herm = (packet+packet.conj().T)/2
            u = np.trace(v.conj().T @ herm @ v @ op).real/d
            for mask in range(1<<n):
                state = v @ blade(axes,mask)/np.sqrt(d)
                bit = (mask.bit_count()+(mask>>i&1))%2
                measured = np.vdot(state,herm @ state @ op)
                np.testing.assert_allclose(measured,(-1)**bit*u,atol=1e-13,rtol=0)


@pytest.mark.parametrize("n",[2,4,6,8])
def test_two_blades_and_one_leaf_all_mask_signs(n):
    from spin_padding import even_split
    from spin_phase import blade
    rng = np.random.default_rng(893+n)
    ops = gamma(n)[rng.permutation(n)]
    for mask in range(1<<n):
        odd = mask.bit_count()%2
        bits = mask^(odd<<(n-1))
        x,y = even_split([(bits>>j)&1 for j in range(n)])
        sign = (-1)**sum(sum(y[:j])*a for j,a in enumerate(x))
        u,v = [sum(bit<<j for j,bit in enumerate(word)) for word in (x,y)]
        circuit = sign*blade(ops,u) @ blade(ops,v)
        if odd:
            circuit = circuit @ ops[-1]
        np.testing.assert_allclose(circuit,blade(ops,mask),atol=1e-13,rtol=0)
