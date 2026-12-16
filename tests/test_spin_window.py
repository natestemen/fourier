from itertools import permutations
from pathlib import Path
from random import Random
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from spin_window import (  # noqa: E402
    fourier_basis, gather, prefix_kernel, prefix_route, quarters,
    restriction_test, terminal_route, transported_projector,
)
from young_routing import apply_schedule  # noqa: E402


@pytest.mark.parametrize("size",range(2,10))
def test_eight_turn_middle_swap_and_gather(size):
    b = 2**size
    n = b+7
    identity = tuple(range(n))
    q = b//4
    expected = identity[:n-3*q]+identity[n-2*q:n-q]+identity[n-3*q:n-2*q]+identity[n-q:]
    assert apply_schedule(identity,quarters(n,b)) == expected
    assert apply_schedule(identity,gather(n,b)) == identity[:7]+identity[7::2]+identity[8::2]


@pytest.mark.parametrize("n", [2,4,6,8,10,12,18,28,36,54,64,70,136,256,300])
def test_terminal_only_on_ambient_prefix(n):
    rng = Random(491+n)
    for length in {1,n//2,max(1,n//2-1)}:
        g = rng.sample(range(length),length)
        trace = prefix_route(n,g)
        assert all(t.enabled is not None or t.start+t.left+t.right == n for t in trace)
        assert all(t.left == t.right for t in trace)
        actual = apply_schedule(range(n),trace)
        assert tuple(np.argsort(actual)) == tuple(g)+tuple(range(length,n))
        assert sum(x.left+x.right for x in trace) <= 12*n*(n.bit_length()**2)


def test_all_suffix_permutations_through_four_and_fixed_query_layout():
    for b in (1,2,4):
        layout = None
        for g in permutations(range(b)):
            trace = terminal_route(b,g)
            schedule = tuple((x.start,x.left,x.right) for x in trace)
            layout = layout or schedule
            assert schedule == layout
            assert tuple(np.argsort(apply_schedule(range(b),trace))) == g


@pytest.mark.parametrize("n",range(1,10))
def test_shifted_schur_tail_formula(n):
    restriction_test(n)


@pytest.mark.parametrize("n",range(2,6))
def test_randomized_signed_prefix_pullbacks_are_central(n):
    labels = [x[0] for x in fourier_basis(n)]
    for j in range((n-1).bit_length()+1):
        gram = prefix_kernel(n,j)
        np.testing.assert_allclose(np.diag(gram),1)
        assert np.linalg.eigvalsh(gram).min() >= -1e-10
        for shape in set(labels):
            op = transported_projector(n,j,lambda x:x == shape)
            expected = np.array([op[labels.index(x),labels.index(x)] for x in labels])
            np.testing.assert_allclose(op,np.diag(expected),atol=2e-12,rtol=0)
            if j == (n-1).bit_length():
                np.testing.assert_allclose(expected,labels.count(shape)/len(labels),
                                           atol=1e-12,rtol=0)


def test_fixed_first_column_need_not_be_central():
    raw = transported_projector(4,1,lambda s: s == (4,),False)
    assert np.linalg.norm(raw-np.diag(np.diag(raw))) > 0.05


@pytest.mark.parametrize("n", [2,4])
def test_full_signed_readout_and_erasure_from_opaque_reciprocal_couplings(n):
    """All columns, every common shuffle and all signed bit registers."""
    from itertools import combinations
    from one_sided import balanced_code
    from phase_branches import controlled_wedge, signed_column
    from seed_both import reference
    from strip_lift import representation
    from streaming_induction import tableaux

    group = tuple(permutations(range(n)))
    codes = balanced_code(n)
    subs = tuple(combinations(range(n),n//2))
    size, count = len(group), len(subs)
    action = controlled_wedge(n)
    f = reference(n)
    labels = fourier_basis(n)
    identity = f[:,0]
    # Check the controlled eraser independently on every g by a tableau action.
    for j,g in enumerate(group):
        col = np.zeros(size,dtype=complex)
        for shape in {s for s,_,_ in labels}:
            rho = representation(shape,tuple(i+1 for i in g))
            for right in tableaux(shape):
                ids = [labels.index((shape,p,right)) for p in tableaux(shape)]
                col[ids] = rho @ identity[ids]
        np.testing.assert_allclose(col,f[:,j],atol=2e-13,rtol=0)
    # Each input column is a hidden basis state. Compare the entire output,
    # including all wrong code words and all phases before final decoding.
    for r in group:
        state = f.astype(complex)
        for a in codes:
            subset, sign = signed_column(r,a)
            c = action[:,subs.index(subset)::count].reshape(size,count,size)
            state = sign*np.einsum('uxv,v...->ux...',c,state,optimize=True)
        expected = np.zeros_like(state)
        for j,g in enumerate(group):
            gr = tuple(g[x] for x in r)
            index = [signed_column(gr,a) for a in reversed(codes)]
            digits = tuple(subs.index(x) for x,_ in index)
            phase = np.prod([s for _,s in index])
            expected[(slice(None),*digits,j)] = phase*f[:,j]
        np.testing.assert_allclose(state,expected,atol=2e-12,rtol=0)


@pytest.mark.parametrize("shape", [(2,1), (2,2), (3,1), (3,2), (2,2,1)])
def test_balanced_bell_mask_pulls_back_to_central_probabilities(shape):
    from spin_window import masked_transform, dim
    n = sum(shape)
    v = masked_transform(shape)
    labels = [x[0] for x in fourier_basis(n)]
    gram = np.zeros((len(labels),)*2,dtype=complex)
    for tau in set(labels):
        a = v[np.array([s == tau for s in labels])].reshape(-1,len(labels))
        p = a.conj().T @ a
        gram += p
        probs = [p[labels.index(s),labels.index(s)] for s in labels]
        np.testing.assert_allclose(p,np.diag(probs),atol=2e-13,rtol=0)
        # The uniform permutation input goes to the mask shape with certainty.
        assert abs(probs[labels.index((n,))] - (tau == shape)) < 1e-12
        assert abs(np.trace(p) - dim(tau)**2) < 1e-12
    np.testing.assert_allclose(gram,np.eye(len(labels)),atol=2e-13,rtol=0)


def test_exceptional_input_only_hits_exceptional_staircase_channels():
    """Nontrivial threshold at S5 -> S6, including both standard shapes."""
    from spin_window import dim, masked_transform, pad_indices, staircase_projection
    from streaming_induction import tableaux
    sigma, stair = (3,2), (3,2,1)
    v = masked_transform(sigma)
    labels = fourier_basis(5)
    exceptional = np.array([max(s[0],len(s)) >= 4 for s,_,_ in labels])
    small = staircase_projection(stair,4)
    np.testing.assert_allclose(small @ small,small,atol=1e-12,rtol=0)
    assert 1 < np.trace(small) < len(small)-1
    mass = np.zeros(exceptional.sum())
    for tau in [(3,2),(2,2,1),(3,1,1)]:
        # Fix the right tableau as a spectator, keeping every active component.
        idx = [labels.index((tau,p,q)) for p in tableaux(tau) for q in tableaux(tau)]
        x = v[idx][:,:,:,exceptional].reshape(dim(tau),dim(tau),dim(sigma),
                                               dim(sigma),-1).transpose(0,2,1,3,4)
        mass += (np.abs(x)**2).sum(axis=(0,1,2,3))
        pads = [i*dim(stair)+j for i in pad_indices(tau,stair)
                for j in pad_indices(sigma,stair)]
        np.testing.assert_allclose(small[:,pads] @ x.reshape(len(pads),-1),
                                   0,atol=1e-12,rtol=0)
    assert np.all(mass > 0.1)
    assert np.min(mass) < 0.99  # The small example genuinely truncates.


def test_paired_bottom_staircase_retains_both_arbitrary_square_inputs():
    """Verify the padded subspace and its two diagonal actions without a CG."""
    from streaming_induction import tableaux, young_generator
    square, bottom, stair = (2,2), (2,1), (4,3,2,1)
    ids = [tableaux(stair).index(x + (1,1,2) + tuple(i+2 for i in y))
           for x in tableaux(square) for y in tableaux(bottom)]
    # Pair only the last two-dimensional factor of each padded tableau.
    pad = np.zeros((16,4))
    for x,y in np.ndindex(2,2):
        for j in range(2):
            pad[(2*x+j)*4+(2*y+j),2*x+y] = 1/np.sqrt(2)
    np.testing.assert_allclose(pad.T @ pad,np.eye(4),atol=1e-14)
    for i in [1,2,3,8,9]:
        action = young_generator(stair,i)
        local = action[np.ix_(ids,ids)]
        np.testing.assert_allclose(local.T @ local,np.eye(4),atol=1e-14)
        small = young_generator(square,i) if i <= 3 else np.eye(2)
        np.testing.assert_allclose(np.kron(local,local) @ pad,
                                   pad @ np.kron(small,small),atol=1e-14)
