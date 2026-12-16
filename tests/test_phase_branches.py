from itertools import combinations, permutations
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.linalg import block_diag

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from phase_branches import (  # noqa: E402
    adjacent_modes, bend, controlled_wedge, exterior_basis, hook, opaque_wedge_frame,
    parity, regular_bell, standard_modes, transpose_hook, wedge,
)
from fourier_extension import extension  # noqa: E402
from mask_phase import fixed_matrix  # noqa: E402
from seed_both import reference  # noqa: E402
from streaming_induction import partitions, tableaux, young_generator  # noqa: E402


@pytest.mark.parametrize("n",range(2,10))
def test_adjacent_exterior_network_and_young_signs(n):
    np.testing.assert_allclose(standard_modes(n),adjacent_modes(n),atol=1e-14,rtol=0)
    k = n//2
    u,_ = exterior_basis(n,k)
    np.testing.assert_allclose(u @ u.T,np.eye(len(u)),atol=2e-14,rtol=0)
    for i in range(1,n):
        g = list(range(n))
        g[i-1],g[i] = g[i],g[i-1]
        a = block_diag(*[young_generator(hook(n,r),i) for r in (k-1,k)])
        np.testing.assert_allclose(a @ u,u @ wedge(g,k),atol=2e-14,rtol=0)


@pytest.mark.parametrize("n",range(2,9,2))
def test_output_sign_twist_for_all_shapes(n):
    for lam in map(tuple,partitions(n)):
        other,s = transpose_hook(lam)
        for i in range(1,n):
            np.testing.assert_allclose(s @ young_generator(lam,i),-young_generator(other,i) @ s,
                                       atol=2e-14,rtol=0)


@pytest.mark.parametrize("shape",[(2,),(1,1),(2,1,1),(2,2),(3,1),(3,2,1),(4,2)])
def test_padded_and_independent_complex_copy_gauges(shape):
    n = sum(shape)
    d = len(tableaux(shape))
    all_ops = opaque_wedge_frame(shape,10)
    flat = np.vstack([u.reshape(-1,d*u.shape[-1]) for u in all_ops.values()])
    np.testing.assert_allclose(flat.conj().T @ flat,np.eye(flat.shape[1]),atol=4e-12,rtol=0)
    for mu,x in all_ops.items():
        y = opaque_wedge_frame(mu,21)[shape]
        pair,gauge = bend(x,y)
        expected = np.einsum('pq,ba->qpba',np.eye(d)/np.sqrt(d),gauge)
        np.testing.assert_allclose(pair,expected,atol=3e-12,rtol=0)
        first_range = x[0].reshape(x.shape[1],-1)
        second_range = y[0].reshape(y.shape[1],-1)
        np.testing.assert_allclose(gauge.conj().T @ gauge,first_range @ first_range.conj().T,
                                   atol=4e-12,rtol=0)
        np.testing.assert_allclose(gauge @ gauge.conj().T,second_range @ second_range.conj().T,
                                   atol=4e-12,rtol=0)
        if shape==(3,2,1) and mu==shape:
            assert np.linalg.matrix_rank(gauge,tol=1e-9)>1


@pytest.mark.parametrize("n",[2,4])
def test_full_controlled_exterior_action_and_identity_cleanup(n):
    u = controlled_wedge(n)
    f = reference(n)
    d = len(tuple(combinations(range(n),n//2)))
    product = np.kron(f,np.eye(d))
    expected = block_diag(*[wedge(g,n//2) for g in permutations(range(n))])
    np.testing.assert_allclose(u @ product,product @ expected,atol=2e-12,rtol=0)
    np.testing.assert_allclose(parity(n),fixed_matrix(n),atol=2e-12,rtol=0)
    # The odd input uses the fixed point n. It belongs to both masks.
    w = extension(n-1,n)
    np.testing.assert_allclose(-w.T @ parity(n) @ w,fixed_matrix(n-1),atol=2e-12,rtol=0)


@pytest.mark.parametrize("n",range(2,6))
def test_opaque_regular_bell_seed(n):
    for shape in map(tuple,partitions(n)):
        observed,expected = regular_bell(shape)
        np.testing.assert_allclose(observed,expected,atol=2e-12,rtol=0)


@pytest.mark.parametrize("n", [2, 4])
def test_one_signed_wedge_per_bit_with_independent_copy_gauges(n):
    from one_sided import decode
    from phase_branches import hook_orbit
    blocks = hook_orbit(n)
    np.testing.assert_allclose(decode(n, blocks), reference(n), atol=5e-12, rtol=0)


@pytest.mark.parametrize("n", range(2, 9))
def test_signed_code_orbit_cocycle_and_unique_decoding(n):
    from one_sided import balanced_code
    from phase_branches import signed_column
    codes = balanced_code(n)
    point = {tuple(i in col for col in codes): i for i in range(n)}
    rng = np.random.default_rng(151+n)
    for _ in range(30):
        g, h = tuple(rng.permutation(n)), tuple(rng.permutation(n))
        hg = tuple(h[i] for i in g)
        words = []
        for col in codes:
            subset, a = signed_column(g, col)
            target, b = signed_column(h, subset)
            assert (target, a*b) == signed_column(hg, col)
            words.append(subset)
        decoded = [point[tuple(i in col for col in words)] for i in range(n)]
        assert decoded == list(np.argsort(g))


def test_decode_odd_subgroup_from_full_signed_extractor():
    from one_sided import decode
    from phase_branches import hook_orbit
    from streaming_induction import shape_of_word
    n = 3
    cols = [i for i,g in enumerate(permutations(range(n+1))) if g[n] == n]
    restricted = {}
    for shape, block in hook_orbit(n+1).items():
        words = tableaux(shape)
        for last in {w[-1] for w in words}:
            indices = [i for i,w in enumerate(words) if w[-1] == last]
            old = shape_of_word(words[indices[0]][:-1])
            indices.sort(key=lambda i: tableaux(old).index(words[i][:-1]))
            restricted.setdefault(old, []).append(block[indices][:,:,cols])
    blocks = {s: np.concatenate(v,axis=1) for s,v in restricted.items()}
    np.testing.assert_allclose(decode(n,blocks), reference(n), atol=5e-12, rtol=0)
