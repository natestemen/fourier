"""Direct Young checks of the phase commutator and the sparse packet recursion."""
from itertools import combinations, permutations
from math import sqrt
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from spin_phase import (  # noqa: E402
    action,corner_pairs,fperm,frame_gram,gamma,generators,gram,mask,sparse_frame,
    staircase,terminal_mask,
)
from streaming_induction import partitions,tableaux  # noqa: E402


@pytest.mark.parametrize("k",range(1,50))
def test_corner_gram_positive(k):
    assert min(np.linalg.eigvalsh(gram(k)))>=1/(2*k-1)-1e-14


@pytest.mark.parametrize("n",range(1,10))
def test_forced_domino_iff_nonstaircase(n):
    for p in partitions(n):
        shape = tuple(p)
        def domino(w):
            if len(w)<2:
                return False
            return w[-1]==w[-2] or w.count(w[-1])==w[:-1].count(w[-2])
        assert any(domino(w) for w in tableaux(shape))==(shape!=staircase(len(shape)))


@pytest.mark.parametrize("k",[2,3])
def test_staircase_car_and_young_covariance(k):
    c = generators(k)
    eye = np.eye(len(c[-1]))
    for i,x in enumerate(c):
        assert np.linalg.norm(x-x.T.conj())<1e-12
        for j,y in enumerate(c):
            assert np.linalg.norm(x@y+y@x-2*(i==j)*eye)<1e-12
    for i in range(len(c)-1):
        perm = list(range(len(c)))
        perm[i],perm[i+1] = perm[i+1],perm[i]
        s = action(k,perm)
        for j,x in enumerate(c):
            assert np.linalg.norm(s@x@s.T-c[perm[j]])<1e-12


@pytest.mark.parametrize("k",[2,3])
def test_all_mask_products_via_terminal_exchanges(k):
    n = sum(staircase(k))
    for l in range(n+1):
        for s in combinations(range(n),l):
            np.testing.assert_allclose(terminal_mask(k,s),mask(k,s),atol=2e-13,rtol=0)


@pytest.mark.parametrize("k",[2,3])
def test_alternating_phase_and_cubic_relation(k):
    n = sum(staircase(k))
    subset = range(1,n,2)
    a = mask(k,subset)
    eye = np.eye(len(a))
    for g in permutations(range(n)):
        r = action(k,g)
        b = r @ a @ r.T
        sign = (-1)**(len(subset)**2+sum(g[x] in subset for x in subset))
        np.testing.assert_allclose(a @ b @ a.T.conj() @ b.T.conj(),sign*eye,atol=1e-12,rtol=0)
        np.testing.assert_allclose(a @ r @ a @ r.T @ a.T.conj() @ r @ a.T.conj(),
                                   sign*r,atol=1e-12,rtol=0)


@pytest.mark.parametrize("k",[2,3,4,5,7,8,10,15,16,17,23,33])
def test_every_pair_covered_once(k):
    seen = [(s,s+1) for s in range(k-1)]
    for i,j,w in corner_pairs(k):
        for a in range(i,min(k,i+w)):
            for b in range(j,min(k,j+w)):
                assert 2*((a-i)+(j+w-1-b))/(2*(j+w-1-i)-1)<=2/3
                seen.append((a,b))
    assert sorted(seen)==list(combinations(range(k),2))


@pytest.mark.parametrize("k",[3,6,8,11,17,23])
def test_sparse_haar_factor(k):
    for d in (0,4,12):
        rows,ncol = sparse_frame(k,d)
        g = frame_gram(rows)
        np.testing.assert_allclose(np.diag(g),1.,atol=1e-13,rtol=0)
        assert np.max(gram(k)-g)<1e-13
        assert np.max(g-gram(k))<=3*(2/3)**(d+1)
        assert np.min(np.linalg.eigvalsh(g))>=1/(2*k-1)-1e-13
        assert ncol<=k*(1+k.bit_length())*8*(d+1)**2
        assert max(map(len,rows))<=3+8*(1+k.bit_length())**2*(d+1)**2


@pytest.mark.parametrize("n",range(1,6))
def test_packet_routing_conjugates_each_majorana(n):
    generators = gamma(2*n)[::2]
    for p in permutations(range(n)):
        m = fperm(p)
        for i,u in enumerate(generators):
            np.testing.assert_array_equal(m @ u @ m.T,generators[p[i]])


@pytest.mark.parametrize("shape",[(2,),(1,1),(2,2)])
def test_rectangular_bell_prefix_has_orthogonal_mask_images(shape):
    from spin_phase import mask_bell_gram
    g = mask_bell_gram(3,shape)
    np.testing.assert_allclose(g,np.eye(len(g)),atol=2e-13,rtol=0)


def test_nonrectangular_bell_prefix_can_lose_rank():
    from spin_phase import mask_bell_gram
    g = mask_bell_gram(3,(3,1))
    spectrum = np.linalg.eigvalsh(g)
    assert min(spectrum)<1e-10<max(spectrum)
    np.testing.assert_allclose(np.diag(g),1,atol=1e-13,rtol=0)


@pytest.mark.parametrize("k",range(1,9))
def test_shifted_complement_and_weight_ratio(k):
    from math import factorial
    from spin_phase import ratio_product,shifted_paths,spin_weight
    full = staircase(k)
    n = sum(full)
    for r in range(k+1):
        for beta in combinations(full,r):
            comp = tuple(c for c in full if c not in beta)
            m = sum(beta)
            assert shifted_paths(full,beta)==shifted_paths(comp)
            assert (shifted_paths(comp)*factorial(m)*factorial(n)
                    ==shifted_paths(full)*shifted_paths(beta)*factorial(n-m)
                       *ratio_product(k,beta))
            assert ratio_product(k,beta)==2**(m-r)*spin_weight(k,beta)


@pytest.mark.parametrize("s",[4,8,12,16,24,48,64,96])
def test_exponential_separation_on_inner_staircase(s):
    from math import log
    from spin_phase import spin_weight
    k = 2*s
    n = k*(k+1)//2
    short = staircase(s)
    long = tuple(range(2*s-1,0,-4))
    assert sum(short)==sum(long)
    gap = log(spin_weight(k,short))-log(spin_weight(k,long))
    lower = (sum(x**3 for x in long)-sum(x**3 for x in short))/(6*n)
    assert gap>=lower>=sum(short)**2/(5*n)


@pytest.mark.parametrize("s",[4,8,16,32,64,128,256,512,1024])
def test_absolute_staircase_eigenvalue_lower_bound(s):
    from math import lgamma,log
    n = s*(s+1)//2
    k = 2*s
    size = k*(k+1)//2
    log_r = sum((s-j)*log(size-j*(j+1)//2) for j in range(s))-lgamma(size+1)+lgamma(size-n+1)
    assert log_r>=(n-1)/12-1e-9
    log_pl = lgamma(n+1)-2*sum((s-j+1)*log(2*j-1) for j in range(1,s+1))
    # The asymptotic lower bound first becomes useful beyond small sizes.
    assert abs(log_pl-(2-log(8))*n)<2*s*log(s)
    if s>=128:
        assert log_r+log_pl>0.003*n


@pytest.mark.parametrize("n",[2,4,6,8])
def test_middle_clifford_layer_has_uniform_spin_partial_trace(n):
    from math import comb
    ops = gamma(n)
    eye = np.eye(len(ops[0]))
    partial = np.zeros_like(ops[0])
    for subset in combinations(range(n),n//2):
        c = eye
        for j in subset:
            c = c @ ops[j]
        partial += (c.T.conj() @ c)/len(eye)
    np.testing.assert_allclose(partial,eye*comb(n,n//2)/len(eye),atol=1e-12)


@pytest.mark.parametrize("n",[2,4,6,8,10])
def test_bell_encoder_and_quadratic_walsh_symbol(n):
    from spin_phase import blade,spin_bell,walsh_sign
    g = gamma(n)
    actual = spin_bell(n)
    d = 1<<(n//2)
    vals = []
    for s in range(1<<n):
        g_s = blade(g,s)
        np.testing.assert_allclose(actual[:,s],g_s.reshape(-1)/sqrt(d),atol=1e-15,rtol=0)
        vals.append((-1)**(s.bit_count()*(s.bit_count()-1)//2))
    # Real fast Walsh transform, to verify the sign and overall normalization.
    vals = np.array(vals)
    for i in range(n):
        z = vals.reshape(-1,2,1<<i)
        vals = np.stack((z[:,0]+z[:,1],z[:,0]-z[:,1]),axis=1).reshape(-1)
    np.testing.assert_array_equal(vals,d*np.array([walsh_sign(n,y) for y in range(1<<n)]))


@pytest.mark.parametrize("k,n",[(2,2),(3,2),(3,4)])
def test_joint_spectral_swap(k,n):
    from spin_phase import blade,swap_factor
    ops,explicit = generators(k)[:n],gamma(n)
    d = len(explicit[0])
    swap = swap_factor(k,n)
    literal = sum(np.kron(blade(ops,s),blade(explicit,s).T.conj()) for s in range(1<<n))/d
    np.testing.assert_allclose(swap,literal,atol=1e-12,rtol=0)
    np.testing.assert_allclose(swap @ swap,np.eye(len(swap)),atol=2e-12,rtol=0)
    for c,m in zip(ops,explicit,strict=True):
        np.testing.assert_allclose(swap @ np.kron(c,np.eye(d)) @ swap,
                                   np.kron(np.eye(len(c)),m),atol=2e-12,rtol=0)


@pytest.mark.parametrize("k,lam",[(2,(2,)),(2,(1,1)),(3,(2,2))])
@pytest.mark.parametrize("seed",[128,212])
def test_dual_spin_isometry_to_ordinary_exterior(k,lam,seed):
    from spin_phase import (complementary_actions,coupled_exterior,example_isometry,
                            signed_swap,spin_lifts,young_generator)
    n = sum(lam)
    e = example_isometry(k,lam,seed)
    result = coupled_exterior(k,lam,e)
    np.testing.assert_allclose(result.T.conj() @ result,np.eye(result.shape[1]),
                               atol=2e-12,rtol=0)
    target = complementary_actions(k,n)
    spin = spin_lifts(gamma(n))
    for i in range(n-1):
        u = young_generator(lam,i+1)
        np.testing.assert_allclose(target[i] @ e,e @ np.kron(u,spin[i].conj()),
                                   atol=2e-12,rtol=0)
        ordinary = np.kron(young_generator(staircase(k),i+1),np.eye(2**(k//2+n//2)))
        source = np.kron(u,signed_swap(n,i))
        np.testing.assert_allclose(ordinary @ result,result @ source,atol=3e-12,rtol=0)
