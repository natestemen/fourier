"""Check the rectangular ancestor, Gram formula, normalization and equalization."""
from fractions import Fraction
from itertools import product
from math import prod
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from box_channels import margin, outputs  # noqa: E402
from box_decoder import equalized, gram, gt_count, labels, scale2, young_gram  # noqa: E402
from crossed_rectangles import hook_density, weyl_dimension  # noqa: E402


@pytest.mark.parametrize("p,r",[(1,4),(2,1),(3,1),(4,1),(2,2)])
def test_specht_gram(p,r):
    for t,_ in outputs(p,r):
        g = gram(p,r,t)
        np.testing.assert_allclose(g,young_gram(p,r,t),rtol=0,atol=2e-13)
        nu,_ = labels(p,r,t)
        assert scale2(p,r,t) == (hook_density(t)/hook_density(nu)
            * (hook_density((r,)*p)/hook_density(margin(p,r)))**2)


@pytest.mark.parametrize("p,r",[(1,7),(2,25),(4,5),(5,4),(7,2),(10,1)])
def test_all_copy_gram_bounds_and_ancestor_shapes(p,r):
    for t,n in outputs(p,r):
        nu,order = labels(p,r,t)
        z = nu+(0,)*(2*p-len(nu))
        assert all(x+y==2*r for x,y in zip(z,z[::-1],strict=True))
        assert len(order)==n
        for a,b in order:
            y = list(z)
            for i in [a,b]:
                y[i] += 1
                assert not i or y[i-1]>=y[i]
            assert tuple(filter(bool,y)) == t
        g = gram(p,r,t)
        f = scale2(p,r,t)
        assert f >= Fraction(1,36*p**4)
        assert np.max(abs(g-g.T))<1e-14
        w = np.linalg.eigvalsh(g)
        assert w.min() >= 1/6-1e-14
        assert w.max() <= 1+1e-14 and w.max()*float(f) <= 1+1e-14


def test_equalization_and_worst_case_cap():
    for p,r in [(1,2),(2,1),(3,3),(5,2)]:
        for t,n in outputs(p,r):
            good,atten,k = equalized(p,r,t,cap=7)
            assert np.linalg.norm(atten,2) <= 1
            angle = np.pi/(4*k+2)
            np.testing.assert_allclose(good,np.eye(n)*np.sin(angle),atol=1e-17)
            # Exact scalar-amplitude amplification with the same phase on both copies.
            np.testing.assert_allclose(np.sin((2*k+1)*np.arcsin(np.linalg.svd(
                good,compute_uv=False))),1,atol=1e-14)


@pytest.mark.parametrize("top",[(8,), (5,2,0), (7,5,5,3), (9,7,6,6,3), (6,6,3,2,0)])
def test_gt_interval_masses(top):
    n = len(top)-1
    intervals = [(top[i+1]+n-i-1,top[i]+n-i-1) for i in range(n)]
    assert gt_count(intervals) == weyl_dimension(top,len(top))
    for i,(lo,hi) in enumerate(intervals):
        small = intervals.copy()
        small[i] = lo,(lo+hi)//2
        exact = sum(weyl_dimension(tuple(x-n+j+1 for j,x in enumerate(xs)),n)
                    for xs in product(*(range(a,b+1) for a,b in small)))
        assert gt_count(small)==exact


def test_long_rows_no_table():
    n = 20
    top = tuple(2**(70-j) for j in range(n+1))
    intervals = [(top[i+1]+n-i-1,top[i]+n-i-1) for i in range(n)]
    expected = prod(Fraction(top[i]-top[j]+j-i,j-i)
                    for i in range(n+1) for j in range(i+1,n+1))
    assert gt_count(intervals) == expected


@pytest.mark.parametrize("p,r",[(2,1),(3,1),(2,2)])
def test_physical_cg_gram_via_words(p,r):
    """No subductions. Apply permutation sums to two actual determinant tensors."""
    from itertools import permutations
    from math import sqrt
    from crossed_rectangles import Rectangles

    # Use a compressed weight space of words in 2p symbols, with the appended
    # letters 0 and p already included. Position permutations preserve it.
    n = 2*p*r
    counts = [r+int(a in (0,p)) for a in range(2*p)]

    def words(prefix):
        if len(prefix)==n+2:
            yield prefix
        for a,v in enumerate(counts):
            if v:
                counts[a] -= 1
                yield from words(prefix+(a,))
                counts[a] += 1

    basis = np.array(list(words(())),dtype=np.int64)
    factors = (2*p)**np.arange(n+1,-1,-1)
    keys = basis @ factors

    def swap(i,j):
        return np.searchsorted(keys,keys+(basis[:,j]-basis[:,i])*(factors[i]-factors[j]))

    letter_x = [swap(i,n) for i in range(n)]
    letter_y = [swap(i,n+1) for i in range(n+1)]
    central = [swap(i,j) for j in range(n) for i in range(j)]
    seed = np.zeros(len(keys))
    for pieces in product(permutations(range(p)),repeat=2*r):
        sign = (-1)**sum(a>b for w in pieces for j,a in enumerate(w) for b in w[j+1:])
        word = tuple(a+p*int(i>=r) for i,w in enumerate(pieces) for a in w)+(0,p)
        seed[np.searchsorted(keys,word @ factors)] = sign

    def project(v,ops,spectrum,x):
        for y in spectrum:
            if x!=y:
                v = (sum(v[perm] for perm in ops)-y*v)/(x-y)
        return v

    def add(part,i):
        v = list(part)+[0]
        v[i] += 1
        return tuple(filter(bool,v))

    def take(v,z,i,ops):
        spec = [a-j for j,a in enumerate(z+(0,)) if not j or z[j-1]>a]
        c = (z+(0,))[i]-i
        return project(v,ops,spec,c),c

    rect = Rectangles(r,r,r,r,p)
    eigen = {z:sum(x*(x-1-2*i)//2 for i,x in enumerate(z))
             for z in (rect.outgoing(k) for k in rect.subsets())}
    # Only used where the central sum separates the rectangle products.
    assert len(set(eigen.values()))==len(eigen)
    for t,k in outputs(p,r):
        nu,order = labels(p,r,t)
        v = project(seed,central,eigen.values(),eigen[nu])
        v /= np.linalg.norm(v)
        paths = []
        for i,j in order:
            u,c = take(v,nu,i,letter_x)
            w,d = take(u,add(nu,i),j,letter_y)
            paths.append(w)
        actual = np.diag([np.sum(w*w) for w in paths])
        if k==2:
            actual[0,1] = actual[1,0] = np.sum(paths[0]*paths[1][letter_y[-1]])/sqrt(1-1/(c-d)**2)
        np.testing.assert_allclose(actual,float(scale2(p,r,t))*gram(p,r,t),atol=2e-11,rtol=0.)
