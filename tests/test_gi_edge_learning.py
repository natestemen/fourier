"""Finite checks of score-space positivity, not a polynomial HSP solver."""

from fractions import Fraction
from itertools import permutations, product
from math import comb, factorial

import numpy as np
import pytest


def mul(a, b):
    return tuple(a[x] for x in b)


def inv(a):
    return tuple(a.index(x) for x in range(len(a)))


def wreath(g, h):
    a, b, c = g
    u, v, f = h
    return mul(a, v if c else u), mul(b, u if c else v), c ^ f


def wreath_inv(g):
    a, b, c = g
    return (inv(b), inv(a), c) if c else (inv(a), inv(b), c)


def h(s):
    return s, inv(s), 1


@pytest.mark.parametrize("m,t", [(2, 1), (3, 3), (4, 2)])
def test_joint_lcu_normalization_and_edge_bias(m, t):
    # Exact group-algebra coefficients of the zero-ancilla block: distinct
    # nonempty (mask, matching) give distinct regular operators, orthogonal
    # under the normalized trace. The empty-mask identity cancels.
    ps = list(permutations(range(m)))
    n, masks = len(ps), 2**t-1
    target = (0, 0)
    i,j = target
    scale = Fraction(2*masks*(m-1),m*m)
    coeff = {}
    for mask in range(1, masks+1):
        for positive in (True, False):
            subset = [s for s in ps if (s[i]==j) == positive]
            for s in subset:
                key = tuple(h(s) if mask & (1<<r) else None for r in range(t))
                coeff[key] = Fraction(1 if positive else -1, 2*masks*len(subset))
                weight = Fraction(m*int(s[i]==j)-1, m*n)
                assert scale*coeff[key] == weight
    assert len(coeff) == n*masks and sum(coeff.values()) == 0
    gram = sum((scale*x)**2 for x in coeff.values())
    # Effective effect = (I + m K/[2(m-1)scale])/m².
    assert gram*m/(2*(m-1)*scale) == Fraction(m,4*(m-1)*n)


def act(g, point):
    """Left wreath action on vertex 0..2m−1, i.e. (a,b) followed on right by flip."""
    a, b, c = g
    bank, i = divmod(point, len(a))
    new = bank ^ c
    return new*len(a)+(b if new else a)[i]


@pytest.mark.parametrize("m,t", [(2, 1), (2, 3), (3, 2), (3, 8)])
def test_regular_module_witness_and_affine_endpoints(m, t):
    ps = list(permutations(range(m)))
    gs = list(product(ps, ps, (0,1)))
    lookup = {g:i for i,g in enumerate(gs)}
    # Take fixed starting vertex 0. g^-1 maps it to all vertices evenly.
    labels = [act(wreath_inv(g), 0) for g in gs]
    state = lambda i,k: np.array([p in (i+m,k) for p in labels], float)/np.sqrt(len(gs)/m)
    for i, k in product(range(m), repeat=2):
        v = state(i,k)
        assert v @ v == pytest.approx(1)
        entries = []
        for s in ps:
            transformed = v[[lookup[wreath(g, h(s))] for g in gs]]
            entries.append((1+v@transformed)**t)
        for j in range(m):
            score = sum((int(s[i] == j)-1/m)*x for s,x in zip(ps,entries))/len(ps)
            expected = (2**t-1)*(int(j==k)-1/m)/m
            assert score == pytest.approx(expected, abs=1e-11)


@pytest.mark.parametrize("m", [2,3,4,5])
def test_endpoint_averaging_leaves_one_double_centered_direction(m):
    ps = list(permutations(range(m)))
    rng = np.random.default_rng(374)
    center = np.eye(m)-np.ones((m,m))/m
    a = center @ rng.normal(size=(m,m)) @ center
    # Project at the output (i,j) onto invariance under its stabilizer.
    i, j = m-1, 0
    row = [p for p in ps if p[i] == i]
    col = [p for p in ps if p[j] == j]
    symmetric = sum(a[np.ix_(r,c)] for r in row for c in col)/(len(row)*len(col))
    template = np.outer(center[i],center[j])
    assert np.allclose(symmetric, symmetric[i,j]/template[i,j]*template)


def binary_group(m):
    k = (m-1)//2
    out = []
    for bits in product(range(2), repeat=k):
        p = list(range(m))
        for j,x in enumerate(bits):
            if x:
                p[2*j], p[2*j+1] = p[2*j+1], p[2*j]
        out.append(tuple(p))
    return out


@pytest.mark.parametrize("m", [3,4,5])
def test_central_cut_witness_from_character_and_group_products(m):
    ps = list(permutations(range(m)))
    subgroup = binary_group(m)
    L = list(product(subgroup,(0,1)))
    identity = tuple(range(m))
    d = 2*len(ps)**2
    std_dim = m - 1
    def chi(p):
        return sum(i == x for i,x in enumerate(p))-1
    # Remove the chosen equal pair *plus* wreath irrep extending
    # std⊗std. Central projection coefficient d_pi chi_pi(g^-1)/|G|.
    def coef(g):
        a,b,c = g
        ch = chi(mul(a,b)) if c else chi(a)*chi(b)
        return int(g == (identity,identity,0))-Fraction(std_dim**2*ch,d)
    den = sum(coef((u,u,c)) for u,c in L)
    vals = {s:sum(coef(wreath((u,u,c),h(s))) for u,c in L)/den for s in ps}
    assert den > 0
    assert all(vals[s] == 1 for s in subgroup)
    assert all(abs(vals[s]) < 1 for s in ps if s not in subgroup)
    t = 32
    i, j = m-1, 0
    score = sum((int(s[i] == j)-Fraction(1,m))*(1+v)**t for s,v in vals.items())/len(ps)
    cluster = Fraction(2**t*len(subgroup), m*len(ps))
    noise = max((1+abs(v))**t for s,v in vals.items() if s not in subgroup)/m
    assert score <= -cluster+noise
    if m >= 4:
        assert score < -cluster/2


@pytest.mark.parametrize("m", [3,4,5,6,7])
def test_no_flip_class_cost_and_binary_coset_support(m):
    ps = list(permutations(range(m)))
    classes = {}
    def cyc(p):
        order = []
        seen = set()
        for j in range(m):
            if j not in seen:
                i, n = j, 0
                while i not in seen:
                    seen.add(i)
                    n += 1
                    i = p[i]
                order.append(n)
        return tuple(sorted(order))
    for p in ps:
        key = cyc(p)
        classes[key] = classes.get(key,0) + 1
    subgroup = binary_group(m)
    k = (m-1)//2
    true = sum(Fraction(1,classes[cyc(p)]) for p in subgroup if p != ps[0])
    assert true == sum(Fraction(comb(k,r)*(2**r)*factorial(r)*factorial(m-2*r), factorial(m))
                       for r in range(1,k+1))
    for s in ps[::max(1,len(ps)//50)]:
        bad = sum({s[2*j],s[2*j+1]} != {2*j,2*j+1} for j in range(k))
        # Sum the powers over the actual support rather than using asymptotics.
        z = Fraction(1,3)
        true = sum(z**sum(y != v for y,v in enumerate(mul(s,u))) for u in subgroup)
        bound = (2*z)**bad * (1+z*z)**(k-bad)
        if not bad and s not in subgroup:
            bound *= z*z
        assert true <= bound
