"""Conditional cancellations and the Volterra correction for dense evolutions.

The site-dependent real skew matrices below act on a one-excitation
subspace. Distinct supports can fail to commute, even for equal arities.
"""
from collections import Counter
from itertools import combinations, permutations
from math import factorial, perm

import numpy as np
import pytest
from scipy.linalg import expm


def terms(d, r):
    rng = np.random.default_rng(629+d+r)
    result = {}
    for e in combinations(range(d), r):
        a = rng.normal(size=(r, r))
        a -= a.T.copy()
        b = np.zeros((d, d))
        b[np.ix_(e, e)] = rng.uniform(0.2, 1)*a/np.linalg.norm(a)
        result[e] = b
    return result


def together(order, block, e):
    return len({order.index(i)//block for i in e}) == 1


def grouped(local, order, block, eta):
    k = len(next(iter(local)))-1
    return eta/perm(block-1, k)*sum(h for e, h in local.items()
                                    if together(order, block, e))


def force(order, sites, destinations):
    out = list(order)
    for name, dest in zip(sites, destinations, strict=True):
        i = out.index(name)
        out[i], out[dest] = out[dest], out[i]
    return tuple(out)


@pytest.mark.parametrize("arity", [2, 3])
def test_forcing_a_block_and_averaged_derivative(arity):
    d, b, eta = 6, 3, .37
    all_orders = list(permutations(range(d)))
    local = terms(d, arity)
    sample = (1, 5, 3)[:arity]
    weights = Counter()
    for order in all_orders:
        a = order.index(sample[0])
        block = [i for i in range(d) if i != a and i//b == a//b]
        for slots in permutations(block, arity-1):
            weights[force(order, sample[1:], slots)] += 1
    assert len(set(weights.values())) == 1
    assert weights.keys() == {o for o in all_orders if together(o, b, sample)}

    h = eta/perm(d-1, arity-1)*sum(local.values())
    ks = np.stack([grouped(local, o, b, eta) for o in all_orders])
    np.testing.assert_allclose(ks.mean(0), h, atol=1e-14)
    evolutions = np.stack([expm(k) for k in ks])
    y = evolutions.mean(0)
    defect = (ks @ evolutions).mean(0)-h @ y
    expected = np.zeros_like(h)
    for e, v in local.items():
        mu = evolutions[[together(o, b, e) for o in all_orders]].mean(0)
        expected += eta/perm(d-1, arity-1)*v @ (mu-y)
    assert np.linalg.norm(defect) > 1e-6
    np.testing.assert_allclose(defect, expected, atol=1e-14)


@pytest.mark.parametrize("arity", [2, 3])
def test_one_mark_coupling_inside_a_product(arity):
    # The two blocks have different free counts. Force one logical tuple
    # into each, swapping its free slots throughout the surrounding product.
    d, b, eta = 8, 4, .41
    local = terms(d, arity)
    free = (2, 3, 5, 6, 7)
    names = tuple(range(3, d))
    first = (0, 1, None, None, 2, None, None, None)
    second = (2, 1, None, None, 0, None, None, None)
    k = arity-1
    choices = [list(permutations((2, 3), k)), list(permutations((5, 6, 7), k))]
    weights = [eta*len(c)/(factorial(k)*perm(b-1, k)) for c in choices]
    left, right = {}, {}
    lhs = np.zeros((d, d))

    def place(order, layout):
        return tuple(order[free.index(i)] if x is None else x
                     for i, x in enumerate(layout))

    for order in permutations(names):
        plus, minus = (place(order, a) for a in (first, second))
        left[order] = expm(.55*grouped(local, plus, b, eta))
        right[order] = expm(.45*grouped(local, minus, b, eta))
        # Only moved name 0, no other marks, in K_plus-K_minus.
        diff = sum((int(together(plus, b, e))-int(together(minus, b, e)))*h
                   for e, h in local.items() if 0 in e and 1 not in e and 2 not in e)
        lhs += left[order] @ diff @ right[order]
    lhs *= eta/(perm(b-1, k)*len(left))

    paired = np.zeros_like(lhs)
    excess = np.zeros_like(lhs)
    count = 0
    for order in left:
        plus = place(order, first)
        for slots in choices[0]:
            partners = tuple(plus[i] for i in slots)
            v = local[(0,)+tuple(sorted(partners))]
            for dest in choices[1]:
                other = force(order, partners, tuple(free.index(i) for i in dest))
                a = left[order] @ v @ right[order]
                c = left[other] @ v @ right[other]
                paired += min(weights)*(a-c)
                excess += (weights[0]-weights[1])*c
                count += 1
    assert np.linalg.norm(paired) > 1e-6 and np.linalg.norm(excess) > 1e-6
    np.testing.assert_allclose((paired+excess)/count, lhs, atol=2e-14)


def test_volterra_sign_and_order():
    # Integrate against the exact remainder. Check that moving the defect
    # across the remainder would be detected by this example.
    d, b, eta = 6, 3, .87
    local = terms(d, 2)
    h = eta/(d-1)*sum(local.values())
    ks = np.stack([grouped(local, group+tuple(i for i in range(d) if i not in group),
                           b, eta) for group in combinations(range(d), b) if 0 in group])
    y = np.mean([expm(a) for a in ks], axis=0)
    exact = expm(h)
    total = np.zeros_like(h)
    reversed_total = np.zeros_like(h)
    for x, weight in zip(*np.polynomial.legendre.leggauss(10), strict=True):
        u = (x+1)/2
        rem = expm((1-u)*h)
        defect = np.mean([(a-h) @ expm(u*a) for a in ks], axis=0)
        total += weight/2*(rem @ defect)
        reversed_total += weight/2*(defect @ rem)
    np.testing.assert_allclose(y-total, exact, atol=1e-13)
    assert np.linalg.norm(y-reversed_total-exact) > 1e-6
