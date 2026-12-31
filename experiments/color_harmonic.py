"""Small dense checks of the oscillator model and physical-word transfer.

Use normalized boson occupations. None of the dense matrices is a gate oracle.
"""

from collections import defaultdict
from itertools import combinations, permutations, product
from math import comb, factorial, prod, sqrt

import numpy as np


def occupations(q, u):
    if q == 1:
        yield (u,)
        return
    for x in range(u+1):
        for rest in occupations(q-1, u-x):
            yield (x,)+rest


def radial(u, r):
    """Harmonic vector with the phase of C_r applied to the zonal vector."""
    p, total = len(r), sum(r)
    left = u-total
    assert left >= 0
    masses = [1.]
    for l in range(left):
        masses.append(masses[-1]*(left-l)*(u-l)/((l+1)*(p+total+l)))
    state = {}
    for l, mass in enumerate(masses):
        scale = mass/sum(masses)/comb(p+total+l-1, l)
        for b in occupations(p, l):
            z = tuple(i+j for i, j in zip(r, b, strict=True))+(left-l,)
            w = b+(u-l,)
            state[z, w] = (-1)**l*sqrt(scale*prod(comb(i+j, i)
                                                  for i, j in zip(r, b, strict=True)))
    return state


def trace(state):
    out = defaultdict(float)
    for (z, w), amplitude in state.items():
        for i, (a, b) in enumerate(zip(z, w, strict=True)):
            if a*b:
                out[z[:i]+(a-1,)+z[i+1:], w[:i]+(b-1,)+w[i+1:]] += sqrt(a*b)*amplitude
    return dict(out)


def boson_words(counts):
    """Symmetrize a monomial into distinguishable slots, for very small u."""
    q, u = len(counts), sum(counts)
    factor = sqrt(prod(factorial(x) for x in counts)/factorial(u))
    return np.array([factor if tuple(w.count(i) for i in range(q)) == counts else 0.
                     for w in product(range(q), repeat=u)])


def cofactor(q):
    """Identify one dual mode with the complementary oriented wedge."""
    c = np.zeros((q**(q-1), q))
    for perm in permutations(range(q)):
        parity = sum(i > j for i, j in combinations(perm, 2))
        row = np.ravel_multi_index(perm[1:], (q,)*(q-1))
        c[row, perm[0]] = (-1)**parity/sqrt(factorial(q-1))
    return c


def embed(state):
    """Explicit tensor realization det^u Sym^u(V) Sym^u(V*) at t=u."""
    z, _ = next(iter(state))
    q, u = len(z), sum(z)
    dual = np.ones((1, 1))
    for _ in range(u):
        dual = np.kron(dual, cofactor(q))
    return sum(amplitude*np.kron(boson_words(z), dual @ boson_words(w))
               for (z, w), amplitude in state.items())


def replace_one(v, q, i):
    """Physical action of E_iq."""
    m = round(np.log(len(v))/np.log(q))
    words = v.reshape((q,)*m)
    out = np.zeros_like(words)
    for k in range(m):
        np.moveaxis(out, k, 0)[i] += np.moveaxis(words, k, 0)[-1]
    return out.ravel()


def generator(states, i, j):
    """z_i d/dz_j - w_j d/dw_i on the entire oscillator space."""
    lookup = {state: k for k, state in enumerate(states)}
    op = np.zeros((len(states), len(states)))
    for col, (z, w) in enumerate(states):
        for sign, mode, a, b in [(1, z, i, j), (-1, w, j, i)]:
            if mode[b]:
                row = list(mode)
                row[b] -= 1
                row[a] += 1
                key = (tuple(row), w) if sign == 1 else (z, tuple(row))
                op[lookup[key], col] += sign*sqrt((mode[a]+1)*mode[b])
    return op


def gain_blocks(q, u):
    """Calculate the Casimir sum and random matching gain on each weight."""
    states = list(product(occupations(q, u), repeat=2))
    blocks = defaultdict(list)
    for pos, (z, w) in enumerate(states):
        blocks[tuple(a-b for a, b in zip(z, w, strict=True))].append(pos)
    trace_matrix = np.array([[trace({state: 1.}).get(output, 0.) for state in states]
                             for output in product(occupations(q, u-1), repeat=2)])
    roots = {pair: generator(states, *pair) for pair in combinations(range(q), 2)}
    match_prob = 1/(q-1 if q % 2 == 0 else q)
    for weight, ix in blocks.items():
        _, s, vh = np.linalg.svd(trace_matrix[:, ix], full_matrices=True)
        harmonic = vh[sum(s > 1.e-10):].T
        if not harmonic.shape[1]:
            continue
        base = np.eye(harmonic.shape[1])
        casimir, gain = 0*base, 0*base
        for (i, j), op in roots.items():
            raising = op[:, ix] @ harmonic
            m = .5*(weight[i]-weight[j])
            square = raising.T @ raising + m*(m+1)*base
            eigen, vectors = np.linalg.eigh(square)
            j0 = .5*(abs(weight[i])+abs(weight[j]))
            g = np.sqrt(eigen+.25)-.5-j0
            assert np.max(abs(g-np.round(g))) < 1.e-9 and min(g) > -1.e-9
            gain += match_prob*(vectors*g) @ vectors.T
            casimir += square-j0*(j0+1)*base
        yield weight, casimir, gain


def flat_moments(counts, k):
    """Factorial moments of the first output mode of a flat unitary."""
    q, u = len(counts), sum(counts)
    numerator = sum(prod(comb(a, b)/factorial(b) for a, b in zip(counts, r, strict=True))
                    for r in occupations(q, k))
    formula = factorial(k)**2*numerator/q**k
    f = np.exp(2j*np.pi*np.outer(range(q), range(q))/q)/sqrt(q)
    vector = boson_words(counts).reshape((q,)*u)
    for i in range(u):
        vector = np.moveaxis(np.tensordot(f, vector, axes=(1, i)), 0, i)
    actual = sum(abs(v)**2*factorial(k)*comb(word.count(0), k)
                 for word, v in zip(product(range(q), repeat=u), vector.flat, strict=True))
    return actual, formula


def middle_law(p, d, u):
    """Peak of the two horizontal paths in the column-reading input."""
    masses = [1.]
    for h in range(u):
        x = d+u-2*h
        masses.append(masses[-1]*(x-1)*(u-h)**2*(d+u-h+1)*(d+u-h+p) /
                      ((x+1)*(h+1)*(h+p)*(d-h)**2))
    return np.array(masses)/sum(masses)


def horizontal(gap, a, b):
    """First-box recursion, labels 0 and 1 mean upper and lower."""
    if not a+b:
        yield (), 1.
        return
    upper = a*(gap+1-b)/((a+b)*(gap+1))
    if a:
        for suffix, mass in horizontal(gap+1, a-1, b):
            yield (0,)+suffix, upper*mass
    if b:
        for suffix, mass in horizontal(gap-1, a, b-1):
            yield (1,)+suffix, (1-upper)*mass


def entrance(q, t, d, u, c=0):
    """Proposed normalized skew path, before the signed inverse grid."""
    p = q-1
    assert 0 <= u <= min(d, t)
    for h, weight in enumerate(middle_law(p, d, u)):
        for a, x in horizontal(d, u-h, h):
            for b, y in horizontal(d+u-2*h, h, u-h):
                state = [d+c]*p+[c]
                path = [tuple(z for z in state if z)]
                for j in range(t-u):
                    state = [z+1 for z in state]
                    path.append(tuple(z for z in state if z))
                for j, bit in enumerate(a+b):
                    if j < u:
                        for i in range(p-1):
                            state[i] += 1
                    state[p-1+bit] += 1
                    path.append(tuple(z for z in state if z))
                yield tuple(path), sqrt(weight*x*y)


def physical_inverse(q, t, d, u, c=0):
    """Direct original signed grid, highest H index, all old and tail bits."""
    from .collective_reset import _columns, _inverse
    from .joint_seed import highest
    out = defaultdict(float)
    for path, amp in entrance(q, t, d, u, c):
        complete = _columns(path[0], d+c)+path[1:]
        for mask, value in _inverse(complete, highest(path[-1], q)):
            out[mask] += amp*value
    return dict(out)


def joint(q, t, d, u, c=0):
    """Analytic joint lift in row-major bits, including the input gauge."""
    from .color_spherical import radial_probability
    p = q-1
    sign = (-1)**((d+u)*comb(p, 2)+(c+t-u)*comb(q, 2))
    full = 2**q-1

    def encode(counts, dual):
        n = sum(counts)
        norm = sqrt(prod(factorial(x) for x in counts)/factorial(n))
        for word in product(range(q), repeat=n):
            if tuple(word.count(i) for i in range(q)) != counts:
                continue
            masks = tuple((full ^ (1 << i) if dual else (1 << i)) for i in word)
            phase = (-1)**sum(p-i for i in word) if dual else 1
            yield masks, phase*norm

    out = defaultdict(float)
    for total in range(u+1):
        factor = sqrt(radial_probability(p, d, u, total)/comb(p+total-1, total))
        for r in occupations(p, total):
            for (z, w), amp in radial(u, r).items():
                for old, a in encode(r+(d-total,), True):
                    for holes, b in encode(w, True):
                        for single, e in encode(z, False):
                            rows = (full,)*c+old+(full,)*(t-u)+holes+single
                            mask = sum(entry << (q*i) for i, entry in enumerate(rows))
                            out[mask] += sign*factor*amp*a*b*e
    return dict(out)


def apply_root(state, i, j):
    """One root action without building a dense matrix on all weights."""
    out = defaultdict(float)
    for (z, w), v in state.items():
        for sign, mode, a, b in [(1, z, i, j), (-1, w, j, i)]:
            if mode[b]:
                row = list(mode)
                row[b] -= 1
                row[a] += 1
                key = (tuple(row), w) if sign == 1 else (z, tuple(row))
                out[key] += v*sign*sqrt((mode[a]+1)*mode[b])
    return out


def exchange_vector(p, u):
    """Difference between the last exchange and the average on the first band."""
    v = radial(u, (0,)*p)
    w = defaultdict(float)
    for i in range(p):
        a = 1. if i == p-1 else -1/(p-1)
        for key, value in apply_root(apply_root(v, i, p), p, i).items():
            w[key] += a*value
    return v, w


def stack_overlap(p, u):
    """Componentwise Gram of the two raw columns before and after stacking."""
    from .color_flag import suffix_moment
    theta = (2*u,)*(p-1)+(u, 0)
    v, w = exchange_vector(p, u)
    result = np.zeros((2, 2))
    for total in range(u+1):
        for r in occupations(p, total):
            z = radial(u, r)
            mass = (comb(u, total)*prod(u+p+j for j in range(total))
                    / (comb(p+total-1, total)*prod(factorial(k) for k in r)))
            b = {key: total*(r[-1]-sum(r[:-1])/(p-1))*x for key, x in z.items()}
            if total < u:
                for i in range(p):
                    a = 1. if i == p-1 else -1/(p-1)
                    s = r[:i]+(r[i]+1,)+r[i+1:]
                    factor = sqrt((r[i]+1)*(u-total)*(u+p+total)/(p+total))
                    nxt = apply_root(radial(u, s), p, i)
                    for key, value in nxt.items():
                        b[key] = b.get(key, 0.) + a*factor*value
            vectors = np.array([[z.get(key, 0.), b[key]] for key in b])
            result += mass*float(suffix_moment(theta, r))*(vectors.T @ vectors)
    inputs = np.array([[v[key], w.get(key, 0.)] for key in v])
    return inputs.T @ inputs, result
