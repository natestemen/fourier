"""Integer two-column tests of independent endpoint rotations on four (2,1) margins."""

from functools import lru_cache
from itertools import combinations, permutations

import numpy as np

EDGES = tuple(combinations(range(5), 2))
OCCUPATION = np.array([[int(i in e) for i in range(5)] for e in EDGES])
FOURS = tuple(combinations(range(5), 4))
P = np.array([6, 5, -3, -3, 9, 5, 3, 3, 9, 6])
Q = np.array([-6, 9, -3, -3, 5, -9, -3, -3, -5, 6])
HITS = np.array([0, 1, 1, 1, 1, 2, 2, 2, 2, 3])


def swap4():
    """Four times the transposition sum, with the two dark lines split equally."""
    c = np.array([[1, 3, 3, 9], [-3, 3, 3, -3], [-3, 3, 3, -3], [9, 3, 3, 1]])
    k = np.diag([0, -8, 0, 0, 8, -8, 0, 0, 8, 0])
    k[0, 1:5] = k[1:5, 0] = [6, -6, -6, 6]
    k[1:5, 5:9] = c
    k[5:9, 1:5] = c.T
    k[-1, 5:9] = k[5:9, -1] = 6
    return k


@lru_cache(maxsize=1)
def edge_labels():
    """One assignment per S5 orbit. Column e stores the channel label at edge e."""
    group = [tuple(EDGES.index(tuple(sorted((p[i], p[j])))) for i, j in EDGES)
             for p in permutations(range(5))]

    def visit(choices, selected, subgroup):
        if not choices:
            yield selected
            return
        for x in sorted(choices):
            if any(p[x] < x for p in subgroup):
                continue
            yield from visit(choices-{x}, selected+[x], [p for p in subgroup if p[x] == x])

    orders = list(visit(set(range(10)), [], group))
    return np.argsort(np.array(orders), axis=1)


def _plucker(v):
    """Max Pluecker triangle deficit times the square of the omitted denominator."""
    result = np.zeros(len(v), dtype=v.dtype)

    def edge(i, j):
        return v[:, EDGES.index((i, j))]

    for i, j, k, l in FOURS:
        a = abs(edge(i, j)*edge(k, l))
        b = abs(edge(i, k)*edge(j, l))
        c = abs(edge(i, l)*edge(j, k))
        result = np.maximum(result, 2*np.maximum(np.maximum(a, b), c)-a-b-c)
    return result


def _defect(p, q):
    """Ten times both witnesses, with raw integer columns p, q in the assigned order."""
    single = 10*np.maximum(_plucker(p), _plucker(q))
    occupation = abs((p*q) @ OCCUPATION).max(axis=1)
    disjoint = np.maximum(single, 10*occupation)
    shared = single
    for a, b in [(1, 1), (1, -1), (2, 1), (1, 2), (-2, 1), (-1, 2)]:
        scaled = (10//(a*a+b*b))*_plucker(a*p+b*q)
        shared = np.maximum(shared, scaled)
    return shared, disjoint


def fixed_split_minima():
    """In units of 1/3200."""
    labels = edge_labels()
    return tuple(int(v.min()) for v in _defect(P[labels], Q[labels]))


def _midpoint(a, b, w):
    """Center the two rotations at a/w,b/w. Return integer representatives."""
    def components(t):
        return w*w+t*t, [3*(w*w+2*w*t-t*t), 3*(w*w-2*w*t-t*t)]

    d, xi = components(a)
    e, eta = components(b)
    scale = d*e
    # The deepest levels use Python integers. Earlier centers have scale < 2e6.
    dtype = object if w >= 64 else np.int64
    p = P.astype(dtype)*scale
    q = Q.astype(dtype)*scale
    p[2:4] = q[2:4] = [-e*x for x in xi]
    p[6:8] = [d*y for y in eta]
    q[6:8] = [-d*y for y in eta]
    return p, q, scale


def certify_splits():
    """Prove 16/320 for the continuous family by subdivision. Return counts by level."""
    counts = [0]*6

    def certify(a, b, w, depth, labels):
        p, q, scale = _midpoint(a, b, w)
        shared, disjoint = _defect(p[labels], q[labels])
        counts[depth] += len(labels)
        # Denominator 10*scale^2. Width 2/w. Round up on the right.
        bound = ((16*w+216)*10*scale**2 + w-1)//w
        remaining = labels[np.minimum(shared, disjoint) < bound]
        if len(remaining):
            if depth == 5:
                raise AssertionError("unresolved label assignment")
            for i in (-1, 1):
                for j in (-1, 1):
                    certify(2*a+i, 2*b+j, 2*w, depth+1, remaining)

    certify(1, 1, 4, 0, edge_labels())
    return counts


def slope_obstructions():
    """Check all projective edge identities through first order at g=0."""
    labels = edge_labels()
    h = -np.sign(HITS[:, None]-HITS)*swap4()
    dp, dq = P@h, Q@h
    det = np.outer(P, Q)-np.outer(Q, P)
    first = np.outer(dp, Q)+np.outer(P, dq)-np.outer(dq, P)-np.outer(Q, dp)
    equal = [(i, j) for i, j in combinations(range(10), 2)
             if det[i, j] == first[i, j] == 0]
    assert equal == [(2, 3), (6, 7)]

    def product(a, b, c, d, e, f):
        x, y, z = det[a, b], det[c, d], det[e, f]
        return np.array([x*y*z, first[a, b]*y*z+x*first[c, d]*z+x*y*first[e, f]])

    def edge(i, j):
        return labels[:, EDGES.index((i, j))]

    failed = np.zeros((2, len(labels)), dtype=bool)
    for i, j, k, l in FOURS:
        a, b, c = edge(i, j), edge(i, k), edge(i, l)
        d, e, f = edge(j, k), edge(k, l), edge(j, l)
        failed |= product(a, d, b, e, c, f) != product(b, d, c, e, a, f)
    return int(sum(~failed[0])), int(sum(~failed.any(axis=0)))


def disjoint_obstructions():
    """Count assignments passing the relaxed complex span test at g=0."""
    labels = edge_labels()
    changes = np.eye(10, dtype=int)
    coeff = np.stack([changes[2]-changes[3], changes[6]-changes[7], P*Q])
    columns = np.transpose(coeff[:, labels] @ OCCUPATION, (1, 0, 2))
    gram = columns @ columns.transpose(0, 2, 1)
    a, b, c = gram[:, 0, :].T
    d, e = gram[:, 1, 1:].T
    f = gram[:, 2, 2]
    small = a*d-b*b
    large = small*f+2*b*c*e-a*e*e-d*c*c
    # If the two changes are collinear compare the first one alone with the target.
    return int(sum(np.where(small != 0, large, a*f-c*c) == 0))


def singleton_weights():
    """Rational verification of six rows using two class sums on S6.

    Columns of the returned array correspond to joint (H,K0) blocks, merging
    the two doublets. Rows correspond to 42, 411, 33 and their transposes.
    """
    from fractions import Fraction

    words = list(permutations(range(6)))
    index = {w: i for i, w in enumerate(words)}
    hits = np.array([sum(t < 3 for t in w[:3]) for w in words])

    def permuted(p):
        return [index[tuple(w[j] for j in p)] for w in words]

    def cycles(length):
        for subset in combinations(range(6), length):
            for tail in permutations(subset[1:]):
                cycle = (subset[0],) + tail
                p = list(range(6))
                for i, j in zip(cycle, cycle[1:]+cycle[:1], strict=True):
                    p[i] = j
                yield permuted(p)

    swaps, triples = [np.array(list(cycles(length))) for length in (2, 3)]
    seed = np.zeros(len(words), dtype=object)
    seed[0] = 1
    for offset in (0, 3):
        x = np.zeros_like(seed)
        for t in permutations(range(3)):
            p = list(range(6))
            p[offset:offset+3] = [i+offset for i in t]
            x += (2 if t[2] == 2 else -1)*seed[permuted(p)]
        seed = x

    def project(vec, action, spectrum, target):
        for other in spectrum:
            if other != target:
                vec = action(vec)-other*vec
                vec //= max(1, np.gcd.reduce(vec))
        factor = np.prod([target-j for j in spectrum if j != target], dtype=object)
        assert factor != 0 and vec.any() and np.array_equal(action(vec), target*vec)
        return vec

    def resonance(v):
        return (v[swaps]*(hits[swaps] == hits)).sum(axis=0)

    weights = []
    for k in (5, 3, -3, -5):
        v = project(seed, lambda x: x[swaps].sum(axis=0), [-5, -3, 0, 3, 5], k)
        for l in ([None] if abs(k) == 5 else [4, -8]):
            w = v if l is None else project(v, lambda x: x[triples].sum(axis=0), [4, -8], l)
            row = []
            for x in range(4):
                u = w*(hits == x)
                if x in (0, 3):
                    row.append(Fraction(u@u, w@w))
                    continue
                z = resonance(u)
                square = resonance(z)
                for scaled in (square-2*z, 8*u-2*square, square+2*z):
                    row.append(Fraction(scaled@scaled, 64*(w@w)))
            assert sum(row) == 1
            weights.append(row)
    return weights
