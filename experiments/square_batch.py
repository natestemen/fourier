"""Dense checks for the collective exchange of two equal-sign antichain runs."""

from itertools import permutations
from math import prod, sqrt
import numpy as np
from scipy.linalg import expm

if __package__:
    from .pieri_stream import skew_weight
else:
    from pieri_stream import skew_weight


def populations(x, k):
    return tuple(i for i in range(1 << len(x)) if i.bit_count() == k)


def coefficient(x, state, i, omit=()):
    return sqrt(prod(1 + (1 if state >> j & 1 else -1)/(x[i]-y)
                     for j, y in enumerate(x) if j != i and j not in omit))


def generator(x, targets=None, frozen=False):
    """Raising plus lowering on the subsets, with bit i representing site i."""
    if targets is None:
        targets = tuple(range(len(x)))
    h = np.zeros((2**len(x),)*2)
    for state in range(len(h)):
        for i in targets:
            h[state ^ (1 << i), state] = coefficient(
                x, state, i, targets if frozen else ())
    return h


def collective(x, k, sign):
    n = len(x)
    coords = tuple(sign*z for z in x)
    u = (1j)**(-n)*expm(.5j*np.pi*generator(coords))
    a, b = populations(x, k), populations(x, n-k)
    if sign == -1:
        def parity(z):
            return (-1)**sum(int(s > t) for i, s in enumerate(x) for j, t in enumerate(x)
                             if z >> i & 1 and not z >> j & 1)
        u *= (-1)**(k*(n-k))
        u = u * np.outer([parity(z) for z in range(len(u))],
                         [parity(z) for z in range(len(u))])
    return u[np.ix_(b, a)], u[np.ix_([z for z in range(len(u)) if z not in b], a)]


def direct(x, k, sign):
    """Apply actual adjacent Young matrices to signed run states."""
    n = len(x)
    words = tuple(permutations(x))
    index = {p: i for i, p in enumerate(words)}
    sites = {z: i for i, z in enumerate(x)}

    def frame(j):
        labels = populations(x, j)
        f = np.zeros((len(words), len(labels)))
        for row, p in enumerate(words):
            s = sum(1 << sites[z] for z in p[:j])
            f[row, labels.index(s)] = skew_weight(p[:j], sign)*skew_weight(p[j:], sign)
        return f

    v, u = frame(k), frame(n-k)
    for j in range(n-k):
        for i in range(k+j-1, j-1, -1):
            out = np.zeros_like(v)
            for r, p in enumerate(words):
                a = 1/(p[i+1]-p[i])
                s = index[p[:i]+(p[i+1], p[i])+p[i+2:]]
                out[r] += a*v[r]
                out[s] += sqrt(1-a*a)*v[r]
            v = out
    return u.T @ v, v-u @ (u.T @ v)


def group_errors(x, m, r, state):
    """Frozen amplitude, true amplitude and the complex shift bound for a group."""
    sites = tuple(range(r, len(x), m))
    p, q = [], []
    for sign in (1, -1):
        subset = [y for j, y in enumerate(x) if j not in sites and
                  (1 if state >> j & 1 else -1) == sign]
        p.append(sum(prod(1 + sign/(x[i]-y) for y in subset) for i in sites))
        q.append(sum(abs(prod(1 + sign/(x[i]-y+1j*m) for y in subset)) for i in sites))
    frozen = sum(coefficient(x, state, i, sites) for i in sites)
    deviation = sum(abs(coefficient(x, state, i, sites)-coefficient(x, state, i))
                    for i in sites)
    return p, q, frozen, deviation


def commutator_defect(terms, t, order):
    """Taylor remainder of i S' S†, using the innermost conjugation first.

    Terms are the scaled Hamiltonians in a product exp(-it H1)...exp(-it HL).
    Use Gauss-Legendre quadrature only in this finite verification.
    """
    rotations = [expm(-1j*t*a) for a in terms]
    prefix = [np.eye(len(terms[0]))]
    for u in rotations:
        prefix.append(prefix[-1] @ u)
    full = sum(prefix[j] @ h @ prefix[j].conj().T for j, h in enumerate(terms))
    nodes, weights = np.polynomial.legendre.leggauss(12)

    def expand(j, h, left):
        if j < 0:
            return np.zeros_like(h, dtype=complex)
        a = terms[j]
        out = np.zeros_like(h, dtype=complex)
        g = h
        for s in range(left):
            out += expand(j-1, g, left-s)
            g = (-1j*t/(s+1))*(a @ g - g @ a)
        for node, weight in zip(nodes, weights):
            u = (node+1)/2
            v = prefix[j] @ expm(-1j*t*u*a)
            out += left*(1-u)**(left-1)*weight/2 * (v @ g @ v.conj().T)
        return out

    remainder = sum(expand(j-1, h, order) for j, h in enumerate(terms))
    return full - sum(terms), remainder


def skew_check(base, end, k, sign):
    """Include forced pairs, repeated contents and blocked flips for skew shapes."""
    if __package__:
        from .strip_exchange import _paths
        from .pieri_stream import add_row, strip
    else:
        from strip_exchange import _paths
        from pieri_stream import add_row, strip

    cells = tuple((i, j) for i, size in enumerate(end, 1)
                  for j in range(1 + (base[i-1] if i <= len(base) else 0), size + 1))
    d = len(cells)
    runs = {}
    for i, j in cells:
        runs.setdefault(j if sign == 1 else i, []).append((i, j))
    if any(len(row) > 2 for row in runs.values()):
        raise ValueError("three cells in a signed column")
    free = tuple(row[0] for _, row in sorted(runs.items()) if len(row) == 1)
    coords = tuple(sign*(j-i) for i, j in free)
    paths = _paths(base, end)
    index = {word: r for r, (word, _) in enumerate(paths)}

    def frame(h):
        vectors = {}
        phases = {}
        for r, (word, data) in enumerate(paths):
            mid = base
            for i in word[:h]:
                mid = add_row(mid, i)
            if not (strip(base, mid, sign) and strip(mid, end, sign)):
                continue
            def first(cell):
                i, j = cell
                return i <= len(mid) and j <= mid[i-1]
            def key(cell):
                i, j = cell
                return j-i, i

            z = sum(1 << k for k, cell in enumerate(free) if first(cell))
            exp = sum(key(u) > key(v) for u in cells if first(u)
                      for v in cells if not first(v))
            phases[z] = sign**exp
            vectors.setdefault(z, np.zeros(len(paths)))[r] = (
                skew_weight(data[:h], sign)*skew_weight(data[h:], sign))
        if not vectors:
            raise ValueError("empty sector")
        return (tuple(vectors), np.column_stack(tuple(vectors.values())),
                np.array(list(phases.values())))

    old, v, col = frame(k)
    new, u, row = frame(d-k)
    for j in range(d-k):
        for i in range(k+j-1, j-1, -1):
            out = np.zeros_like(v)
            for r, (word, p) in enumerate(paths):
                a = 1/(p[i+1]-p[i])
                out[r] += a*v[r]
                if abs(a) < 1:
                    s = index[word[:i]+(word[i+1], word[i])+word[i+2:]]
                    out[s] += sqrt(1-a*a)*v[r]
            v = out
    rotation = (1j)**(-d)*expm(.5j*np.pi*generator(coords))
    result = sign**(k*(d-k))*np.outer(row, col)*rotation[np.ix_(new, old)]
    unused = [z for z in range(len(rotation)) if z not in new]
    return u.T @ v, result, v - u @ result, rotation[np.ix_(unused, old)]
