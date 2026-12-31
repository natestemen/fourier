"""Exact hit/swap Lie algebra on four (2,1) margins, using only permutations."""
from itertools import combinations, permutations

import numpy as np
import sympy as sp


def physical_operators():
    """Select one standard line per S3, then remove the two scalar channels."""
    words = list(permutations(range(6)))
    index = {w: i for i, w in enumerate(words)}
    hits = np.array([sum(t < 3 for t in w[:3]) for w in words])
    swaps = []
    for j, k in combinations(range(6), 2):
        u = np.arange(6)
        u[j], u[k] = u[k], u[j]
        swaps.append([index[tuple(w[i] for i in u)] for w in words])

    # Six times each orthogonal projector = 3(1 + (12)) - sum_{s in S3} s.
    # Apply the four projections to a seed without forming a 720x720 matrix.
    groups = []
    for offset in (0, 3):
        local = []
        for t in permutations(range(3)):
            p = list(range(6))
            p[offset:offset+3] = [i+offset for i in t]
            local.append((2 if t[2] == 2 else -1, p))
        groups.extend([
            [(a, [index[tuple(w[i] for i in p)] for w in words]) for a,p in local],
            [(a, [index[tuple(p[i] for i in w)] for w in words]) for a,p in local],
        ])

    # trace(P) from the double-coset multiplicities: 1,4,4,1.
    frame = []
    for x, count in enumerate([1, 4, 4, 1]):
        selected = []
        for j in np.flatnonzero(hits == x):
            v = np.zeros(len(words), dtype=object)  # arbitrary-precision integers
            v[j] = 1
            for group in groups:
                v = sum(a*v[p] for a,p in group)
            for b in selected:
                v = v*(b@b)-b*(v@b)
                v //= max(1, np.gcd.reduce(v))
            if v.any():
                selected.append(v//np.gcd.reduce(v))
            if len(selected) == count:
                break
        assert len(selected) == count
        frame.extend(selected)

    f = np.stack(frame, axis=1)
    assert np.max(abs(f)) < 1000
    kf = sum(f[p] for p in swaps)
    center = sp.diag(*map(int, np.diag(f.T@f))).inv() * sp.Matrix(f.T@kf)
    assert sp.Matrix(f)*center == sp.Matrix(kf)
    hit = sp.diag(-3, *([-1]*4), *([1]*4), 3)
    assert np.array_equal(f*np.array(hit.diagonal(), dtype=int), (2*hits[:,None]-3)*f)
    return hit, center


def active_pair():
    """Generate three independent neighbours of each extreme hit by resonance."""
    h, k = physical_operators()
    res = sp.Matrix(10, 10, lambda i,j: k[i,j] if h[i,i] == h[j,j] else 0)
    identity = sp.eye(10)
    end = [identity[:,0], identity[:,-1]]
    frame = [end[0]]
    for v in end:
        for d in (-2, 0, 2):
            u = k*v
            for other in (-2, 0, 2):
                if other != d:
                    u = (res-other*identity)*u/(d-other)
            frame.append(u)
    f = sp.Matrix.hstack(*frame, end[1])
    assert f.rank() == 8
    a = sp.diag(-3, -1, -1, -1, 1, 1, 1, 3)
    b = (f.T*f).inv()*f.T*k*f
    assert h*f == f*a and k*f == f*b
    return a, b


def commutator_rank(a, b):
    """Rank witness modulo 101 for the rational generators and nested brackets."""
    prime = 101
    directions = []
    for matrix in (a, b):
        scaled = matrix.applyfunc(lambda t: int(t.p)*pow(int(t.q), -1, prime) % prime)
        directions.append(np.array(scaled, dtype=np.int64))
    pivots = {}
    work = directions.copy()
    # Each reduced element is in the span over the prime field. Bracketing
    # each independent direction with both generators suffices by Jacobi.
    for vector in work:
        row = vector.ravel().copy()
        for j, previous in pivots.items():
            row = (row-row[j]*previous) % prime
        nz = np.flatnonzero(row)
        if len(nz):
            idx = nz[0]
            pivots[idx] = row * pow(int(row[idx]), -1, prime) % prime
            current = pivots[idx].reshape(a.shape)
            work.extend((d@current-current@d) % prime for d in directions)
    return len(pivots)
