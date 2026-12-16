"""Finite checks for the compressed transform on marked perfect matchings."""

from collections import defaultdict
from functools import lru_cache
from math import prod, sqrt

import numpy as np

if __package__:
    from .streaming_induction import STAR, add_row, reference_a, remove_row
else:
    from streaming_induction import STAR, add_row, reference_a, remove_row


def grow(mu, path):
    for i in path:
        mu = add_row(mu, i)
    return mu


def expose(x, last, edges, free, mu, path):
    """Expose vertex x (zero-based) whose Young letter is last (one-based)."""
    assert len(free) == len(path)
    assert sum(mu)+len(path) == x+1
    partial = {(last, ()): 1.0}
    for j in reversed(range(len(path))):
        q = path[j]
        rest = defaultdict(float)
        for (token, suffix), amp in partial.items():
            if token != q:
                rest[token, (q,) + suffix] += amp
                continue
            kappa = grow(mu, path[:j])
            adds, cols, matrix = reference_a(kappa)
            for p, factor in zip(cols, matrix[adds.index(q)], strict=True):
                if p == STAR:
                    yield (tuple(sorted(edges + ((x, free[j]),))),
                           free[:j]+free[j+1:], mu, path[:j]+suffix), amp*factor
                else:
                    rest[p, (p,) + suffix] += amp*factor
        partial = rest
    for (token, suffix), amp in partial.items():
        base = remove_row(remove_row(mu, token), token)
        yield (edges, (x,) + free, base, (token,) + suffix), amp


def peel(shape, suffix):
    state = {((), (), shape, ()): 1.0}
    for i, row in enumerate(reversed(suffix), 1):
        updated = defaultdict(float)
        for key, amp in state.items():
            for dest, factor in expose(sum(shape)-i, row, *key):
                updated[dest] += amp*factor
        state = updated
    return state


def hahn(n, a, b):
    """Orthonormal Hahn functions with Q_y(0) positive. Small n only."""
    weights = [prod((a+j)/j for j in range(1, t+1)) *
               prod((b+j)/j for j in range(1, n-t+1)) for t in range(n+1)]
    m = np.zeros((n+1, n+1))
    for y in range(n+1):
        for t in range(n+1):
            f = term = 1.
            for j in range(min(y, t)):
                term *= (j-y)*(y+a+b+1+j)*(j-t)/((j+a+1)*(j-n)*(j+1))
                f += term
            m[y,t] = sqrt(weights[t])*f
        m[y] /= np.linalg.norm(m[y])
    return m


def beta_generator(n, a, b):
    """Lower triangular entries of (d_beta H) H^T, then skew-complete."""
    s = a+b
    z = np.zeros((n+1, n+1))
    for m in range(n):
        ratio = 1.
        for i in range(m+1, n+1):
            j = i-1
            ratio *= ((2*j+s+3)*(j+a+1)*(j+1)*(n-j) /
                      ((2*j+s+1)*(j+b+1)*(j+s+1)*(n+j+s+2)))
            z[i,m] = ((-1)**(i-m)*sqrt(ratio)*(2*m+s+1) /
                      (2*(i-m)*(i+m+s+1)))
    return z-z.T


@lru_cache(maxsize=None)
def pair_frame(l, mag):
    """Rows in increasing spin, columns in increasing minority-pair count."""
    a = abs(mag)
    n, p = divmod(l-a, 2)
    h = hahn(n, a, p-.5)
    return h * np.fromfunction(lambda y, t: (-1.)**(y+n-t), h.shape)


def spin_step(j2, m2, bit, row):
    # Twice-spin coordinates for an ordered singleton.
    if row == 1:
        return sqrt((j2+(1-2*bit)*m2+2)/(2*(j2+1)))
    if row == 2:
        return (2*bit-1)*sqrt((j2-(1-2*bit)*m2)/(2*(j2+1)))
    raise ValueError('prefix has more than two rows')


def orbit_analysis(shape, suffix, a, b):
    """From compressed Young label to uniform matching orbits, a zeros and b ones."""
    out = defaultdict(float)
    for (edges, free, mu, path), amp in peel(shape, suffix).items():
        assert len(mu) <= 2
        l = sum(mu)//2
        j = (mu+(0,))[0]-l
        # Enumerating here checks the amplitudes of inverse spin steps.
        for index in range(1 << len(path)):
            bits = tuple((index >> i) & 1 for i in range(len(path)))
            mag = a-len(bits)+sum(bits)-l
            if abs(mag) > j:
                continue
            j2, m2 = 2*j, 2*mag
            factor = amp
            for row, bit in zip(path, bits, strict=True):
                factor *= spin_step(j2, m2, bit, row)
                if not factor:
                    break
                j2 += 3-2*row
                m2 += 1-2*bit
            if not factor:
                continue
            assert m2 == a-b
            y = (j-abs(mag))//2
            for t, h in enumerate(pair_frame(l, mag)[y]):
                key = edges, tuple(zip(free, bits)), t+max(0, -mag)
                out[key] += factor*h
    return out


def orbit_key(matching, a, b):
    u = a+b
    edges = tuple((i, j) for i, j in matching if i >= u)
    singles = tuple(sorted((j, int(i >= a)) for i, j in matching if i < u <= j))
    return edges, singles, sum(a <= i < j < u for i, j in matching)



def short_product(mu, endpoint):
    """Dense time-cut product on nonempty bases, including all launch columns."""
    if __package__:
        from .induction_swaps import (Ray, apply_cut, block, cuts, decode,
                                      successor, swaps_at_cut, terminal)
        from .streaming_induction import addable_rows, tableau_contents
    else:
        from induction_swaps import (Ray, apply_cut, block, cuts, decode,
                                     successor, swaps_at_cut, terminal)
        from streaming_induction import addable_rows, tableau_contents

    def extend(shape, path):
        if shape == endpoint:
            yield tableau_contents(path)
        else:
            for r in addable_rows(shape):
                if r <= len(endpoint) and (r > len(shape) or shape[r-1] < endpoint[r-1]):
                    yield from extend(add_row(shape, r), path+(r,))

    base = tuple(i for i, n in enumerate(mu, 1) for _ in range(n))
    b, u = len(base), sum(endpoint)+1
    free = tuple(range(u, u+u-b))
    rays, launch = [], {}
    for w in extend(mu, base):
        rows = decode(w)[1]
        for t in range(b, u):
            xs, ys, matrix = block(w[:t])
            start = len(rays)
            rays.extend(Ray(t, w, x) for x in xs)
            for col, y in enumerate(ys):
                if y is None:
                    src = (((u-1, free[t-b]),), free[:t-b]+free[t-b+1:], mu, rows[b:])
                elif y not in w[b:t]:
                    r = next(r for r, n in enumerate(mu, 1) if n-r == y)
                    nu = remove_row(remove_row(mu, r), r)
                    src = ((), (u-1,)+free, nu, (r,)+rows[b:t]+(r,)+rows[t:])
                else:
                    continue
                assert src not in launch
                launch[src] = (start, matrix[:, col])
    state = np.zeros((len(rays), len(launch)))
    for j, (start, vector) in enumerate(launch.values()):
        state[start:start+len(vector), j] = vector
    for cut in cuts(b, u):
        state = apply_cut(state, swaps_at_cut(rays, *cut))

    exits = {}
    for i, ray in enumerate(rays):
        if successor(ray) is not None:
            np.testing.assert_allclose(state[i], 0, atol=3e-14)
            continue
        end = terminal(ray)
        shape, rows = end.endpoint, end.word
        last = next(r for r, n in enumerate(shape, 1)
                    if r > len(endpoint) or n > endpoint[r-1])
        key = last, rows[b:]
        assert key not in exits
        exits[key] = i
    assert len(exits) == len(launch) > 0
    direct = np.zeros((len(exits), len(launch)))
    cols = {key: i for i, key in enumerate(launch)}
    for i, (t, path) in enumerate(exits):
        for key, value in expose(u-1, t, (), free, mu, path):
            direct[i, cols[key]] += value
    return state[list(exits.values())], direct
