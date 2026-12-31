"""Small reference for the long-row compression of the skew fork.

Use the ordinary strip and the explicit rank-one JM formula in the small
space. Compare with the independent singleton transport on every skew path.
"""
from math import prod, sqrt

import numpy as np

from . import mark_continuation as mc, merge_marked as mm, merge_charge as charge
from . import square_recoupling as sr


def interlaces(a, t):
    return all((a[i] if i < len(a) else 0) >= x for i, x in enumerate(t[1:]))


def compressed_paths(a, t, r):
    """Names are the strip endpoint and the remaining singleton rows."""
    paths = set()
    for word in sr.words(a, t):
        nu = mc._prefixes(a, word[:r])[0][-1]
        if interlaces(a, nu):
            paths.add((nu, word[r:]))
    return tuple(sorted(paths))


def last_weight(a, gamma, x):
    """Probability of the last box from the separate row intervals."""
    if not interlaces(a, gamma):
        return 0.
    intervals = [((a[i] if i < len(a) else 0)-i, row-i-1)
                 for i, row in enumerate(gamma) if row > (a[i] if i < len(a) else 0)]
    return prod(hi-lo+1 if hi == x else (x-lo+1)/(x-hi)
                for lo, hi in intervals)/(sum(gamma)-sum(a))


def compressed_jm(a, paths, r):
    """Ordinary mark JM restricted to a symmetric prefix of r marks."""
    if not paths[0][1]:
        return []
    n = len(paths)
    first = -np.eye(n)
    groups = {}
    for i, (nu, w) in enumerate(paths):
        s, c = mc._prefixes(nu, w[:1])
        weight = last_weight(a, s[1], c[0])
        groups.setdefault((s[1], w[1:]), np.zeros(n))[i] = sqrt(weight)
    for v in groups.values():
        first += (r+1)*np.outer(v, v)
    result = [first]
    index = {item: i for i, item in enumerate(paths)}
    for j in range(1, len(paths[0][1])):
        swap = np.zeros_like(first)
        for i, (nu, word) in enumerate(paths):
            c = mc._prefixes(nu, word)[1]
            z = 1/(c[j]-c[j-1])
            swap[i, i] = z
            if abs(z) < 1:
                other = word[:j-1]+(word[j], word[j-1])+word[j+1:]
                swap[index[nu, other], i] = sqrt(1-z*z)
        result.append(swap @ result[-1] @ swap+swap)
    return result


def compression(a, t, r, g=0.):
    """Independent positive spherical vector from all adjacent generators."""
    paths = sr.words(a, t)
    groups = compressed_paths(a, t, r)
    generators = sr.generators(a, t)
    result = np.zeros((len(paths), len(groups)))
    c = np.array([mc._prefixes(a, w)[1] for w in paths])
    for col, (nu, suffix) in enumerate(groups):
        idx = [i for i, w in enumerate(paths)
               if w[r:] == suffix and mc._prefixes(a, w[:r])[0][-1] == nu]
        h = np.zeros((len(idx), len(idx)))
        for j, op in enumerate(generators[:r-1]):
            s = op[np.ix_(idx, idx)]
            gaps = np.diag(c[idx, j+1]-c[idx, j])
            h += mc.hecke_on_ordinary(s, gaps, g) if g else s
        _, v = np.linalg.eigh(h)
        result[idx, col] = abs(v[:, -1])
    return result


def compressed_fork(a, t, r, g, *, keep_prefix=True):
    paths = compressed_paths(a, t, r)
    ops = compressed_jm(a, paths, r)
    if keep_prefix:
        prefix = np.prod([mm.edge(g, (i,), i) for i in range(r)])
        out = np.diag([prefix*charge.strip_phase(a, nu, 1, g) for nu, _ in paths])
    else:
        out = np.eye(len(paths), dtype=complex)
    seq = [mc._prefixes(nu, w) for nu, w in paths]
    for j, jm in enumerate(ops):
        y = np.array([c[j] for _, c in seq])
        left = np.array([mm.edge(g, shapes[j], c[j]) for shapes, c in seq])
        d, u = np.linalg.eigh(jm)
        angle = (u*np.array([np.angle(mm.edge(g, (r,), x)) for x in np.rint(d)])) @ u.T
        for prev in ops[:j]:
            d, u = np.linalg.eigh(jm-prev)
            z = np.rint(d)
            angle += .5*(u*(mm.h(g,z-1)+mm.h(g,z+1)-2*mm.h(g,z))) @ u.T
        d, u = np.linalg.eigh(angle)
        inv = (u*np.exp(-1j*d)) @ u.T
        out = inv @ mm.associator(g, -np.diag(y), jm) @ (left[:, None]*out)
    return out


def fixed_columns(a, b, t, g):
    """Small dense version of the compressed source, projection and polar."""
    from .merge_gauge import rsk

    r = b[0]
    reference = tuple(i for i, length in enumerate(b, 1) for _ in range(length))
    x = mc._prefixes((), reference)[1]
    paths = compressed_paths(a, t, r)
    source = []
    for w in sr.words(a, t):
        # Insert the labels in bottom-to-top, left-to-right order.
        if rsk(sorted(range(len(w)), key=lambda j: -w[j]))[0] == reference:
            nu = mc._prefixes(a, w[:r])[0][-1]
            source.append(paths.index((nu, w[r:])))
    assert len(set(source)) == len(source)
    block = compressed_fork(a, t, r, g, keep_prefix=False)[:, source]
    for c, jm in zip(x[r:], compressed_jm(a, paths, r), strict=True):
        d, u = np.linalg.eigh(jm)
        v = u[:, np.abs(d-c) < 1e-8]
        block = v @ (v.T @ block)
    left, svals, right = np.linalg.svd(block, full_matrices=False)
    return compression(a, t, r) @ left @ right, svals
