"""Dense checks of physical channel scores and arbitrary arrow phases."""
from functools import lru_cache
from itertools import permutations, product
from math import factorial, sqrt

import numpy as np

from . import merge_telescope as tel
from .frame_tree import merges
from .merge_crystal import inverse_rsk
from .square_recoupling import action, density, words


def translations(m, cut):
    for a, b in product(permutations(range(cut)), permutations(range(cut, m))):
        yield a+b


def twirl(trial, m, a, c):
    """Four separate uniform translations, without any Fourier coordinates."""
    group = list(permutations(range(m)))
    index = {w: j for j, w in enumerate(group)}
    result = np.zeros_like(trial)
    count = 0
    for left, right in product(translations(m, c), translations(m, a)):
        idx = [index[tuple(left[w[i]] for i in right)] for w in group]
        result += trial[np.ix_(idx, idx)]
        count += 1
    return result/count


@lru_cache(None)
def trial(m, a, c):
    """A deliberately non-equivariant unitary, changing phases and mixing words."""
    op = tel.physical(m, a, c, "phase")
    if a in (0, m) or c in (0, m):
        return op
    rng = np.random.default_rng(91*m+7*a+c)
    op = op*np.exp(1j*rng.normal(size=len(op))*.53)[:, None]
    n = len(op)//2
    first, last = op[:n].copy(), op[n:].copy()
    op[:n] = .8*first-.6*last
    op[n:] = .6*first+.8*last
    return op


@lru_cache(None)
def averaged(m, a, c):
    return twirl(trial(m, a, c), m, a, c)


@lru_cache(None)
def frames(m, a, c):
    """Maps (margin, arrow) to matrices of input and output carrier columns."""
    result = {}
    for key, (ins, outs, x, k) in tel.blocks(m, a, c, "phase").items():
        r, s, h, b = key
        basis = []
        for t, _, _ in outs:
            left = tel._embedding(s, h, t)
            right = tel._embedding(r, b, t)
            basis.append(sqrt(density(t))*np.stack([
                (left.T @ action((), t, w) @ right).ravel()
                for w in permutations(range(m))
            ]))
        for i, inp in enumerate(ins):
            source = np.einsum("o,owd->wd", x[:, i], basis)
            target = np.einsum("o,owd->wd", k[:, i], basis)
            result[key, inp] = source, target
    return result


def score(w, a, c):
    m = len(w)
    if a in (0, m) or c in (0, m):
        return 1.
    key, inp, _ = tel._arrow(w, a, c)
    src, dst = frames(m, a, c)[key, inp]
    return np.vdot(dst, trial(m, a, c) @ src)/src.shape[1]


def _active(w, pos, val):
    i, b, end = pos
    j, d, stop = val
    slots = [h for h in range(i, end) if j <= w[h] < stop]
    letters = sorted(w[h] for h in slots)
    a = sum(h < b for h in slots)
    c = sum(x < d for x in letters)
    return slots, letters, a, c


def _apply(u, pos, val, op):
    group = list(permutations(range(5)))
    index = {w: j for j, w in enumerate(group)}
    seen = set()
    out = np.empty_like(u)
    for w in group:
        if w in seen:
            continue
        slots, letters, a, c = _active(w, pos, val)
        idx = []
        for labels in permutations(letters):
            v = list(w)
            for j, x in zip(slots, labels, strict=True):
                v[j] = x
            seen.add(tuple(v))
            idx.append(index[tuple(v)])
        out[idx] = op(len(slots), a, c) @ u[idx]
    return out


def layer():
    """At the final position split, test the two value children simultaneously."""
    def ideal(m, a, c):
        return tel.physical(m, a, c, "phase")

    nodes = list(merges(0, 5, True))
    root = nodes[-1]
    children = [nodes[0], nodes[-2]]
    prefix = np.eye(factorial(5), dtype=complex)
    for pos, val in product(nodes[:-1], nodes):
        prefix = _apply(prefix, pos, val, ideal)
    prefix = _apply(prefix, root, nodes[1], ideal)
    exact, actual = prefix, prefix
    for val in children:
        exact = _apply(exact, root, val, ideal)
        actual = _apply(actual, root, val, averaged)
    predicted = []
    for w in permutations(range(5)):
        z = 1.
        for val in children:
            slots, letters, a, c = _active(w, root, val)
            z *= score(tuple(letters.index(w[h]) for h in slots), a, c)
        predicted.append(z)
    return np.sum(exact.conj()*actual, axis=0), np.array(predicted)


def sign_matrix(shape):
    """Unmatched phase at the square for the first two positions and values."""
    tabs = words((), shape)
    return np.array([[-1. if inverse_rsk(p, q)[:2] == (0, 1) else 1.
                      for q in tabs] for p in tabs])


def purity(matrix):
    d = len(matrix)
    gram = (matrix @ matrix.conj().T)/d**2
    return np.vdot(gram, gram).real
