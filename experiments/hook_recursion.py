"""Dense reference for the fat-hook inverse QFT by one-sided reseeding.

Only the signed Pieri stream, signed-chain expansion, and smaller recursive
calls are used. No group Fourier matrices or LR coefficients are inputs.
States discarded by the proposed cleanup are checked explicitly. A nonzero
real t selects the Hecke transform with the same Young labels.
"""

from collections import defaultdict
from functools import lru_cache
from itertools import permutations

import numpy as np

if __package__:
    from .double_pieri import chains
    from .pieri_stream import stream_column
else:
    from double_pieri import chains
    from pieri_stream import stream_column


@lru_cache(maxsize=None)
def seed(shape, a, b):
    """Fixed alphabet. Its canonical signed chain represents phase * word."""
    if a < 0 or b < 0 or not a + b or (len(shape) > a and shape[a] > b):
        raise ValueError("shape outside the specified hook")
    rows = shape[:a] + (0,) * max(0, a - len(shape))
    cols = tuple(sum(width >= j for width in shape[a:]) for j in range(1, b+1))
    runs = tuple((w, 1) for w in rows) + tuple((h, -1) for h in cols)
    chain, word = [], []
    part = []
    for i, width in enumerate(rows):
        if width:
            part.append(width)
            word.extend([i+1] * width)
        chain.append(tuple(part))
    for height in cols:
        for i in range(a, a + height):
            if i == len(part):
                part.append(0)
            part[i] += 1
            word.append(i+1)
        chain.append(tuple(part))
    assert chain[-1] == shape
    phase = (-1)**sum(h*(h-1)//2 for h in cols)
    return runs, tuple(chain), tuple(word), phase


def _nonzero(state):
    return {key: x for key, x in state.items() if abs(x) > 1e-14}


def _unit(state):
    assert abs(sum(abs(x)**2 for x in state.values()) - 1.) < 2e-12
    return _nonzero(state)


@lru_cache(maxsize=8192)
def forward(y, signs, t=0.):
    """A signed word -> (image chain, standard domain tableau) column."""
    state = {((), ()): 1.}
    for k, sign in enumerate(signs):
        prefix = [letter for letter in y if letter <= k]
        subset = tuple(i for i, letter in enumerate(prefix, 1) if letter == k)
        after = defaultdict(float)
        for (chain, p), amp in state.items():
            for (end, q), w in stream_column(p, subset, sign, t).items():
                after[chain+(end,), q] += amp*w
        state = _nonzero(after)
    return _unit(state)


@lru_cache(maxsize=512)
def _transpose(runs, t=0.):
    labels = tuple(k for k, (size, _) in enumerate(runs) for _ in range(size))
    result = defaultdict(dict)
    signs = tuple(s for _, s in runs)
    for y in sorted(set(permutations(labels))):
        for key, amp in forward(y, signs, t).items():
            result[key][y] = amp
    return result


def inverse(runs, chain, p, t=0.):
    return _transpose(runs, t)[chain, p]


def _counts(y, signs):
    return tuple((y.count(k), s) for k, s in enumerate(signs))


@lru_cache(maxsize=512)
def reseed(shape, p, a, b, t=0.):
    """Save both irrep indices. Check that the full parent copy is restored."""
    runs, copy, _, _ = seed(shape, a, b)
    signs = tuple(s for _, s in runs)
    mid = sum(shape)//2
    split = defaultdict(float)
    for y, amp in inverse(runs, copy, p, t).items():
        l, r = y[:mid], y[mid:]
        for (u, i), x in forward(l, signs, t).items():
            for (v, j), z in forward(r, signs, t).items():
                split[_counts(l, signs), u, i, _counts(r, signs), v, j] += amp*x*z
    # The chain labels u,v stay untouched. Change only the standard indices.
    merged = defaultdict(float)
    for (rl, u, i, rr, v, j), amp in _unit(split).items():
        mu, nu = u[-1], v[-1]
        _, _, il, sl = seed(mu, a, b)
        _, _, jr, sr = seed(nu, a, b)
        for l, x in inverse(rl, u, il, t).items():
            for r, z in inverse(rr, v, jr, t).items():
                merged[mu, i, nu, j, l+r] += amp*sl*sr*x*z
    out = defaultdict(float)
    for (mu, i, nu, j, y), amp in _unit(merged).items():
        for (other_copy, word), weight in forward(y, signs, t).items():
            out[mu, i, nu, j, other_copy, word] += amp*weight
    result = {}
    for (mu, i, nu, j, other_copy, word), amp in _unit(out).items():
        assert other_copy == copy
        result[mu, i, nu, j, word] = amp
    return result


@lru_cache(maxsize=512)
def compressed(shape, p, a, b, t=0.):
    """Apply the inverse embedding of the concatenated seed runs."""
    out = defaultdict(float)
    for (mu, i, nu, j, word), amp in reseed(shape, p, a, b, t).items():
        runs = seed(mu, a, b)[0] + seed(nu, a, b)[0]
        for chain, vector in _chain_basis(runs, t).items():
            if word in vector:
                out[mu, i, nu, j, chain] += amp*vector[word]
    return _unit(out)


@lru_cache(maxsize=128)
def _chain_basis(runs, t=0.):
    return chains(runs, t)


def split_column(shape, p, q, a, b, t=0.):
    """Consume the parent shape and verify every child copy before erasure."""
    width = a+b
    out = defaultdict(float)
    for (mu, i, nu, j, chain), amp in compressed(shape, p, a, b, t).items():
        runs = seed(mu, a, b)[0] + seed(nu, a, b)[0]
        signs = tuple(s for _, s in runs[:width])
        for y, w in inverse(runs, chain, q, t).items():
            f = tuple(int(k >= width) for k in y)
            l = tuple(k for k in y if k < width)
            r = tuple(k-width for k in y if k >= width)
            for (u, ql), x in forward(l, signs, t).items():
                for (v, qr), z in forward(r, signs, t).items():
                    out[f, mu, i, u, ql, nu, j, v, qr] += amp*w*x*z
    result = {}
    for (f, mu, i, u, ql, nu, j, v, qr), amp in _unit(out).items():
        assert u == seed(mu, a, b)[1] and v == seed(nu, a, b)[1]
        result[f, mu, i, ql, nu, j, qr] = amp
    return result


@lru_cache(maxsize=1024)
def inverse_column(shape, p, q, a, b, t=0.):
    """The actual recursive algorithm on a Fourier basis input."""
    seed(shape, a, b)
    if sum(shape) <= 1:
        return {tuple(range(1, sum(shape)+1)): 1.}
    out = defaultdict(float)
    for (f, mu, i, ql, nu, j, qr), amp in split_column(shape, p, q, a, b, t).items():
        for g, x in inverse_column(mu, i, ql, a, b, t).items():
            for h, z in inverse_column(nu, j, qr, a, b, t).items():
                it = (iter(g), iter(t+len(g) for t in h))
                out[tuple(next(it[k]) for k in f)] += amp*x*z
    return _unit(out)


def inverse_matrix(labels, a, b, t=0.):
    n = sum(labels[0][0])
    group = tuple(permutations(range(1, n+1)))
    data = np.zeros((len(group), len(labels)))
    where = {g: i for i, g in enumerate(group)}
    for j, (shape, p, q) in enumerate(labels):
        for g, amp in inverse_column(shape, p, q, a, b, t).items():
            data[where[g], j] = amp
    return data
