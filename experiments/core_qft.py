"""Finite two-index split using initial singletons and a regrouped seed."""

from collections import defaultdict
from functools import lru_cache

if __package__:
    from .hook_recursion import _chain_basis, _counts, _unit, forward, inverse
    from .pieri_stream import transpose
    from .streaming_induction import tableaux, shape_of_word
else:
    from hook_recursion import _chain_basis, _counts, _unit, forward, inverse
    from pieri_stream import transpose
    from streaming_induction import tableaux, shape_of_word


@lru_cache(maxsize=None)
def core_seed(shape, a, b):
    tail = tuple(n-b for n in shape[a:] if n > b)
    p = tableaux(tail)[0]
    runs = [(1, 1)]*len(p)
    chain = [shape_of_word(p[:i+1]) for i in range(len(p))]
    for i in reversed(range(a)):
        length = max(0, shape[i]-b) if i < len(shape) else 0
        runs.append((length, 1))
        if length:
            tail = (length,) + tail
        chain.append(tail)
    cols = transpose(shape)
    for j in reversed(range(b)):
        height = cols[j] if j < len(cols) else 0
        runs.append((height, -1))
        if height:
            tail = transpose((height,) + transpose(tail))
        chain.append(tail)
    assert tail == shape
    return tuple(runs), tuple(chain), len(p)


def regroup(runs_l, runs_r, a, b):
    """New letter j denotes old letter order[j]. Expand the same order to sites."""
    d = a+b
    l, r = len(runs_l), len(runs_r)
    runs = runs_l + runs_r
    order = (*range(l-d), *range(l, l+r-d), *range(l-d, l), *range(l+r-d, l+r))
    sites = tuple(i for i, (size, _) in enumerate(runs) for _ in range(size))
    positions = tuple(sorted(range(len(sites)), key=lambda i: order.index(sites[i])))
    return tuple(runs[i] for i in order), order, positions


def reorder(word, signs, positions):
    parity = sum(signs[word[i]] < 0 and word[i] == word[j] and j > i
                 for t, i in enumerate(positions) for j in positions[:t])
    return tuple(word[i] for i in positions), (-1)**parity


@lru_cache(maxsize=None)
def split_image(shape, p, a, b):
    runs, copy, _ = core_seed(shape, a, b)
    signs = tuple(sign for _, sign in runs)
    mid = sum(shape)//2
    split = defaultdict(float)
    for y, amp in inverse(runs, copy, p).items():
        left, right = y[:mid], y[mid:]
        for (u, i), x in forward(left, signs).items():
            for (v, j), z in forward(right, signs).items():
                split[_counts(left, signs), u, i, _counts(right, signs), v, j] += amp*x*z

    def replace(hist, chain, child):
        new_runs, new_chain, _ = core_seed(child, a, b)
        for q, c in _chain_basis(new_runs)[new_chain].items():
            for y, w in inverse(hist, chain, q).items():
                yield y, w*c

    words = defaultdict(float)
    for (hl, u, i, hr, v, j), amp in _unit(split).items():
        mu, nu = u[-1], v[-1]
        _, _, perm = regroup(core_seed(mu, a, b)[0], core_seed(nu, a, b)[0], a, b)
        for l, c in replace(hl, u, mu):
            for r, e in replace(hr, v, nu):
                y, sign = reorder(l+r, signs, perm)
                words[mu, i, nu, j, y] += amp*c*e*sign
    restored = defaultdict(float)
    for (mu, i, nu, j, y), amp in _unit(words).items():
        for (other, t), c in forward(y, signs).items():
            restored[mu, i, nu, j, other, t] += amp*c
    out = defaultdict(float)
    for (mu, i, nu, j, other, t), amp in _unit(restored).items():
        assert other == copy
        left, _, r0 = core_seed(mu, a, b)
        right, _, r1 = core_seed(nu, a, b)
        assert r0+r1 <= core_seed(shape, a, b)[2]
        merged, _, _ = regroup(left, right, a, b)
        for chain, vector in _chain_basis(merged).items():
            if t in vector:
                out[mu, i, nu, j, chain] += amp*vector[t]
    return _unit(out)


@lru_cache(maxsize=2048)
def core_inverse(shape, p, q, a, b):
    if sum(shape) <= 1:
        return {tuple(range(1, sum(shape)+1)): 1.}
    split = defaultdict(float)
    for (mu, i, nu, j, chain), amp in split_image(shape, p, a, b).items():
        rl = core_seed(mu, a, b)[0]
        rr = core_seed(nu, a, b)[0]
        runs, order, _ = regroup(rl, rr, a, b)
        for y, c in inverse(runs, chain, q).items():
            word = tuple(order[k] for k in y)
            f = tuple(int(k >= len(rl)) for k in word)
            l = tuple(k for k in word if k < len(rl))
            r = tuple(k-len(rl) for k in word if k >= len(rl))
            for (u, ql), x in forward(l, tuple(s for _, s in rl)).items():
                for (v, qr), z in forward(r, tuple(s for _, s in rr)).items():
                    split[f, mu, i, u, ql, nu, j, v, qr] += amp*c*x*z
    out = defaultdict(float)
    for (f, mu, i, u, ql, nu, j, v, qr), amp in _unit(split).items():
        assert u == core_seed(mu, a, b)[1]
        assert v == core_seed(nu, a, b)[1]
        for g, x in core_inverse(mu, i, ql, a, b).items():
            for h, z in core_inverse(nu, j, qr, a, b).items():
                it = (iter(g), iter(t+len(g) for t in h))
                out[tuple(next(it[k]) for k in f)] += amp*x*z
    return _unit(out)
