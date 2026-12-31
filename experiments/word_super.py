"""Finite reference for turning an ordinary rectangular word to the opposite sign.

Explicit tableaux realize an ideal homogeneous reset for the small checks only.
"""

from collections import defaultdict
from functools import lru_cache
from itertools import permutations
from math import factorial, sqrt

from .hook_recursion import forward, inverse, seed
from .pieri_stream import transpose


def crossing_sign(word):
    return (-1)**sum(y > x for i, x in enumerate(word) for y in word[:i])


@lru_cache(maxsize=1000)
def highest(shape, p, sign):
    if not shape:
        return {(): 1.}
    a, b = (len(shape), 0) if sign == 1 else (0, shape[0])
    runs, chain, _, _ = seed(shape, a, b)
    return inverse(runs, chain, p)


def reset(state, names, sign, height, width):
    """Compress one contiguous subword, with its placement held fixed."""
    out = defaultdict(float)
    for (word, history), v in state.items():
        for (chain, p), weight in forward(word, (sign,)*names).items():
            shape = chain[-1]
            for y, b in highest(shape, p, sign).items():
                out[y, history+(chain,)] += v*weight*b
    cleaned = {key: amp for key, amp in out.items() if abs(amp) > 1.e-11}
    for (_, history), _ in cleaned.items():
        shape = history[-1][-1]
        if not shape:
            continue
        ordinary = shape if sign == 1 else transpose(shape)
        assert len(ordinary) <= width and ordinary[0] <= height
    return cleaned


def turn(state, names, width, source):
    """Coherent letter tree. The reveal of a placement is undone at its join."""
    def tree(state, count):
        if count == 1:
            out = defaultdict(float)
            for (word, history), v in state.items():
                assert len(word) <= width
                for y in permutations(range(len(word))):
                    sign = 1 if source == 1 else crossing_sign(y)
                    out[y, history] += v*sign/sqrt(factorial(len(y)))
            return out
        cut = count//2
        left = defaultdict(float)
        for (word, history), v in state.items():
            mask = tuple(k < cut for k in word)
            a = tuple(x for x in word if x < cut)
            b = tuple(x-cut for x in word if x >= cut)
            left[a, ((mask, b, history),)] += v
        right = defaultdict(float)
        for (a, h), v in tree(left, cut).items():
            mask, b, history = h[0]
            right[b, ((mask, a, history+h[1:]),)] += v
        fused = defaultdict(float)
        for (b, h), v in tree(right, count-cut).items():
            mask, a, history = h[0]
            i, j = iter(a), iter(b)
            word = tuple(next(i) if s else next(j)+width for s in mask)
            fused[word, history+h[1:]] += v
        return reset(fused, 2*width, -source, count, width)

    return tree({(word, ()): v for word, v in state.items()}, names)


def overlap(state, columns):
    return sum(x*columns.get(k, 0.) for k, x in state.items())


def recover_history(state, table):
    out = defaultdict(float)
    for (word, h), v in state.items():
        out[h] += v*table.get(word, 0.)
    return dict(out)
