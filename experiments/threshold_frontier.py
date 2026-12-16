"""Exact Pieri and small matching-frame calculations for point-code transcripts."""
from collections import defaultdict
from fractions import Fraction
from itertools import permutations
from math import factorial, prod, sqrt

import numpy as np

if __package__:
    from .plancherel_path import dim, shapes
    from .streaming_induction import shape_of_word
    from .threshold_geometry import crossing, labels, matching_basis
else:
    from plancherel_path import dim, shapes
    from streaming_induction import shape_of_word
    from threshold_geometry import crossing, labels, matching_basis


def durfee(shape):
    return sum(length > i for i, length in enumerate(shape))


def pieri(hist):
    """Multiplicity of each prefix shape in the fixed-content word module."""
    result = {(): 1}
    size = 0
    for count in hist:
        size += count
        new = defaultdict(int)
        for large in shapes(size):
            for small, mult in result.items():
                if len(small) <= len(large) <= len(small)+1 and all(
                        large[i] >= u >= (large+(0,))[i+1] for i, u in enumerate(small)):
                    new[large] += mult
        result = new
    return dict(result)


def prefix_law(n, d):
    hist = tuple(len(range(i, n, d)) for i in range(d))
    size = factorial(n)//prod(factorial(h) for h in hist)
    return {s: Fraction(dim(s)*b, size) for s, b in pieri(hist).items()}


def transcript_vectors(n, d):
    ms, frame = matching_basis(n)
    groups = defaultdict(list)
    for pi in permutations(range(n)):
        transcript = tuple(pi.index(i) % d for i in range(n))
        groups[transcript].append(ms.index(crossing(pi)))
    return {x: frame[:, ids].sum(axis=1)/sqrt(len(ids)) for x, ids in groups.items()}


def projected_law(n, vector):
    out = defaultdict(float)
    for (_, word), value in zip(labels(n), vector, strict=True):
        out[shape_of_word(word[:n])] += abs(value)**2
    return dict(out)


def threshold_block(k, z):
    matches, frame = matching_basis(k)
    f = np.array([sum((i & j & 1) for i, j in m) >= z for m in matches])
    return (frame * f) @ frame.T
