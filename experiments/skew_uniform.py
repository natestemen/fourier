"""Small-matrix checks for the uniform equal-sign exchange proposal."""

from itertools import product
from math import cos, floor, log2, pi, prod, sin, sqrt

import numpy as np
from scipy.linalg import expm

if __package__:
    from .square_batch import coefficient, generator
else:
    from square_batch import coefficient, generator


def blocks(x, length):
    return sorted({u // length for u in x})


def field(x, length, state, block, target=None):
    if target is None:
        target = block * length
    return 0.5 * sum(
        log2(1 + (1 if (state >> j) & 1 else -1) / (target - y))
        for j, y in enumerate(x)
        if abs(y // length - block) > 1
    )


def fields(x, length, state):
    return [field(x, length, state, b) for b in blocks(x, length)]


def envelope(x, state, site):
    omitted = [j for j, y in enumerate(x) if abs(y - x[site]) == 1]
    return coefficient(x, state, site, omitted)


def label_vector(value):
    start = floor(value)
    angle = pi * (value - start) / 2
    return {start: cos(angle), start + 1: sin(angle)}


def labels(x, length, state):
    items = [label_vector(q) for q in fields(x, length, state)]
    return {label: prod(u[i] for u, i in zip(items, label))
            for label in product(*items)}


def telescoped(first, second):
    """Expand a difference of product states one factor at a time."""
    result = {}
    left = [label_vector(w) for w in first]
    right = [label_vector(w) for w in second]
    for p in range(len(left)):
        local = {k: left[p].get(k, 0) - right[p].get(k, 0)
                 for k in set(left[p]) | set(right[p])}
        factors = right[:p] + [local] + left[p + 1:]
        for label in product(*factors):
            val = prod(u[i] for u, i in zip(factors, label))
            result[label] = result.get(label, 0) + val
    return result


def clipped_generator(x, length, label, margin, sites=None):
    """Use the C² cutoff, for an optional subset of the single-site terms."""
    lab = dict(zip(blocks(x, length), label))
    h = generator(x, sites)
    for state in range(len(h)):
        for i, site in enumerate(x):
            b = site // length
            q = field(x, length, state, b, site)
            y = min(1.0, max(0.0, q-lab[b]-margin))
            h[state ^ (1 << i), state] *= 1-y**3*(10-15*y+6*y**2)
    return h


def label_slices(x, length):
    """Build W one diagonal slice at a time. Tight margin stresses off-label states."""
    rows = [labels(x, length, z) for z in range(1 << len(x))]
    active = {label for row in rows for label, value in row.items() if value != 0}
    margin = max(
        field(x, length, z, x[i] // length, x[i])-label[k]
        for z, row in enumerate(rows)
        for label, value in row.items() if value != 0
        for i in range(len(x))
        for k in (blocks(x, length).index(x[i] // length),)
    )
    for label in sorted(active):
        diagonal = np.array([row.get(label, 0.0) for row in rows])
        yield label, diagonal, clipped_generator(x, length, label, margin + 1e-12)


def integral_check(x, length, time):
    """Evaluate the exact Duhamel integral by independent quadrature."""
    h = generator(x)
    direct = expm(-1j*time*h)
    main = np.zeros_like(direct)
    correction = np.zeros_like(main)
    nodes, weights = np.polynomial.legendre.leggauss(12)
    samples = [(time*(u+1)/2, time*w/2) for u, w in zip(nodes, weights)]
    evolution = [(t, w, expm(-1j*t*h)) for t, w in samples]
    clipped = 0.0
    for _, diagonal, k in label_slices(x, length):
        defect = k*diagonal[None, :]-diagonal[:, None]*h
        clipped = max(clipped, np.linalg.norm(h-k))
        main += diagonal[:, None]*expm(-1j*time*k)*diagonal[None, :]
        for t, w, unitary in evolution:
            term = expm(-1j*(time-t)*k) @ defect @ unitary
            correction += 1j*w*diagonal[:, None]*term
    return direct, main, correction, clipped


def commutator_coefficients(terms, pivots):
    """Compute the scalar on each XOR output by successive finite differences."""
    size = len(terms[0])
    states = np.arange(size)
    mask = 1 << pivots[0]
    f = terms[pivots[0]][states ^ mask, states]
    for i in pivots[1:]:
        g = terms[i][states ^ (1 << i), states]
        f = g*(f[states ^ (1 << i)]-f)-f*(g[states ^ mask]-g)
        mask ^= 1 << i
    result = np.zeros((size, size))
    result[states ^ mask, states] = f
    return result



def taper(x, length, strong):
    """A common spatial taper for both sums in the commutator."""
    def distance(site):
        return min((max(0, k*length-site, site-((k+1)*length-1))
                    for k in strong), default=length)
    return [max(0., 1-distance(y)/length) for y in x]


def local_envelope(x, length, ell, state, index):
    """Near product with both unit-gap and far sites omitted."""
    b = x[index]//length
    omitted = [j for j, y in enumerate(x)
               if abs(y//length-b) > 1 or abs(y-x[index]) == 1]
    return 2.**ell*coefficient(x, state, index, omitted)



# Independent finite calculation for §9. The virtual prefix is never built.
from collections import defaultdict
from functools import lru_cache

if __package__:
    from .double_pieri import cell
    from .pieri_stream import add_row, strip, strip_paths, skew_weight
    from .strip_exchange import _paths
else:
    from double_pieri import cell
    from pieri_stream import add_row, strip, strip_paths, skew_weight
    from strip_exchange import _paths


def rounded_chain(shape, width):
    start = [v//width*width for v in shape]
    return tuple(tuple(h for a, b in zip(start, shape)
                       if (h := min(a+j, b)) > 0)
                 for j in range(width+1))


@lru_cache(maxsize=1024)
def _ends(base, length, sign):
    return tuple(sorted({shape for shape, _, _ in strip_paths(base, length, sign)}))


@lru_cache(maxsize=1024)
def _old_suffix(base, lengths):
    if not lengths:
        return ((base,),)
    answer = []
    for bits in product((0, 1), repeat=len(base)):
        if sum(bits) != lengths[-1]:
            continue
        parts = tuple(i-j for i, j in zip(base, bits))
        if any(a < b for a, b in zip(parts, parts[1:])):
            continue
        prev = tuple(k for k in parts if k)
        for tail in _old_suffix(prev, lengths[:-1]):
            answer.append(tail+(base,))
    return tuple(answer)


@lru_cache(maxsize=1024)
def _signed_pair(base, end, length, sign):
    """Individual matrix entries of a stable permutation on two same-sign runs."""
    paths = _paths(base, end)
    d = sum(end)-sum(base)
    index = {word: i for i, (word, _) in enumerate(paths)}

    def frame(k):
        cols = {}
        for i, (word, data) in enumerate(paths):
            mid = base
            for r in word[:k]:
                mid = add_row(mid, r)
            if strip(base, mid, sign) and strip(mid, end, sign):
                cols.setdefault(mid, np.zeros(len(paths)))[i] = (
                    skew_weight(data[:k], sign)*skew_weight(data[k:], sign))
        return cols

    source, target = frame(length), frame(d-length)
    results = {}
    for start, vector in source.items():
        for j in range(d-length):
            for i in range(length+j-1, j-1, -1):
                out = np.zeros_like(vector)
                for r, (word, data) in enumerate(paths):
                    inv = 1/(data[i+1]-data[i])
                    out[r] += inv*vector[r]
                    if abs(inv) < 1:
                        w = word[:i]+(word[i+1], word[i])+word[i+2:]
                        out[index[w]] += sqrt(1-inv**2)*vector[r]
                vector = out
        results[start] = {u: np.dot(v, vector) for u, v in target.items()}
    return results


def _positive_pair(base, end, length):
    return _signed_pair(base, end, length, 1)


def suffix_at_cut(base, seed, lengths):
    """Columns for V on the compressed cut. Allow every transported final shape."""
    top = seed[0]
    h = tuple(sum(y)-sum(x) for x, y in zip(seed, seed[1:]))
    columns = {}
    for bits in product((0, 1), repeat=2*len(h)):
        mask = bits[:len(h)], bits[len(h):]
        active = tuple(k-sum(m) for k, m in zip(lengths, mask))
        old = tuple(a-b-c for a, b, c in zip(h, *mask))
        if min(active+old) < 0:
            continue
        for path in _old_suffix(base, old):
            for mid in _ends(path[0], active[0], 1):
                if sum(top)-sum(mid) != active[1] or not strip(mid, top, 1):
                    continue
                frontier = {(path, ()): 1.0}
                for j, first in enumerate((mid, top)):
                    result = defaultdict(float)
                    for (left, right), amplitude in frontier.items():
                        partial = {(first,): amplitude}
                        for i, star in enumerate(mask[j]):
                            nxt = defaultdict(float)
                            for new, val in partial.items():
                                for shape, coeff in cell(left[i], left[i+1],
                                                         new[-1], star, -1, 1):
                                    nxt[new+(shape,)] += val*coeff
                            partial = nxt
                        for new, val in partial.items():
                            result[new, right+(new[-1],)] += val
                    frontier = result
                columns[mask, path, mid] = {
                    (new, right[0]): val for (new, right), val in frontier.items()
                }
    return columns


def rounded_check(base, end, width, split, omit_sign=False, binary=False):
    """Compare V R_cut V† against all physical output coordinates, including leakage."""
    seed = (binary_chain if binary else rounded_chain)(end, width)
    size = sum(end)-sum(base)
    raw = _positive_pair(base, end, split)
    first = suffix_at_cut(base, seed, (split, size-split))
    last = suffix_at_cut(base, seed, (size-split, split))
    if not raw or not first:
        raise ValueError("empty pair")
    error = 0.0
    for mid, column in raw.items():
        result = defaultdict(float)
        for (mask, old, left), states in first.items():
            incoming = states.get((seed, mid), 0.0)
            if incoming == 0:
                continue
            phase = 1 if omit_sign else (-1)**sum(a*b for a, b in zip(*mask))
            active_length = split-sum(mask[0])
            action = _positive_pair(old[0], seed[0], active_length)
            for right, coeff in action[left].items():
                for key, v in last[mask[::-1], old, right].items():
                    result[key] += incoming*phase*coeff*v
        for output, value in column.items():
            result[seed, output] -= value
        error = max(error, float(np.linalg.norm(list(result.values()))))
    return len(first), error



def binary_chain(shape, width):
    if width < 1 or (width & (width-1)):
        raise ValueError("use a power of two")
    chain = [tuple((v//width)*width for v in shape if v >= width)]
    t = width//2
    while t:
        for j in range(1, t+1):
            step = [(v//(2*t))*2*t+j*((v//t) % 2) for v in shape]
            chain.append(tuple(a for a in step if a))
        t //= 2
    return tuple(chain)


def inverse_vertices(base, end, width, split):
    """All reverse histories from the fixed binary seed, with no cancellation needed."""
    seed = binary_chain(end, width)
    size = sum(end)-sum(base)
    for mid in _positive_pair(base, end, split):
        frontier = {seed}
        bottom = (base, mid, end)
        for j, remaining in ((2, size-split), (1, size)):
            previous = set()
            for column in frontier:
                suffixes = {(bottom[j-1],)}
                for i in range(len(seed)-1, 0, -1):
                    s, target = column[i-1:i+1]
                    h = sum(target)-sum(s)
                    updated = set()
                    for lower in suffixes:
                        r = lower[0]
                        for star in range(1 + min(1, h, sum(target)-sum(r))):
                            for corner, _ in _old_suffix(r, (h-star,)):
                                if not strip(corner, s, 1):
                                    continue
                                possible = dict(cell(corner, r, s, star, -1, 1))
                                if abs(possible.get(target, 0.0)) < 1e-14:
                                    continue
                                yield i-1, corner, seed[i-1], remaining
                                updated.add((corner,)+lower)
                    suffixes = updated
                previous.update(suffixes)
            if not previous:
                raise AssertionError("inverse frontier lost every state")
            frontier = previous
