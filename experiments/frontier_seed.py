"""Dense checks of carrier changes across a partial permutation transform.

Column d is processed up to image height h[d], with nonincreasing heights.
Exterior edges remain ordinary ordered pairs. The Fourier data form a path
which steps up at each processed domain and down at each processed image.
For h=(n,...,n,0,...,0) this is exactly Q followed by P read backwards.
Within any equal-reach band the group acts on exterior labels and by an
induced skew Young action on the other labels. No cost claim is made here.
"""
from bisect import bisect_left
from collections import defaultdict
from functools import lru_cache
from itertools import permutations
from math import factorial
from typing import NamedTuple

import numpy as np

if __package__:
    from .seed_both import biased_seed
    from .streaming_induction import (
        add_row, added_row, partitions, remove_row, streaming_column, tableaux,
    )
    from .strip_lift import representation
else:
    from seed_both import biased_seed
    from streaming_induction import (
        add_row, added_row, partitions, remove_row, streaming_column, tableaux,
    )
    from strip_lift import representation


class Frontier(NamedTuple):
    heights: tuple
    basis: tuple
    matrix: np.ndarray


@lru_cache(maxsize=None)
def _group(n):
    return tuple(permutations(range(1, n+1)))


@lru_cache(maxsize=None)
def _events(heights, outside):
    """Positive domain steps insert, negative image steps retire a box."""
    domains = {d for d, _ in outside}
    images = {i for _, i in outside}
    n = height = len(heights)
    steps = []
    for d, h in enumerate(heights+(0,), 1):
        steps.extend(-i for i in range(height, h, -1) if i not in images)
        if d <= n and d not in domains:
            steps.append(d)
        height = h
    return tuple(steps)


@lru_cache(maxsize=None)
def _insert(rank, word):
    return tuple((out.word, out.endpoint, amp.real)
                 for out, amp in streaming_column(rank, word).items())


def _column(heights, p):
    outside = tuple((d, i) for d, i in enumerate(p, 1) if i > heights[d-1])
    live = []
    states = {((), ((),)): 1.}
    for step in _events(heights, outside):
        updated = defaultdict(float)
        if step > 0:
            label = p[step-1]
            pos = bisect_left(live, label)
            live.insert(pos, label)
            for (word, path), amp in states.items():
                for w, shape, coeff in _insert(pos+1, word):
                    updated[w, path+(shape,)] += amp*coeff
        else:
            assert live.pop() == -step
            for (word, path), amp in states.items():
                shape = remove_row(path[-1], word[-1])
                updated[word[:-1], path+(shape,)] += amp
        states = updated
    assert not live
    return {(outside, path): amp for (_, path), amp in states.items() if abs(amp) > 1e-14}


def frontier_transform(heights):
    """Stream to a staircase cut. Input columns are lexicographic permutations."""
    h = tuple(heights)
    n = len(h)
    if any(i < 0 or i > n for i in h) or tuple(sorted(h, reverse=True)) != h:
        raise ValueError("heights must decrease weakly from n to zero")
    columns = [_column(h, p) for p in _group(n)]
    basis = tuple(sorted(set().union(*columns)))
    assert len(basis) == len(columns)
    index = {key: j for j, key in enumerate(basis)}
    matrix = np.zeros((len(basis), len(columns)))
    for j, column in enumerate(columns):
        for key, amp in column.items():
            matrix[index[key], j] = amp
    return Frontier(h, basis, matrix)


def _skew(path, perm):
    """Act on an increasing path using any tableau for its inner shape."""
    prefix = tableaux(path[0])[0]
    word = prefix + tuple(added_row(a, b) for a, b in zip(path, path[1:]))
    m = len(prefix)
    g = tuple(range(1, m+1)) + tuple(m+i for i in perm)
    basis = tableaux(path[-1])
    for w, coeff in zip(basis, representation(path[-1], g)[:, basis.index(word)]):
        if abs(coeff) < 1e-14:
            continue
        assert w[:m] == prefix
        new = [path[0]]
        for row in w[m:]:
            new.append(add_row(new[-1], row))
        yield tuple(new), coeff


def _relabel(edges, g, right):
    if right:
        return tuple(sorted((g[d-1], i) for d, i in edges))
    return tuple((d, g[i-1]) for d, i in edges)


def frontier_actions(cut, start, size, right=False):
    """Group matrices on permutations and independently on the mixed cut.

    The band starts at zero-based offset start. Right acts on domain labels.
    Each permutation of the band must preserve the processed region.
    """
    n = len(cut.heights)
    reach = (cut.heights if right else
             tuple(sum(h >= i for h in cut.heights) for i in range(1, n+1)))
    if start < 0 or size < 1 or start+size > n or len(set(reach[start:start+size])) != 1:
        raise ValueError("band must have constant reach")
    ids = tuple(range(1, n+1))
    labels = ids[start:start+size]
    pos = {p: j for j, p in enumerate(_group(n))}
    index = {key: i for i, key in enumerate(cut.basis)}
    source = np.zeros((factorial(size), len(pos), len(pos)))
    target = np.zeros_like(source)
    for t, perm in enumerate(_group(size)):
        g = ids[:start]+tuple(start+i for i in perm)+ids[start+size:]
        for j, p in enumerate(_group(n)):
            edges = _relabel(enumerate(p, 1), g, right)
            source[t, pos[tuple(i for _, i in edges)], j] = 1
        for j, (outside, path) in enumerate(cut.basis):
            moved = _relabel(outside, g, right)
            events = _events(cut.heights, outside)
            sign = 1 if right else -1
            free = [i for i in labels if sign*i in events]
            if not free:
                target[t, index[moved, path], j] = 1
                continue
            images = [g[i-1] for i in free]
            induced = tuple(sorted(images).index(i)+1 for i in images)
            lo = min(events.index(sign*i) for i in free)
            hi = lo+len(free)
            run = path[lo:hi+1]
            # Image labels retire largest first. Invert that reading order
            # to apply the Young action in increasing label order.
            for segment, coeff in _skew(run[::sign], induced):
                new = path[:lo] + segment[::sign] + path[hi+1:]
                target[t, index[moved, new], j] += coeff
    return source, target


def reseed(cut, source, target, size):
    """Compare input and midstream seed changes for every saved label.

    Seed the input with the row tableau. Change to the column tableau
    after the partial transform and restore the original carrier there.
    Also return the largest per-entry discrepancy against starting with
    the column tableau on the input, before the saved labels are restored.
    """
    result = np.zeros_like(cut.matrix)
    error = 0.
    for part in partitions(size):
        shape = tuple(part)
        basis = tableaux(shape)
        old, new = (basis.index(biased_seed(shape, r)[1]) for r in (0, size))
        reps = np.array([representation(shape, g) for g in _group(size)])
        weights = reps * (len(basis)/factorial(size))
        old_input = np.einsum("gj,gab->jab", weights[:, old], source)
        new_input = np.einsum("gj,gab->jab", weights[:, new], source)
        new_cut = np.einsum("gj,gab->jab", weights[:, new], target)
        # new_cut[old] is |new><old| on every copy of this irrep.
        actual = new_cut[old] @ (cut.matrix @ old_input)
        error = max(error, np.max(np.abs(actual - cut.matrix @ new_input)))
        result += (new_cut.transpose(0, 2, 1) @ actual).sum(axis=0)
    return result, error
