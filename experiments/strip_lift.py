"""Dense check of the all-sector reduction to signed strip insertions.

Use small-group Fourier coordinates on the b new image labels. For every
irrep use one fixed row-then-column tableau on the right, evaluate by
signed strip streams, then restore each desired right index by Schur
orthogonality on the skew tail. Explicit group sums check the proposed
unitary extraction; enumerating permutations is not the gate algorithm.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import permutations
from math import factorial, prod, sqrt

import numpy as np

if __package__:
    from .pieri_stream import stream_column, strip_paths, skew_weight, transpose
    from .streaming_induction import (
        add_row, addable_rows, streaming_column, tableaux, young_transversal,
    )
else:
    from pieri_stream import stream_column, strip_paths, skew_weight, transpose
    from streaming_induction import (
        add_row, addable_rows, streaming_column, tableaux, young_transversal,
    )


def seed(nu):
    """Nonempty signed runs and a standard tableau spanning their character."""
    d = sum(width >= i for i, width in enumerate(nu, 1))
    below = transpose(nu)[0:d]
    runs = [(w, 1) for w in nu[:d]] + [(h-d, -1) for h in below if h > d]
    word = tuple(r for r, w in enumerate(nu[:d], 1) for _ in range(w))
    word += tuple(r for h in below for r in range(d+1, h+1))
    return tuple(runs), word


def digits(images):
    """Insertion ranks of the new images in domain order."""
    return tuple(a-sum(b < a for b in images[j+1:]) for j, a in enumerate(images))


@lru_cache(maxsize=None)
def representation(nu, perm):
    action = np.eye(len(tableaux(nu)))
    for m, i in enumerate(digits(perm), 1):
        action = young_transversal(nu, m, i) @ action
    return action


@lru_cache(maxsize=None)
def extensions(shape, b):
    if not b:
        return ((shape, ()),)
    return tuple((add_row(s, q), w+(q,)) for s, w in extensions(shape, b-1)
                 for q in addable_rows(s))


@lru_cache(maxsize=None)
def orbit(shape, b, end):
    """Matrices acting only on the b appended right-tableau letters."""
    words = tuple(w for mu, w in extensions(shape, b) if mu == end)
    prefix = tableaux(shape)[0]
    basis = tableaux(end)
    ids = [basis.index(prefix+w) for w in words]
    m = sum(shape)
    matrices = []
    for g in permutations(range(1, b+1)):
        # Using adjacent generators directly avoids enumerating all S_(m+b).
        a = np.eye(len(basis))
        for j, i in enumerate(digits(g), 1):
            a = young_transversal(end, m+j, m+i) @ a
        matrices.append(a[np.ix_(ids, ids)])
    return words, np.array(matrices)


def strip_positions(images, runs):
    """Delete all future images, giving the current sorted star positions."""
    start = 0
    for k, sign in runs:
        stop = start+k
        now = images[start:stop]
        if tuple(sorted(now)) != now:
            return
        yield tuple(a-sum(b < a for b in images[stop:]) for a in now), sign
        start = stop


@lru_cache(maxsize=2048)
def signed_product(shape, word, placements):
    """Use only local signed streams and output skew-vector expansion."""
    state = {(shape, word, ()): 1.}
    for positions, sign in placements:
        new = defaultdict(float)
        for (s, p, path), amp in state.items():
            coeffs = stream_column(p, positions, sign)
            for mu, suffix, contents in strip_paths(s, len(positions), sign):
                weight = skew_weight(contents, sign)
                for q in tableaux(mu):
                    new[mu, q, path+suffix] += amp*weight*coeffs.get((mu, q), 0.)
        state = new
    return state


@lru_cache(maxsize=2048)
def ordinary(shape, word, images):
    state = {(shape, word, ()): 1.}
    for digit in digits(images):
        new = defaultdict(float)
        for (s, p, path), amp in state.items():
            for out, c in streaming_column(digit, p).items():
                row = next(r for r in addable_rows(s) if add_row(s, r) == out.endpoint)
                new[out.endpoint, out.word, path+(row,)] += amp*c
        state = new
    return state


def lift_check(shape, subset, word, nu):
    """Compare every Fourier column in one small irrep for a fixed subset.

    Also test extraction before reinsertion, so a silent projection onto
    the wrong sector of the skew action cannot pass by renormalization.
    """
    b = sum(nu)
    assert len(subset) == b
    runs, seed_word = seed(nu)
    j0 = tableaux(nu).index(seed_word)
    d = len(tableaux(nu))
    group = tuple(permutations(range(1, b+1)))
    reps = np.array([representation(nu, g) for g in group])
    fourier = sqrt(d/factorial(b))*reps
    h = prod(factorial(k) for k, _ in runs)
    destinations = [(end, q, w) for end, w in extensions(shape, b) for q in tableaux(end)]
    pos = {dest: i for i, dest in enumerate(destinations)}
    expected = np.zeros((len(pos), d, d), dtype=complex)
    initial = np.zeros((len(pos), d))
    for g, coeff in zip(group, fourier):
        images = tuple(subset[i-1] for i in g)
        for out, a in ordinary(shape, word, images).items():
            expected[pos[out]] += a*coeff
        placements = tuple(strip_positions(images, runs))
        if len(placements) == len(runs):
            for out, a in signed_product(shape, word, placements).items():
                initial[pos[out]] += a*sqrt(h)*coeff[:, j0]

    result = np.zeros_like(expected)
    for end in sorted({mu for mu, _, _ in destinations}):
        paths, matrices = orbit(shape, b, end)
        # Matrix units E^dagger (|j><j0| on the exposed label) E.
        units = d/factorial(b)*np.einsum('gj,gxy->jxy', reps[:, :, j0], matrices)
        for q in tableaux(end):
            ids = [pos[end, q, w] for w in paths]
            result[ids] = np.einsum('jxy,yi->xij', units, initial[ids])
    return initial, expected, result, j0
