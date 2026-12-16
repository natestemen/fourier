"""The opposite-character old-letter window is an exterior power.

For horizontal insertions, restrict the action on the h consecutive
positions to the alternating representation. For vertical insertions use
the symmetric representation and transpose the diagrams. The signed
stream and the compound-matrix computation below are independent.
The output comparison keeps *all* emitted words, including those outside
the claimed output sector.

The input labels in this module are sets of old contents in physical
coordinates, with None for a star. Window boundaries R and S are the
original endpoint on the right and the emitted shape on the left.
This is a dense identity check, not a fast implementation of minors.
"""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from math import sqrt

import numpy as np

from fourier.amatrix import a_matrix_from_contents
if __package__:
    from .pieri_stream import (
        STAR, add_content, difference, remove_row, removable_rows,
        skew_weight, step, strip, strip_paths, transpose,
    )
else:
    from pieri_stream import (
        STAR, add_content, difference, remove_row, removable_rows,
        skew_weight, step, strip, strip_paths, transpose,
    )


def _sorted(contents, sign):
    # Star precedes all finite nodes, including content zero.
    return tuple(sorted(contents, key=lambda c: (c is not None, sign*c if c is not None else 0)))


@dataclass(frozen=True)
class Exterior:
    x: tuple
    y: tuple
    forced: tuple
    blocked: tuple
    one_particle: np.ndarray
    inputs: tuple
    outputs: tuple
    matrix: np.ndarray


def _selections(labels, forced, h):
    return tuple(v for v in combinations(labels, h) if set(forced).issubset(v))


def exterior(R, S, h, sign=1):
    """Calculate the compound matrix, retaining the forced wires for signs.

    In transposed coordinates x_i=S_i+1-i, y_i=R_i-i. A tie x_i=y_i
    forces the box into both words. A tie y_i=x_(i+1) excludes both.
    Other rows and columns make up a strictly interlacing A matrix.
    """
    if h < 0 or sign not in (1, -1):
        raise ValueError("need nonnegative width and an insertion sign")
    original_R, original_S = R, S
    if sign == -1:
        R, S = transpose(R), transpose(S)
    length = max(len(R), len(S))
    x = tuple(w-i for i, w in enumerate(S+(0,)*(length+1-len(S))))
    y = tuple(w-i-1 for i, w in enumerate(R+(0,)*(length-len(R))))
    if not all(a >= b >= c for a, b, c in zip(x, y, x[1:])):
        raise ValueError("no opposite-character window: weak interlacing fails")
    forced = tuple(sign*a for a, b in zip(x, y) if a == b)
    blocked = tuple(sign*a for a, b in zip(x[1:], y) if a == b)
    free_x = [a for a in x if a not in y]
    free_y = [b for b in y if b not in x]
    assert len(free_x) == 1+len(free_y)
    baseline = a_matrix_from_contents(np.array(free_x, float), np.array(free_y, float))
    xs = _sorted([sign*a for a in free_x]+list(forced), sign)
    ys = _sorted([None]+[sign*b for b in free_y]+list(forced), sign)
    one = np.zeros((len(xs), len(ys)))
    ii = [xs.index(sign*a) for a in free_x]
    jj = [0]+[ys.index(sign*b) for b in free_y]
    one[np.ix_(ii, jj)] = baseline
    for z in forced:
        one[xs.index(z), ys.index(z)] = 1.
    if sign == -1:
        # Parities of B = S-R, as signed multisets of physical contents.
        # Modulo two the minus sign may be replaced by a plus sign.
        contents = difference((), original_S)+difference((), original_R)
        for i, q in enumerate(xs):
            one[i] *= (-1)**sum(d > q for d in contents)
        for j, p in enumerate(ys):
            if p is not None:
                one[:, j] *= (-1)**(1+sum(d >= p for d in contents))

    ins = _selections(ys, forced, h)
    outs = _selections(xs, forced, h)
    matrix = np.zeros((len(outs), len(ins)))
    for i, out in enumerate(outs):
        rows = [xs.index(x) for x in out]
        for j, inp in enumerate(ins):
            cols = [ys.index(y) for y in inp]
            matrix[i, j] = np.linalg.det(one[np.ix_(rows, cols)])
    return Exterior(xs, ys, forced, blocked, one, ins, outs, matrix)


def _old_paths(R, count, old_sign):
    """Generate legal old skew words backwards, independently of interlacing."""
    if count == 0:
        yield R, (), ()
        return
    for r in removable_rows(R):
        for K, word, contents in _old_paths(remove_row(R, r), count-1, old_sign):
            if strip(K, R, old_sign):
                yield K, word+(r,), contents+(R[r-1]-r,)


def source_vectors(R, S, h, sign):
    """Signed old path, with a star inserted in all h positions if present."""
    result = defaultdict(dict)
    for stars in range(min(1, h)+1):
        for K, word, contents in _old_paths(R, h-stars, -sign):
            if not strip(K, S, sign):
                continue
            weight = skew_weight(contents, -sign)
            if not stars:
                result[_sorted(contents, sign)][K, word] = weight
            else:
                label = _sorted((None,)+contents, sign)
                for i in range(h):
                    result[label][K, word[:i]+(STAR,)+word[i:]] = weight*(-sign)**i/sqrt(h)
    return dict(result)


def target_vectors(R, S, h, sign):
    result = defaultdict(dict)
    for end, word, contents in strip_paths(S, h, -sign):
        if strip(R, end, sign):
            result[_sorted(contents, sign)][word] = skew_weight(contents, -sign)
    return dict(result)


def stream_vector(R, S, source, sign):
    """Return unprojected amplitudes including repeated rows and all detours."""
    result = defaultdict(float)
    for (K, letters), weight in source.items():
        states = {(K, S, ()): weight}
        for letter in letters:
            new = defaultdict(float)
            for (old, emitted, word), coeff in states.items():
                for r, s, q, a in step(old, emitted, letter, sign):
                    new[r, s, word+(q,)] += coeff*a
            states = new
        for (old, _, word), coeff in states.items():
            assert old == R
            result[word] += coeff
    return dict(result)


def discrepancy(R, S, h, sign=1):
    """Compare output isometries on all signed inputs, including leakage."""
    source = source_vectors(R, S, h, sign)
    target = target_vectors(R, S, h, sign)
    try:
        calc = exterior(R, S, h, sign)
    except ValueError:
        if source or target:
            raise
        return 0., 0
    assert set(source) == set(calc.inputs)
    assert set(target) == set(calc.outputs)
    error = 0.
    for j, label in enumerate(calc.inputs):
        residual = defaultdict(float, stream_vector(R, S, source[label], sign))
        for i, out in enumerate(calc.outputs):
            for word, coeff in target[out].items():
                residual[word] -= coeff*calc.matrix[i, j]
        error = max(error, max(map(abs, residual.values()), default=0.))
    return error, len(source)
