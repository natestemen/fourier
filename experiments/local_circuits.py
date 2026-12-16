"""Small references for docs/qft/induction/local-circuits.md.

The sweep stores one moving shape, absolute increments and the untouched
bits. Determinants, partition tuples and enumeration are small-instance
oracles, not the finite-gate implementation or its complexity model.
"""

from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from math import prod

import numpy as np

from fourier.amatrix import a_matrix_from_contents

if __package__:
    from .pieri_stream import difference, transpose
else:
    from pieri_stream import difference, transpose


def deletion_amplitudes(contents, sign):
    """Exact squared masses and phases, from normalized interval endpoints."""
    intervals = []
    for p in sorted(sign * a for a in contents):
        if intervals and intervals[-1][1] + 1 == p:
            intervals[-1] = (intervals[-1][0], p)
        else:
            intervals.append((p, p))
    out = {}
    for _, x in intervals:
        residue = Fraction(
            prod(x - a + 1 for a, _ in intervals),
            prod(x - b for _, b in intervals if b != x),
        )
        q = sign * x
        out[q] = (residue / len(contents), sign ** sum(p > q for p in contents))
    return out


def _ties(r, s):
    m = max(len(r), len(s))
    x = tuple(a - i for i, a in enumerate(s + (0,) * (m + 1 - len(s))))
    y = tuple(a - i - 1 for i, a in enumerate(r + (0,) * (m - len(r))))
    forced = {a for a, b in zip(x, y) if a == b}
    xf = tuple(sorted(set(x) - set(y)))
    yf = tuple(sorted(set(y) - set(x)))
    # The dense AMatrix helper orders the star first.
    matrix = a_matrix_from_contents(np.array(xf, float), np.array(yf, float))
    return xf, yf + (None,), forced, np.roll(matrix, -1, axis=1)


def _cofactor(selected, forced):
    return (-1) ** sum(p < f for p in selected if p is not None for f in forced)


def _change(shape, occupied, delta):
    """Increment selected addable rows or decrement selected removable rows."""
    rows = []
    for i, a in enumerate(shape + (0,) * len(occupied)):
        if a - i - (delta < 0) in occupied:
            a += delta
        if a:
            rows.append(a)
    return tuple(rows)


def star_cell(r, s, mid, hit, sign, *, inverse=False):
    """Yield (new midpoint, new hit slot, amplitude) without a saved degree."""
    if sign == 1:
        r, s = s, r
    if inverse:
        assert hit == 0
        h, k = sum(mid) - sum(s), sum(mid) - sum(r)
    else:
        h, k = sum(r) - sum(mid) + hit, sum(s) - sum(mid) + hit
    if min(h, k) == 0:
        yield s if mid == r else r, 0, 1.0
        return
    x, y, forced, matrix = _ties(r, s)
    v = h - len(forced)
    if inverse:
        known = set(difference(s, mid)) - forced
        matrix = matrix.T
        before, after = x, y
    else:
        known = set(difference(mid, r)) - forced
        if hit:
            known.add(None)
        before, after = y, x
    cols = [i for i, label in enumerate(before) if label in known]
    assert len(cols) == v
    for rows in combinations(range(len(after)), v):
        selected = {after[i] for i in rows}
        minor = np.linalg.det(matrix[np.ix_(rows, cols)])
        amp = _cofactor(known, forced) * _cofactor(selected, forced) * minor
        finite = (selected - {None}) | forced
        if inverse:
            yield _change(r, finite, -1), int(None in selected), amp
        else:
            yield _change(s, finite, 1), 0, amp


def _increment(small, large, sign):
    if sign == -1:
        small, large = transpose(small), transpose(large)
    rows = small + (0,) * (len(large) - len(small))
    return tuple((i, lo, hi) for i, (lo, hi) in enumerate(zip(rows, large)) if lo != hi)


def _advance(shape, edge, sign, step):
    rows = list(transpose(shape) if sign == -1 else shape)
    for i, lo, hi in edge:
        if i >= len(rows):
            rows.extend([0] * (i + 1 - len(rows)))
        assert rows[i] == (lo if step > 0 else hi)
        rows[i] = hi if step > 0 else lo
    out = tuple(a for a in rows if a)
    return transpose(out) if sign == -1 else out


def valley_state(left, top, table, sign):
    """Use the southwest endpoint as the single stored shape."""
    first = tuple(_increment(a, b, sign) for a, b in zip(left, left[1:]))
    second = tuple(_increment(a, b, -sign) for a, b in zip(top, top[1:]))
    bits = tuple(b for col in zip(*table) for b in col)
    return left[-1], first[::-1] + second, bits


def outgoing_chains(state, q, sign):
    """Recover the two final chains for comparison with ordinary skew words."""
    sw, edges, bits = state
    assert not any(bits)
    path = [sw]
    for j, edge in enumerate(edges):
        char, step = (-sign, 1) if j < q else (sign, -1)
        path.append(_advance(path[-1], edge, char, step))
    return tuple(path[q:][::-1]), tuple(path[:q+1])


def sweep(states, r, q, sign, *, inverse=False):
    """Travel to each successive middle vertex, returning to the southwest."""
    order = [(r - i + j, r*j + i) for j in range(q) for i in range(r)]
    steps = [(sign, -1)] * r + [(-sign, 1)] * q
    if inverse:
        order.reverse()
        steps = [(-sign, 1)] * q + [(sign, -1)] * r
    pos = 0

    def move(shape, edges, end):
        indices = range(pos, end) if pos < end else range(pos - 1, end - 1, -1)
        for j in indices:
            char, direction = steps[j]
            shape = _advance(shape, edges[j], char, direction if pos < end else -direction)
        return shape

    for t, slot in order:
        nxt = defaultdict(float)
        for (shape, edges, bits), amp in states.items():
            mid = move(shape, edges, t)
            a, b = steps[t-1:t+1]
            left = _advance(mid, edges[t-1], a[0], -a[1])
            right = _advance(mid, edges[t], b[0], b[1])
            for end, bit, z in star_cell(left, right, mid, bits[slot], sign, inverse=inverse):
                if inverse:
                    pair = _increment(end, left, sign), _increment(end, right, -sign)
                else:
                    pair = _increment(left, end, -sign), _increment(right, end, sign)
                out = edges[:t-1] + pair + edges[t+1:]
                new_bits = bits[:slot] + (bit,) + bits[slot+1:]
                nxt[end, out, new_bits] += amp * z
        steps[t-1], steps[t] = steps[t], steps[t-1]
        states, pos = nxt, t
    return {(move(shape, edges, 0), edges, bits): amp
            for (shape, edges, bits), amp in states.items()}
