"""Small signed reference for the joint two-path preparation.

The ideal reset acts as a transfer of one chain index. Tensor contractions
here evaluate the resulting matrix identities. They are not gate costs.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import product
from math import comb, sqrt

from .collective_reset import (_closed, _columns, _inverse, _inversions, _join,
                               _lengths, _margins, _twist)
from .fused_frontier import _initial
from .open_window import complement, evolve
from .pieri_stream import transpose


def highest(shape, rank):
    return tuple(shape[:i] for i in range(rank + 1))


def _paths(shape, rank):
    """Horizontal chains to a fixed final type, including empty steps."""
    if rank == 0:
        if not shape:
            yield ((),)
        return
    below = shape[1:] + (0,)
    for row in product(*(range(x, y+1) for x, y in zip(below, shape))):
        for chain in _paths(tuple(t for t in row if t), rank-1):
            yield chain+(shape,)


def _ferrers(shape, width, rank):
    bits = sum(1 << (i*rank+j) for j, x in enumerate(shape) for i in range(x))
    return bits, (-1)**sum(comb(t, 2) for t in _lengths(_columns(shape, width)))


def _reverse(bits, count, rank):
    return sum(((bits >> (rank*i)) & ((1 << rank)-1)) << (rank*(count-i-1))
               for i in range(count))


def _hodge(bits, shape, width, rank):
    def sign(mask):
        swaps = 0
        for i in range(width):
            row = (mask >> (rank*i)) & ((1 << rank)-1)
            swaps += sum(j for j in range(rank) if row >> j & 1)-comb(row.bit_count(), 2)
        return (-1)**swaps

    high, a = _ferrers(shape, width, rank)
    dual = complement(shape, width, rank)
    _, b = _ferrers(dual, width, rank)
    longest = (-1)**sum(comb(t, 2) for t in _lengths(_columns(dual, width)))
    phase = sign(bits)*sign(high)*a*b*longest
    return _reverse(bits, width, rank) ^ ((1 << (rank*width))-1), phase


@lru_cache(maxsize=256)
def _bend(path, width, rank):
    """Bend the normalized child tensor, then read its highest column.

    This contraction calculates the result of the Bell and reset identity.
    It does not propose postselecting a highest-weight component.
    """
    old, new = path[0], path[-1]
    target = complement(old, width, rank)
    mask, sign = _ferrers(target, width, rank)
    high = _columns(new, width)
    child = _columns(old, width)+path[1:]
    labels = list(_paths(new, rank))
    phase = (-1)**sum(comb(t, 2) for t in _lengths(path))
    scale = sign*phase*sqrt(sum(1 for _ in _paths(target, rank))/len(labels))
    result = defaultdict(float)
    for h in labels:
        for left, weight in _inverse(child, h):
            reference, s = _hodge(left & ((1 << (width*rank))-1), old, width, rank)
            if reference != mask or weight == 0:
                continue
            tail = _reverse(left >> (width*rank), len(path)-1, rank)
            for right, value in _inverse(high, h):
                prefix, z = _hodge(right, new, width, rank)
                result[prefix | (tail << (width*rank))] += scale*s*z*weight*value
    return dict(result)


def _signed_flip(bits, rows, cols):
    addresses = [j*rows+i for i in range(rows) for j in range(cols)
                 if bits >> (cols*i+j) & 1]
    return sum(1 << a for a in addresses), (-1)**_inversions(addresses)


def _flip_back(state, v, h):
    rows, cols = len(v)-1, len(h)-1
    sign = _twist(v, True)*_twist(h, False)
    for bits, amp in state.items():
        table, phase = _signed_flip(bits, cols, rows)
        yield table, sign*phase*amp


def _reversed(path, width, rank):
    return tuple(complement(s, width, rank) for s in reversed(path))


def horizontal_pair_phase(inner, outer):
    """Both horizontal transpose phases, inferred without the path."""
    width, rank = outer[0], len(outer)

    def pref(s, t):
        cross = sum((n-(s[i] if i < len(s) else 0))*sum(s[i+1:])
                    for i, n in enumerate(t))
        return _twist(highest(s, rank), False)*(-1)**cross

    return pref(inner, outer)*pref(complement(outer, width, rank),
                                  complement(inner, width, rank))


def hole_path(path, width, rank):
    """Turn a dense prefix into holes. Keep the time order of the runs."""
    holes = tuple(complement(s, width+j, rank) for j, s in enumerate(path))
    rows = _lengths(_columns(path[0], width)) + _lengths(path)
    sign = (-1)**sum(comb(h, 2)+comb(rank-h, 2) for h in rows)
    return holes, sign


def hole_table(bits, width, rank, steps):
    """Reverse the prefix rows, reverse all columns and flip all bits."""
    rows = width+steps
    return sum(1 << ((width-1-i if i < width else i)*rank+rank-1-j)
               for i in range(rows) for j in range(rank)
               if not (bits >> (i*rank+j)) & 1)


def _unjoin(bits, rows, cols, extra):
    return sum(((bits >> (i*(cols+extra))) & ((1 << cols)-1)) << (i*cols)
               for i in range(rows))


def _pad(bits, shape, a, r, p, q):
    """Insert vacuum modes between the highest prefixes and both tails."""
    width, rank = max(shape, default=0), len(shape)
    return sum(1 << ((i if i < width else i+a-width)*(r+q)
                     + (j if j < rank else j+r-rank))
               for i in range(width+p) for j in range(rank+q)
               if bits >> (i*(rank+q)+j) & 1)


def _split(state, rows, cols, frame, axis):
    """Read one ideal index on NW. Leave SW or NE physical."""
    result = defaultdict(float)
    for bits, weight in state.items():
        if axis == 'H':
            nw, rest = bits & ((1 << (rows*cols))-1), bits >> (rows*cols)
        else:
            nw = _unjoin(bits, rows, cols, frame)
            rest = _unjoin(bits >> cols, rows, frame, cols)
        masks, labels, matrix = _closed(*_margins(nw, rows, cols))
        for label, amp in zip(labels, matrix[:, masks.index(nw)], strict=True):
            if abs(amp*weight) < 1e-14:
                continue
            result[label, rest] += amp*weight
    output = {}
    for (label, rest), amp in result.items():
        if abs(amp) < 1e-12:
            continue
        v, h = label[cols:][::-1], label[:cols+1]
        if axis == 'H':
            assert v == _columns(v[-1], rows)
            output[h, rest] = amp
        else:
            assert h == highest(h[-1], cols)
            output[v, rest] = amp
    return output


@lru_cache(maxsize=256)
def _joint(v, h):
    """One joint recursive call per level, evaluated column by column."""
    anchor = v[0]
    assert h[0] == anchor and h[-1] == v[-1]
    if not anchor:
        return dict(_inverse(v, h))
    a, r = anchor[0], len(anchor)
    p, q = len(v)-1, len(h)-1
    mv, mh = _lengths(v), _lengths(h)
    inputs = sorted(_initial(mv, mh, anchor, anchor, True))
    outputs, grid = evolve(inputs, mv, q, 0)
    row = outputs.index((h+v[-2::-1], 0))
    result = defaultdict(float)
    for (cut, se), weight in zip(inputs, grid[row], strict=True):
        if abs(weight) < 1e-14:
            continue
        down, right = cut[p::-1], cut[p:]
        child_v, child_h = _reversed(down, a, r), _reversed(right, a, r)
        nu = child_v[0]
        assert len(set(nu)) == len(set(anchor))-1
        assert sum(child_v[-1])-sum(nu) == sum(mv)-se.bit_count()
        # Recover the amplitudes in the child's product basis, modeling
        # the two ideal index transfers on the full joint output.
        child = {_pad(t, nu, a, r, p, q): x
                 for t, x in _joint(child_v, child_h).items()}
        cv = _columns(nu, a)+child_v[1:]
        ch = highest(nu, r)+child_h[1:]
        masks, labels, matrix = _closed(_lengths(cv), _lengths(ch))
        for label, line in zip(labels, matrix, strict=True):
            value = sum(x*child.get(k, 0) for x, k in zip(line, masks, strict=True))
            if abs(value) < 1e-12:
                continue
            left, top = label[r+q:][::-1], label[:r+q+1]
            assert left[:a+1] == _columns(nu, a) and top[:r+1] == highest(nu, r)
            v_index, h_index = left[a:], top[r:]
            lower = _bend(v_index, a, r)
            upper_dual = _bend(tuple(map(transpose, h_index)), r, a)
            original = _reversed(h_index, a, r)
            upper = dict(_flip_back(upper_dual, _columns(anchor, a),
                                    highest(original[0], r)+original[1:]))
            # Fuse the two NW indices. The two off-diagonal blocks
            # may remain entangled with these indices throughout.
            bottom = _split(lower, a, r, p, 'H')
            east = _split(upper, a, r, q, 'V')
            for (j, sw), x in bottom.items():
                for (i, ne), y in east.items():
                    fixed = _join(sw, se, p, r, q) << (a*(r+q))
                    for nw, z in _inverse(i, j):
                        mask = fixed | _join(nw, ne, a, r, q)
                        result[mask] += weight*value*x*y*z
    return dict(result)


def joint(v, h):
    return dict(_joint(v, h))


def direct(v, h):
    a, r = max(v[0], default=0), len(v[0])
    return dict(_inverse(_columns(v[0], a)+v[1:], highest(v[0], r)+h[1:]))
