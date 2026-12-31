"""Finite signed contractions for the two-rectangle reduction in pass-fusion.

These evaluate the index transfers on small matrices. No dense contraction
here is used as a cost estimate for a quantum implementation.
"""
from collections import defaultdict
from functools import lru_cache

from .collective_reset import _columns, _inverse, _join, _lengths
from .fused_frontier import _initial
from .joint_seed import _bend, _flip_back, _reversed, _split, highest
from .open_window import evolve
from .pieri_stream import transpose


@lru_cache(maxsize=256)
def _rectangle(v, h):
    """Invert only the southeast rectangle, allowing unequal anchors."""
    assert v[-1] == h[-1]
    p, z = len(v)-1, len(h)-1
    inputs = sorted(_initial(_lengths(v), _lengths(h), h[0], v[0], True))
    outputs, matrix = evolve(inputs, _lengths(v), z, 1)
    amplitudes = matrix[outputs.index((h+v[-2::-1], 0))]
    return [(cut[p::-1], cut[p:], bits, a)
            for (cut, bits), a in zip(inputs, amplitudes, strict=True) if abs(a) > 1e-14]


def _assemble(lower, upper, hits, width, rank, p, z):
    """Inverse transfer on the two independent northwest indices."""
    bottom = _split(lower, width, rank, p, 'H')
    east = _split(upper, width, rank, z, 'V')
    for (j, sw), x in bottom.items():
        for (i, ne), y in east.items():
            fixed = _join(sw, hits, p, rank, z) << (width*(rank+z))
            for nw, a in _inverse(i, j):
                yield fixed | _join(nw, ne, width, rank, z), x*y*a


def _remove_gap(state, rows, keep, gap, end):
    stride = keep+gap+end
    out = {}
    for bits, amp in state.items():
        key = 0
        for i in range(rows):
            line = (bits >> (i*stride)) & ((1 << stride)-1)
            assert not ((line >> keep) & ((1 << gap)-1))
            key |= ((line & ((1 << keep)-1)) | ((line >> (keep+gap)) << keep)) << (i*(keep+end))
        out[key] = amp
    return out


def cut_pair(v, h, width, rank):
    """Return the actual and target columns, and the number of interior branches."""
    p, z = len(v)-1, len(h)-1
    kept = rank-z
    assert kept >= len(h[0]) and rank >= len(v[0])
    answer = defaultdict(float)
    counts = []
    for b, c, hits, amp in _rectangle(v, h):
        bv = _reversed(b, width, rank)
        ch = _reversed(c, width, rank)
        prefix = highest(ch[0], rank)
        merged = prefix[kept:]+ch[1:]
        second = _rectangle(bv, merged)
        counts.append(len(second))
        # Recover the child from its two smaller preparations. Deliberately
        # leave the intermediate partition inside the merged H path.
        child = defaultdict(float)
        for small, mixed, bits2, a in second:
            lower = dict(_inverse(_columns(small[0], width)+small[1:], highest(small[-1], kept)))
            upper = dict(_inverse(_columns(mixed[-1], width), highest(mixed[0], kept)+mixed[1:]))
            for table, w in _assemble(lower, upper, bits2, width, kept, p, 2*z):
                child[table] += a*w

        # In the common product basis this child has precisely one index pair.
        # Unit norm and overlap +1 check all amplitudes, including phases.
        target = _inverse(_columns(bv[0], width)+bv[1:], prefix+ch[1:])
        overlap = sum(val*child.get(bits, 0.) for bits, val in target)
        assert abs(sum(val*val for val in child.values())-1) < 2e-11
        assert abs(overlap-1) < 2e-11
        lower = _remove_gap(_bend(bv, width, rank), width+p, kept, z, 0)
        transposed = _bend(tuple(map(transpose, ch)), rank, width)
        top = dict(_flip_back(transposed, _columns(v[0], width), highest(c[0], rank)+c[1:]))
        upper = _remove_gap(top, width, kept, z, z)
        for table, w in _assemble(lower, upper, hits, width, kept, p, z):
            answer[table] += amp*overlap*w
    target = dict(_inverse(_columns(v[0], width)+v[1:], highest(h[0], kept)+h[1:]))
    return dict(answer), target, counts
