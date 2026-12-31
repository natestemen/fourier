"""Small exhaustive RSK reference for a horizontal third margin.

No strip routing rule is used. The four incoming LR tableaux determine a
permutation via four binary masks. Read both outgoing tableaux from that
permutation and decode their copies in the unmarked rectangle convention.
"""

from functools import lru_cache
from itertools import product
from typing import NamedTuple

from .box_channels import _dual, _inside, _pad, _trim
from .hecke_barrier import shapes
from .merge_crystal import inverse_rsk, lr_rows, row_reading
from .merge_diagrams import copies
from .merge_gauge import rsk
from .streaming_induction import shape_of_word


class Arrow(NamedTuple):
    a: tuple
    d: tuple
    dp: tuple
    B: tuple
    left: tuple
    t: tuple
    Bout: tuple
    leftout: tuple
    receiver: tuple
    deletion: tuple


def _leaf(word, recording=False):
    """Return the selected indices and one standardized tableau."""
    indices = tuple(sorted(word))
    ranks = {x: i for i, x in enumerate(indices)}
    return indices, rsk(tuple(ranks[x] for x in word))[int(recording)]


@lru_cache(None)
def _split(a, b, margin, carrier=None):
    """Undo an incoming binary map for every ordinary LR copy."""
    first = row_reading(a)
    result = []
    for label in lr_rows(a, b, margin):
        w = inverse_rsk(carrier or row_reading(margin), first + label)
        result.append((label, _leaf(w[:len(first)]), _leaf(w[len(first):])))
    return tuple(result)


def _label(word, cut):
    """Ordinary copy in the inverse binary map, with row-reading children."""
    combined = []
    for side in (False, True):
        indices = tuple(i for i, x in enumerate(word) if (x >= cut) == side)
        _, recording = _leaf(tuple(word[i] for i in indices), recording=True)
        fixed = row_reading(shape_of_word(recording))
        combined.extend(indices[i] for i in inverse_rsk(recording, fixed))
    return rsk(combined)[1][sum(x < cut for x in word):]


@lru_cache(None)
def _companions(a, b, margin, r):
    """Identify ordinary copies by the dual LR fillings of a / D(b)."""
    p = len(margin)
    inner = _dual(_pad(b, p), r)
    outer = _pad(a, p)
    shift = max(0, -inner[-1])
    marks = _trim(tuple(x-r for x in margin))
    labels = {}
    for tab in copies(p, tuple(x+shift for x in inner),
                      tuple(x+shift for x in outer), marks):
        # Standardize the high skew tableau of the two-diagram boundary chain.
        path = list(row_reading(a))
        previous = list(outer)
        for v in range(1, p+1):
            cells = []
            for h in range(v):
                end = r + sum(x <= v for x in tab[h])
                cells.extend((j, h+1) for j in range(previous[h], end))
                previous[h] = end
            path.extend(h for _, h in sorted(cells))
        word = inverse_rsk(path, row_reading(margin))
        label = _label(word, sum(a))
        assert label not in labels
        labels[label] = tab
    assert set(labels) == set(lr_rows(a, b, margin))
    return labels


@lru_cache(None)
def _unmarked(path, margin, r):
    """Decode a single rectangular suffix by an unmarked crossed inverse.

    With equal insertion and recording paths this is an involution. The
    other axis is a spectator for the copy by the two-diagram identity.
    """
    p = len(margin)
    t = shape_of_word(path)
    assert path[:sum(margin)] == row_reading(margin)
    assert path[sum(margin):] in lr_rows(margin, (r,)*p, t)
    receiver = tuple(x-r for x in t[:p])
    a, b = _trim(receiver), t[p:]
    word = inverse_rsk(path, path)
    label = _label(word[:sum(margin)], sum(margin))
    return receiver, _companions(a, b, margin, r)[label]


def _combine(top, left, right, bottom):
    _, pa, pb = top
    _, va, vc = left
    _, vb, vd = right
    _, pc, pd = bottom
    h = len(pa[0]) + len(pb[0])
    k = len(va[0]) + len(vc[0])
    w = [-1] * (h + len(pc[0]) + len(pd[0]))
    for (pos, q), (val, p), u, v in ((pa, va, 0, 0), (pb, vb, 0, k),
                                    (pc, vc, h, 0), (pd, vd, h, k)):
        for i, x in enumerate(inverse_rsk(p, q)):
            w[u+pos[i]] = v+val[x]
    return rsk(tuple(w))


def _margins(p, r, n):
    return [tuple(r+x for x in _pad(shape, p)) for shape in shapes(n)
            if len(shape) <= p]


def arrows(p, r, k, f, multi=False):
    """All input copies at these sizes, optionally restricted to multirow b/c.

    The right carrier has the rectangle first followed by f boxes in row
    one. The deletion rows in each output are in forward tableau order.
    """
    assert 0 <= f <= k
    rect = (r,)*p
    marked = (r+f,) + rect[1:]
    carrier = row_reading(rect) + (1,)*f
    tops = _margins(p, r, k)
    lefts = _margins(p, r, k-f)
    for d in _inside(p, r):
        c = _trim(_dual(d, r))
        bottom, = _split(c, _trim(d), rect)
        gaps = (f,) + tuple(d[j-1]-d[j] for j in reversed(range(1, p)))
        for off in product(*(range(min(f, x)+1) for x in gaps)):
            if sum(off) != f or (multi and max(off) == f):
                continue
            b = _trim(tuple(x+y for x, y in zip(_pad(c, p), off)))
            dp = _dual(_pad(b, p), r)
            right, = _split(b, _trim(d), marked, carrier)
            for a in shapes(sum(d)+k-f):
                if len(a) > p or any(x < y for x, y in zip(_pad(a, p), d)):
                    continue
                for R in tops:
                    for top in _split(a, b, R):
                        B = _companions(a, b, R, r)[top[0]]
                        for S in lefts:
                            for left in _split(a, c, S):
                                L = _companions(a, c, S, r)[left[0]]
                                P, Q = _combine(top, left, right, bottom)
                                cut = len(P)-f
                                _, Bout = _unmarked(Q, R, r)
                                rec, Lout = _unmarked(P[:cut], S, r)
                                yield Arrow(_pad(a, p), d, dp, B, L, shape_of_word(P),
                                            Bout, Lout, rec, P[cut:])
