"""Classical reference for the reversible row-by-row RSK construction.

Points have distinct positive integer times and values. Both tableaux are
tuples of rows. Ranks are computed by fixed recursive halves and sorted
scans, so the subroutine does not require a dynamic search tree.
"""

from itertools import groupby
from math import isqrt


def ranked(points):
    """Return (time, value, LIS ending length) sorted by value."""
    def solve(records):
        if len(records) < 2:
            return records
        mid = len(records)//2
        low = solve(records[:mid])
        events = [(x, y, d, False) for x, y, d in low]
        events += [(x, y, d, True) for x, y, d in records[mid:]]
        best = 0
        high = []
        for x, y, d, pending in sorted(events):
            if pending:
                high.append((x, y, max(d, 1+best)))
            else:
                best = max(best, d)
        return low+solve(sorted(high, key=lambda a: a[1]))

    return solve([(x, y, 1) for x, y in sorted(points, key=lambda a: a[1])])


def row(points):
    """One row via piles. Each non-head time bumps its previous pile value."""
    records = sorted((d, x, y) for x, y, d in ranked(points))
    tails, heads, bumped = [], [], []
    for _, pile in groupby(records, key=lambda a: a[0]):
        _, x, value = next(pile)
        heads.append(x)
        for _, x, new in pile:
            bumped.append((x, value))
            value = new
        tails.append(value)
    return tuple(tails), tuple(heads), tuple(sorted(bumped))


def unrow(tails, heads, bumped):
    """A second forward row on negated thresholds implements reverse bumping."""
    if not tails:
        assert not heads and not bumped
        return ()
    floor = -max((*tails, *(y for _, y in bumped)))-len(heads)
    reversed_heads = [(x, floor+i) for i, x in enumerate(reversed(heads))]
    requests = sorted(reversed_heads+[(x, -y) for x, y in bumped], reverse=True)
    initial = [(i-len(tails), -y) for i, y in enumerate(reversed(tails))]
    _, _, out = row(initial+[(i, v) for i, (_, v) in enumerate(requests)])
    assert len(out) == len(requests)
    return tuple((x, -y) for (x, _), (_, y) in zip(requests, out, strict=True))[::-1]


def _peel(points, count):
    p, q = [], []
    for _ in range(count):
        if not points:
            break
        tails, heads, points = row(points)
        p.append(tails)
        q.append(heads)
    return tuple(p), tuple(q), points


def _attach(p, q, points):
    for tails, heads in zip(reversed(p), reversed(q), strict=True):
        points = unrow(tails, heads, points)
    return points


def _transpose(tableau):
    cells = sorted((j, i, value) for i, r in enumerate(tableau)
                   for j, value in enumerate(r))
    return tuple(tuple(v for _, _, v in col)
                 for _, col in groupby(cells, key=lambda a: a[0]))


def _reverse(points):
    return tuple((x, y) for (x, _), (_, y) in zip(points, reversed(points), strict=True))


def _complement(points):
    labels = sorted(y for _, y in points)
    reverse = dict(zip(labels, reversed(labels), strict=True))
    return tuple((x, reverse[y]) for x, y in points)


def forward(word, caps=None):
    """Return the insertion and recording tableau with the given public caps."""
    a, b = caps if caps is not None else (isqrt(len(word)),)*2
    p, q, remainder = _peel(tuple(enumerate(word, 1)), a)
    pt, _, unused = _peel(_reverse(remainder), b)
    assert not unused
    _, qt, unused = _peel(_complement(remainder), b)
    assert not unused
    return p+_transpose(pt), q+_transpose(qt)


def inverse(p, q, caps=None):
    """Invert by a narrow residual instance and a sequence of inverse rows."""
    a, b = caps if caps is not None else (isqrt(sum(map(len, p))),)*2
    assert len(p) <= a or len(p[a]) <= b
    canonical = tuple(v for r in reversed(q[a:]) for v in r)
    dual_t, _, unused = _peel(_complement(tuple(enumerate(canonical, 1))), b)
    assert not unused
    reversed_remainder = _attach(_transpose(p[a:]), dual_t, ())
    points = _attach(p[:a], q[:a], _reverse(reversed_remainder))
    return tuple(y for _, y in points)
