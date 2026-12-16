"""Numerical reference for propagating weighted moments down a time cut.

A summary stores no partition or list of the distant addable corners. At
an integer near a possible edit it stores the order and regular log modulus
of the boundary resolvent. Elsewhere it stores counts and moments of the
addable measure, in a normalized dyadic coordinate. Dropping marks can
only coarsen the spatial partition.

The direct initializer and comparison use the full corners. The transition
uses only the parent summary and the signed contents in the window. It
evaluates the Taylor jets by explicit sums over edits and uses high
precision throughout. This checks the algebra, not a fast multipole
implementation, reversible arithmetic or a gate count.
"""

from collections import Counter
from dataclasses import dataclass
from math import comb

import mpmath

if __package__:
    from .prefix_amortization_probe import corner_contents
else:
    from prefix_amortization_probe import corner_contents


mp = mpmath.mp.clone()
mp.dps = 70


@dataclass(frozen=True)
class Band:
    lo: int
    width: int
    near: bool

    @property
    def center(self):
        return mp.mpf(2 * self.lo + self.width - 1) / 2

    @property
    def radius(self):
        return mp.mpf(self.width) / 2


@dataclass(frozen=True)
class Regular:
    """f(z) = const * (z - lo)^order + ... with log_abs = log|const|."""

    order: int
    log_abs: object


@dataclass(frozen=True)
class Leaf:
    band: Band
    count: int
    moments: tuple
    regular: Regular | None


@dataclass(frozen=True)
class Summary:
    radius: int
    marks: tuple[int, ...]
    degree: int
    leaves: tuple[Leaf, ...]


def _bands(radius, marks):
    def split(lo, width):
        near = any(lo - 4 * width < c < lo + width - 1 + 4 * width for c in marks)
        if near and width > 1:
            yield from split(lo, width // 2)
            yield from split(lo + width // 2, width // 2)
        else:
            yield Band(lo, width, near)

    return tuple(split(-radius, 2 * radius))


def _regular(x, charges):
    return Regular(charges.get(x, 0),
                   mp.fsum(q * mp.log(abs(x - s)) for s, q in charges.items() if s != x))


def _near_leaf(band, reg, degree):
    if reg.order not in (-1, 0, 1):
        raise ValueError("edits did not produce a Young boundary")
    count = int(reg.order == -1)
    weight = mp.exp(reg.log_abs) if count else mp.zero
    return Leaf(band, count, (weight,) + (mp.zero,) * degree, reg)


def build_summary(shape, marks, degree, *, radius=None):
    """Initialize a numerical reference from an expanded partition."""
    marks = tuple(sorted(marks))
    if radius is None:
        radius = 1 << (sum(shape) + len(marks) + 2).bit_length()
    if degree < 0 or radius <= 0 or radius & (radius - 1):
        raise ValueError("need nonnegative degree and power-of-two radius")
    xs, ys = corner_contents(shape)
    if any(not -radius <= x < radius for x in xs + ys + marks):
        raise ValueError("content outside the public domain")
    charges = Counter(ys)
    charges.subtract(xs)
    weights = {x: mp.exp(_regular(x, charges).log_abs) for x in xs}
    leaves = []
    for band in _bands(radius, marks):
        if band.near:
            leaves.append(_near_leaf(band, _regular(band.lo, charges), degree))
            continue
        pairs = [(w, (x - band.center) / band.radius) for x, w in weights.items()
                 if band.lo <= x < band.lo + band.width]
        moments = tuple(mp.fsum(w * t**j for w, t in pairs) for j in range(degree + 1))
        leaves.append(Leaf(band, len(pairs), moments, None))
    return Summary(radius, marks, degree, tuple(leaves))


def _ratio_jet(band, changes, order):
    # log(f_new/f_old) in the normalized coordinate. On a far interval
    # the ratio is positive, and the signs of individual factors are fixed.
    log_jet = [_regular(band.center, changes).log_abs]
    for j in range(1, order + 1):
        log_jet.append(-mp.fsum(q * (band.radius / (s - band.center))**j
                                for s, q in changes.items()) / j)
    jet = [mp.exp(log_jet[0])]
    for j in range(1, order + 1):
        # Differentiate exp(log_jet) as a formal power series.
        jet.append(mp.fsum(i * log_jet[i] * jet[j - i] for i in range(1, j + 1)) / j)
    return jet


def _update(leaf, changes, degree):
    band = leaf.band
    if band.near:
        delta = _regular(band.lo, changes)
        reg = Regular(leaf.regular.order + delta.order,
                      leaf.regular.log_abs + delta.log_abs)
        return _near_leaf(band, reg, degree)
    if not changes or not leaf.count:
        return Leaf(band, leaf.count, leaf.moments[:degree + 1], None)
    jet = _ratio_jet(band, changes, len(leaf.moments) - 1 - degree)
    moments = tuple(mp.fsum(c * leaf.moments[i + j] for i, c in enumerate(jet))
                    for j in range(degree + 1))
    return Leaf(band, leaf.count, moments, None)


def advance(summary, edits, remaining_marks, degree):
    """Advance the left prefix by edits, then coarsen to child marks.

    Edits are the signed box contents of a valid Young path. The Taylor
    degree used is the parent degree minus the requested child degree.
    Marks may also be dropped without adding their boxes, as for the left
    child of a split. Repeated marks retain their multiplicity.
    """
    edits = tuple(edits)
    marks = tuple(sorted(remaining_marks))
    if Counter(edits + marks) - Counter(summary.marks):
        raise ValueError("edits and remaining marks must come from the parent")
    return _advance(summary, edits, marks, degree)


def vertex_summary(summary, prefix, degree):
    """Evaluate at a vertex while retaining the cut's entire spatial grid."""
    prefix = tuple(prefix)
    if Counter(prefix) - Counter(summary.marks):
        raise ValueError("vertex prefix exceeds the available edits")
    return _advance(summary, prefix, summary.marks, degree)


def _advance(summary, edits, marks, degree):
    if not 0 <= degree <= summary.degree:
        raise ValueError("invalid degree budget")
    changes = Counter()
    for c in edits:
        changes[c] += 2
        changes[c - 1] -= 1
        changes[c + 1] -= 1
    changes = {s: q for s, q in changes.items() if q}
    old = iter(summary.leaves)
    leaves = []
    for band in _bands(summary.radius, marks):
        start = band.lo
        total = [mp.zero] * (degree + 1)
        count = 0
        reg = None
        while start < band.lo + band.width:
            leaf = _update(next(old), changes, degree)
            assert leaf.band.lo == start
            start += leaf.band.width
            count += leaf.count
            if band.near:
                assert leaf.band == band
                reg = leaf.regular
            if leaf.count:
                a = (leaf.band.center - band.center) / band.radius
                b = leaf.band.radius / band.radius
                for j in range(degree + 1):
                    total[j] += mp.fsum(comb(j, i) * a**(j - i) * b**i * leaf.moments[i]
                                        for i in range(j + 1))
        assert start == band.lo + band.width
        leaves.append(Leaf(band, count, tuple(total), reg))
    assert next(old, None) is None
    return Summary(summary.radius, marks, degree, tuple(leaves))


def _whitener(leaf, degree):
    rank = min(leaf.count, degree + 1)
    gram = mp.matrix([[leaf.moments[i + j] for j in range(rank)] for i in range(rank)])
    return mp.cholesky(gram).T**-1


def nested_overlap(fine, coarse, degree):
    """Return Q_fine.T @ Q_coarse using only two vertex moment summaries.

    The two summaries describe the same vertex measure. Only the grid
    changes. A full matrix is allocated for ease of numerical comparison.
    Each occupied fine leaf contributes to just one coarse block.
    """
    if degree < 0 or 2 * degree > min(fine.degree, coarse.degree):
        raise ValueError("the Gram matrices require moments through twice the degree")
    if fine.radius != coarse.radius or set(coarse.marks) - set(fine.marks):
        raise ValueError("grids are not nested")

    def size(summary):
        return sum(min(l.count, degree + 1) for l in summary.leaves)

    result = mp.zeros(size(fine), size(coarse))
    i = j = 0
    old = iter(l for l in fine.leaves if l.count)
    for parent in coarse.leaves:
        if not parent.count:
            continue
        right = _whitener(parent, degree)
        count = 0
        while count < parent.count:
            child = next(old)
            assert parent.band.lo <= child.band.lo
            assert child.band.lo + child.band.width <= parent.band.lo + parent.band.width
            left = _whitener(child, degree)
            a = (child.band.center - parent.band.center) / parent.band.radius
            b = child.band.radius / parent.band.radius
            cross = mp.matrix(left.rows, right.rows)
            for u in range(left.rows):
                for v in range(right.rows):
                    cross[u, v] = mp.fsum(
                        comb(v, l) * a**(v - l) * b**l * child.moments[u + l]
                        for l in range(v + 1)
                    )
            result[i:i + left.rows, j:j + right.rows] = left.T * cross * right
            count += child.count
            i += left.rows
        assert count == parent.count
        j += right.rows
    assert next(old, None) is None
    return result


def selected_columns(vertex, poles, degree):
    """Independent folded A reference using a geometric series per leaf.

    This enumerates all leaf/pole pairs, unlike the grouped rectangle
    construction. It needs only the vertex summary, including the regular
    log modulus of f at each selected removable corner.
    """
    if degree < 0 or vertex.degree < 2 * degree:
        raise ValueError("insufficient moments")
    logs = {leaf.band.lo: leaf.regular.log_abs for leaf in vertex.leaves
            if leaf.band.near and leaf.regular.order == 1}
    if set(poles) - logs.keys():
        raise ValueError("missing a removable corner")
    out = mp.zeros(sum(min(l.count, degree + 1) for l in vertex.leaves), len(poles))
    row = 0
    for leaf in vertex.leaves:
        if not leaf.count:
            continue
        r = _whitener(leaf, degree)
        for k, y in enumerate(poles):
            dist = leaf.band.center - y
            v = mp.matrix([mp.fsum(leaf.moments[i + j] * (-leaf.band.radius / dist)**j
                                   for j in range(degree + 1)) for i in range(r.rows)])
            out[row:row + r.rows, k] = r.T * v * (mp.exp(-logs[y] / 2) / dist)
        row += r.rows
    return out


def compare_summary(summary, shape):
    """Maximum absolute moment/log error against independent direct residues."""
    exact = build_summary(shape, summary.marks, summary.degree, radius=summary.radius)
    errors = []
    for a, b in zip(summary.leaves, exact.leaves, strict=True):
        assert (a.band, a.count) == (b.band, b.count)
        if a.band.near:
            assert a.regular.order == b.regular.order
            errors.append(abs(a.regular.log_abs - b.regular.log_abs))
        errors.extend(abs(x - y) for x, y in zip(a.moments, b.moments, strict=True))
    return max(errors)
