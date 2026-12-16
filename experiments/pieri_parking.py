"""Exact local checks for the two labelled Pieri samplers.

Site names are integer contents. None is the star, not content zero.
The implementation enumerates spectra to check the proposed circuit,
which instead visits only its special list and its trial coordinates.
"""

from fractions import Fraction
from math import ceil, log2, prod

if __package__:
    from .pieri_stream import add_content, fused_block, padded
else:
    from pieri_stream import add_content, fused_block, padded


def masses(inner, outer, reverse=False):
    """Residues of f or -1/f, formed using the unreduced row lists."""
    size = len(outer)
    poles = {a+1-i for i, a in enumerate(padded(outer, size+1), 1)}
    roots = {b-i for i, b in enumerate(padded(inner, size), 1)}
    poles, roots = poles-roots, roots-poles
    if reverse:
        poles, roots = roots, poles
    sign = -1 if reverse else 1
    return {
        x: Fraction(sign*prod(x-y for y in roots), prod(x-z for z in poles-{x}))
        for x in poles
    }


def probabilities(inner, outer, fixed, reverse=False):
    table = masses(inner, outer, reverse)
    if fixed is None:
        assert not reverse
        return table
    values = {x: weight/(x-fixed)**2 for x, weight in table.items()}
    if reverse:
        values[None] = Fraction(1)
    norm = sum(values.values())
    return {x: value/norm for x, value in values.items()}


def reference(inner, outer, fixed, reverse=False):
    rows, cols, matrix = fused_block(inner, outer, 1)
    xs = [add_content(outer, i) for i in rows]
    ys = [None] + [inner[i-1]-i for i in cols[1:]]
    if reverse:
        return dict(zip(ys, matrix[xs.index(fixed), :]))
    return dict(zip(xs, matrix[:, ys.index(fixed)]))


def park(marked, center, budget):
    """Place the next tokens, even if center itself was already marked."""
    marked.add(center)
    for direction in (1, -1):
        x = center
        for _ in range(budget):
            x += direction
            while x in marked:
                x += direction
            marked.add(x)


def special(centers, n, fixed, h, reverse):
    sites = set()
    budget = 64*(2+ceil(log2(2*n+2)))
    for center in centers:
        park(sites, center, budget)
    if fixed is not None:
        sites.update(range(fixed-8*h, fixed+8*h+1))
    if reverse:
        sites.add(None)
    return sites


def proposal(frozen, fixed, h):
    if fixed is None:
        return frozen
    weights = {x: mass / (1 << (2*(abs(x-fixed).bit_length()-1)))
               for x, mass in frozen.items() if abs(x-fixed) > 8*h}
    norm = sum(weights.values())
    return {x: value/norm for x, value in weights.items()}


def trial(law, sites, static, scale=32):
    """Distribution over (special branch, name, accepted) of one raw slot."""
    result = {}
    total = sum(law[x] for x in law if x in sites)
    for x, value in law.items():
        if x in sites:
            result[True, x, True] = value/(2*scale)
            result[True, x, False] = value/(2*total)-value/(2*scale)
        else:
            assert x in static and value <= scale*static[x]
    if not total:
        result[True, 'dummy', False] = Fraction(1, 2)
    for x, value in static.items():
        accepted = Fraction(0) if x in sites else law.get(x, Fraction(0))/(2*scale)
        result[False, x, True] = accepted
        result[False, x, False] = value/2-accepted
    if not static:
        result[False, 'dummy', False] = Fraction(1, 2)
    return {key: val for key, val in result.items() if val}


def window_matrix(right, start, h):
    """Enumerate a whole window, including all compatible old starts."""
    from itertools import combinations
    import numpy as np
    if __package__:
        from .pieri_stream import remove_row, removable_rows, step, strip
    else:
        from pieri_stream import remove_row, removable_rows, step, strip

    def descend(end, remaining):
        if not remaining:
            yield end, ()
        else:
            for row in removable_rows(end):
                for first, word in descend(remove_row(end, row), remaining-1):
                    yield first, word+(row,)

    inputs = []
    outputs = set()
    columns = []
    for count in range(h+1):
        for first, word in descend(right, count):
            if not strip(first, start, 1):
                continue
            for occupied in combinations(range(h), count):
                it = iter(word)
                letters = tuple(next(it) if t in occupied else 0 for t in range(h))
                pending = [(first, start, (), 1.)]
                for p in letters:
                    pending = [(new, out, path+(add_content(before, row),), amp*value)
                               for old, before, path, amp in pending
                               for new, out, row, value in step(old, before, p, 1)]
                inputs.append((first, letters))
                columns.append({path: amp for _, _, path, amp in pending})
                outputs.update(columns[-1])
    outputs = sorted(outputs)
    return inputs, outputs, np.array([[col.get(q, 0.) for col in columns] for q in outputs])


def seed_probability(width, height, stars, d):
    """Exact projected mass for a rectangular old irrep and one mask."""
    from math import comb

    w, b, m = width, height, stars
    assert 0 <= d <= w and m+d >= w
    ratio = Fraction(comb(w, d)*prod(range(b, b+d)), prod(range(m+1, m+d+1)))
    return ratio * prod(Fraction(m+d-j+1, m+d-j+1+b-(j > w-d))
                        for j in range(1, w+1))
