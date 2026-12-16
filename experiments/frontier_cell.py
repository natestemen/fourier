"""A rectangle on an open Young-lattice frontier, expanded to singleton cells.

Use ordinary one-letter induction only. At a valley both old words are
arbitrary skew paths, with at most one internal match for opposite signs.
The match may occupy any pair of positions. This tests compression on
both edges at once, including their two independent shuffle gauges.
"""

from collections import defaultdict
from functools import lru_cache
from itertools import product
from math import sqrt

if __package__:
    from .pieri_stream import add_row, skew_weight, step, strip_paths
else:
    from pieri_stream import add_row, skew_weight, step, strip_paths


@lru_cache(maxsize=8192)
def _orders(base, end, sign):
    return tuple((path, skew_weight(contents, sign))
                 for final, path, contents in strip_paths(base, sum(end)-sum(base), sign)
                 if final == end)


def _annotate(path, match, sign):
    if not match:
        yield path, 1.
        return
    for i in range(len(path)+1):
        yield path[:i]+(0,)+path[i:], sign**(len(path)-i)/sqrt(len(path)+1)


def _added_row(base, end):
    return next(i for i, x in enumerate(end, 1) if i > len(base) or base[i-1] != x)


@lru_cache(maxsize=32768)
def singleton_rectangle(base, left, right):
    """Consume the old upper and left edges. Zero marks a pending hit."""
    if left.count(0) != right.count(0) or left.count(0) > 1:
        raise ValueError("need zero or one paired match")
    states = {(left, ()): 1.}
    for top in right:
        # A hit in a later column leaves its row inactive for this column.
        nxt = add_row(base, top) if top else base
        result = defaultdict(float)
        for (rows, bottom), value in states.items():
            live = {(base, nxt, ()): value}
            for letter in rows:
                after = defaultdict(float)
                for (old, new, word), amplitude in live.items():
                    if top and not letter:
                        after[old, new, word+(0,)] += amplitude
                    else:
                        # Every active intersection is ordinary one-box induction.
                        for r, s, q, factor in step(old, new, letter, 1):
                            after[r, s, word+(q,)] += amplitude*factor
                live = after
            for (old, new, word), amplitude in live.items():
                result[word, bottom+(_added_row(old, new),)] += amplitude
        base, states = nxt, result
    return tuple(states.items())


def expanded_column(base, r, s, match, sign, *, omit_right_sign=False):
    """Return the full outgoing word amplitudes, with no signed projection."""
    out = defaultdict(float)
    for (p, x), (q, y) in product(_orders(base, r, sign), _orders(base, s, -sign)):
        for (a, u), (b, v) in product(_annotate(p, match, sign),
                                      _annotate(q, match, -sign)):
            if omit_right_sign:
                v = abs(v)
            for words, factor in singleton_rectangle(base, a, b):
                out[words] += x*y*u*v*factor
    return dict(out)


def expand_endpoints(r, s, sign, entries):
    """Embed compressed results into the two new skew words."""
    out = defaultdict(float)
    for end, coeff in entries:
        for (p, x), (q, y) in product(_orders(s, end, sign), _orders(r, end, -sign)):
            out[p, q] += coeff*x*y
    return dict(out)
