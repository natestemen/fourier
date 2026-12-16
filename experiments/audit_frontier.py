"""Dense audit of a whole open rectangle, without expansion between run pairs.

A layout is a tuple of runs. None is an active slot and a string names a
pending edge to a fixed exterior partner. An internal match is named by
its (row run, column run) pair. Old and emitted boxes use positive row
numbers. Only the singleton oracle ever constructs the internal matching.
"""

from collections import defaultdict
from functools import lru_cache
from itertools import permutations, product
from math import perm, sqrt

if __package__:
    from .double_pieri import cell
    from .pieri_stream import contains, skew_weight, strip_paths
    from .streaming_induction import add_row, added_row, partitions, reference_a
else:
    from double_pieri import cell
    from pieri_stream import contains, skew_weight, strip_paths
    from streaming_induction import add_row, added_row, partitions, reference_a


def _chains(base, end, lengths, sign):
    if not lengths:
        if base == end:
            yield (base,)
        return
    for nxt in sorted({t for t, _, _ in strip_paths(base, lengths[0], sign)}):
        if contains(end, nxt):
            for suffix in _chains(nxt, end, lengths[1:], sign):
                yield (base,) + suffix


def valleys(rows, cols, southwest, northeast, sign):
    """Enumerate all signed input basis states at the given outer endpoints."""
    for bits in product((0, 1), repeat=len(rows)*len(cols)):
        table = tuple(bits[i::len(rows)] for i in range(len(rows)))
        a = tuple(r.count(None)-sum(t) for r, t in zip(rows, table))
        c = tuple(r.count(None)-sum(t) for r, t in zip(cols, zip(*table)))
        size = sum(southwest)-sum(a)
        if min(a+c) < 0 or size < 0 or size != sum(northeast)-sum(c):
            continue
        for part in partitions(size):
            base = tuple(part)
            for left, top in product(_chains(base, southwest, a, sign),
                                     _chains(base, northeast, c, -sign)):
                yield left, top, table


@lru_cache(maxsize=4096)
def _words(start, end, sign):
    return tuple((word, skew_weight(contents, sign))
                 for t, word, contents in strip_paths(start, sum(end)-sum(start), sign)
                 if t == end)


def _scatter(layout, word):
    assert layout.count(None) == len(word)
    letters = iter(word)
    return tuple(next(letters) if slot is None else slot for slot in layout)


def _outgoing(chain, runs, sign):
    """Expand a completed signed chain once, restoring the exterior holes."""
    states = {(): 1.}
    for start, end, run in zip(chain, chain[1:], runs):
        states = {prefix + _scatter(run, word): amp*coef
                  for prefix, amp in states.items()
                  for word, coef in _words(start, end, sign)}
    return states


def compressed(rows, cols, sign, inputs):
    """Sweep a superposition. Keys retain only the current path and unspent bits."""
    live = defaultdict(float)
    for (left, top, table), amp in inputs.items():
        # Traverse the valley southwest to northeast. Consume bits column first.
        bits = tuple(b for column in zip(*table) for b in column)
        live[left[::-1] + top[1:], bits] += amp
    for j in range(len(cols)):
        for i in range(len(rows)):
            mid = len(rows)-i+j
            updated = defaultdict(float)
            for (path, bits), amp in live.items():
                r, base, s = path[mid-1:mid+2]
                for end, z in cell(base, r, s, bits[0], sign, -sign):
                    new = path[:mid] + (end,) + path[mid+1:]
                    updated[new, bits[1:]] += amp*z
            live = updated
    out = defaultdict(float)
    for (path, bits), amp in live.items():
        assert not bits
        left = _outgoing(path[len(cols):][::-1], rows, sign)
        right = _outgoing(path[:len(cols)+1], cols, -sign)
        for (p, x), (q, y) in product(left.items(), right.items()):
            out[p, q] += amp*x*y
    return dict(out)


def _incoming(chain, runs, edges, sign, omit_phase):
    """All injections of labelled partners, with the old letters in stable order."""
    states = {(): 1.}
    for start, end, run, partners in zip(chain, chain[1:], runs, edges):
        m = run.count(None)
        block = {}
        for slots in permutations(range(m), len(partners)):
            assignment = dict(zip(slots, partners))
            # Parity of the permutation sending the canonical old slots, then
            # the matches in partner order, to their chosen destinations.
            order = tuple(i for i in range(m) if i not in assignment) + slots
            inv = sum(x > y for j, y in enumerate(order) for x in order[:j])
            phase = 1 if omit_phase else sign**inv
            for word, coeff in _words(start, end, sign):
                old = iter(word)
                active = tuple(assignment[i] if i in assignment else next(old) for i in range(m))
                block[_scatter(run, active)] = phase*coeff/sqrt(perm(m, len(partners)))
        states = {p+q: x*y for p, x in states.items() for q, y in block.items()}
    return states


@lru_cache(maxsize=2048)
def _singleton_column(base, rows, top):
    """Independently apply ordinary one-box induction to one physical column."""
    if isinstance(top, str):
        return ((rows, top, 1.),)
    # A still-pending column passes every earlier row unchanged until its hit.
    old = base
    new = add_row(base, top) if isinstance(top, int) else None
    states = {(new, ()): 1.}
    for letter in rows:
        after = add_row(old, letter) if isinstance(letter, int) else old
        updated = defaultdict(float)
        for (shape, word), amp in states.items():
            if shape is None and letter == top:
                shape, letter_in = old, 0
            elif shape is None or not isinstance(letter, int):
                updated[shape, word+(letter,)] += amp
                continue
            else:
                letter_in = letter
            if after != shape:
                updated[add_row(shape, letter_in), word+(letter_in,)] += amp
            else:
                adds, labels, block = reference_a(shape)
                for q, z in zip(adds, block[:, labels.index(letter_in)]):
                    updated[add_row(shape, q), word+(q,)] += amp*z
        old, states = after, updated
    return tuple((word, added_row(old, end), amp) for (end, word), amp in states.items())


def singletons(rows, cols, sign, inputs, *, omit_phase=False):
    """Expand both entire input edges and every match, then sweep physical slots."""
    live = defaultdict(float)
    for (left, top, table), amp in inputs.items():
        edges = [(i, j) for i, row in enumerate(table) for j, s in enumerate(row) if s]
        row_edges = [[e for e in edges if e[0] == i] for i in range(len(rows))]
        col_edges = [[e for e in edges if e[1] == j] for j in range(len(cols))]
        a = _incoming(left, rows, row_edges, sign, omit_phase)
        b = _incoming(top, cols, col_edges, -sign, omit_phase)
        for (p, x), (q, y) in product(a.items(), b.items()):
            live[left[0], p, q, ()] += amp*x*y
    for _ in range(sum(map(len, cols))):
        updated = defaultdict(float)
        for (base, p, q, bottom), amp in live.items():
            new = add_row(base, q[0]) if isinstance(q[0], int) else base
            for word, box, z in _singleton_column(base, p, q[0]):
                updated[new, word, q[1:], bottom+(box,)] += amp*z
        live = updated
    out = defaultdict(float)
    for (_, p, q, bottom), amp in live.items():
        assert not q
        out[p, bottom] += amp
    return dict(out)
