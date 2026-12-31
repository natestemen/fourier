"""Classical checks of the major-index decoder and small Fourier references.

All accesses to unknown permutation values in circular sorting go through
a parity of comparisons on a perfect matching. Evaluating each character
on unit masks is a dense check of the parallel Walsh readout.
"""

from itertools import permutations
from math import prod

import numpy as np


def major(g):
    return sum(i for i, (a, b) in enumerate(zip(g, g[1:]), 1) if a > b)


def cyclic_digits(g):
    """Exponents for (1 ... j)^{-1} on 1-based values, stored in size order."""
    deck = list(range(1, len(g)+1))
    result = []
    for x in g[::-1]:
        i = deck.index(x)
        result.append((-i-1) % len(deck))
        # The negative exponent representative sends m to x.
        deck = deck[i+1:]+deck[:i]
    return result[::-1]


def phase(g, pairs):
    """One fixed major-index phase after a known relabeling of positions."""
    assert len(pairs)*2 == len(g)
    return prod(1-2*(g[a] > g[b]) for a, b in pairs)


def switches(quads, mask, n):
    """A right permutation for disjoint four-wire switches, with idle pairs."""
    used, pairs = set(), []
    for i, (a, b, c, d) in enumerate(quads):
        assert len({a, b, c, d}-used) == 4
        used.update((a, b, c, d))
        pairs.extend([(a, d), (b, c)] if mask >> i & 1 else [(a, c), (b, d)])
    other = [a for a in range(n) if a not in used]
    return pairs+list(zip(other[::2], other[1::2], strict=True))


def phase_product(g, quads, mask):
    return (phase(g, switches(quads, 0, len(g)))
            * phase(g, switches(quads, mask, len(g))))


def walsh_bits(g, quads):
    # The algorithm queries all masks in superposition. This small reference
    # tests the inferred linear coefficients one by one.
    return [int(phase_product(g, quads, 1 << i) < 0) for i in range(len(quads))]


def differences(g, pairs):
    """One simultaneous batch of pairs of oriented triples, disjoint by pair."""
    answer = [0]*len(pairs)
    current = [list(x) for x, _ in pairs]
    for _ in range(3):
        quads, slots = [], []
        for i, (_, y) in enumerate(pairs):
            t = current[i]
            if set(t) == set(y):
                continue
            pos = next(j for j in range(3) if t[j] not in y)
            new = next(a for a in y if a not in t)
            quads.append((*t[:pos], *t[pos+1:], t[pos], new))
            slots.append(i)
            t[pos] = new
        if quads:
            for i, bit in zip(slots, walsh_bits(g, quads), strict=True):
                answer[i] ^= bit
    for i, (_, y) in enumerate(pairs):
        p = [y.index(a) for a in current[i]]
        answer[i] ^= sum(x > z for j, x in enumerate(p) for z in p[j+1:]) % 2
    return answer


def orientations(g, triples):
    """Recover orientations relative to the fixed ordered triple (0,1,2)."""
    if not triples:
        return []
    assert len(set(a for t in triples for a in t)) == 3*len(triples)
    values = [0]*len(triples)
    values[0] = differences(g, [((0, 1, 2), triples[0])])[0]
    for start in (1, 2):
        steps = list(range(start, len(triples), 2))
        bits = differences(g, [(triples[i-1], triples[i]) for i in steps])
        for i, bit in zip(steps, bits, strict=True):
            values[i] = bit
    for i in range(1, len(values)):
        values[i] ^= values[i-1]
    return values


def locate(g, order, label):
    """Number of entries before label, cutting the circle at order[0]."""
    lo, hi = 1, len(order)
    while lo < hi:
        mid = (lo+hi)//2
        if orientations(g, [(order[0], order[mid], label)])[0]:
            hi = mid
        else:
            lo = mid+1
    return lo


def merge_arc(g, a, b, witness):
    """Bitonic merge on a single arc with distinct outside witnesses."""
    cap = 1 << (max(1, len(a), len(b))-1).bit_length()
    data = list(a)+[None]*(2*cap-len(a)-len(b))+b[::-1]
    width = cap
    while width:
        pairs = [(i, i+width) for i in range(len(data)) if not (i & width)]
        live = [(i, j) for i, j in pairs if data[i] is not None and data[j] is not None]
        assert len(live) <= len(witness)
        bits = orientations(g, [(witness[h], data[i], data[j])
                                for h, (i, j) in enumerate(live)])
        rev = {pair for pair, bit in zip(live, bits, strict=True) if bit}
        for i, j in pairs:
            if data[i] is None or (i, j) in rev:
                data[i], data[j] = data[j], data[i]
        width //= 2
    return [x for x in data if x is not None]


def arcs(g, child, marks):
    start = marks.index(child[0])
    aligned = marks[start:]+marks[:start]
    points = {child[0]: 0, child[len(child)//2]: len(child)//2}
    cuts = [points[x] if x in points else locate(g, child, x) for x in aligned]
    assert cuts == sorted(cuts)
    return {x: child[lo+int(x in points):hi]
            for x, lo, hi in zip(aligned, cuts, cuts[1:]+[len(child)], strict=True)}


def circular(g, slots):
    if len(slots) <= 2:
        return list(slots)
    k = len(slots)//2
    a, b = circular(g, slots[:k]), circular(g, slots[k:])
    marks = [a[0], a[k//2]]
    for x in (b[0], b[k//2]):
        marks.insert(locate(g, marks, x), x)
    left, right = arcs(g, a, marks), arcs(g, b, marks)
    result = []
    for x in marks:
        l, r = left[x], right[x]
        inside = set(l+r)
        assert len(inside) <= k
        outsiders = [t for t in slots if t not in inside]
        result += [x]+merge_arc(g, l, r, outsiders)
    return result


def adjacencies(g):
    order = circular(g, list(range(len(g))))
    return {tuple(sorted((a, b))) for a, b in zip(order, order[1:]+order[:1])}


def decode_by_resorting(g):
    """Reference using all three adjacency lists."""
    n = len(g)
    assert n >= 8 and not n & (n-1)
    edges = adjacencies(g)
    moved = []
    for a in (1, 2):
        alt = tuple(x if x not in (a, a+1) else 2*a+1-x for x in g)
        after = adjacencies(alt)
        # For ...l,x,y,r... -> ...l,y,x,r..., the central vertices x,y
        # are the unique adjacent pair inside the four changed endpoints
        # whose connecting edge was retained.
        four = {v for e in edges ^ after for v in e}
        candidates = [e for e in edges & after if set(e) <= four]
        assert len(candidates) == 1
        moved.append(set(candidates[0]))
    second, = moved[0] & moved[1]
    first, = moved[0]-{second}
    answer = [0]*n
    answer[first], answer[second] = 1, 2
    prev, now = first, second
    for label in range(3, n+1):
        nxt, = [v for e in edges if now in e for v in e if v not in (prev, now)]
        answer[nxt] = label
        prev, now = now, nxt
    return tuple(answer)


def swapped_positions(g, order, a):
    """Test four cyclic window classes after interchanging a and a+1."""
    n = len(g)
    alt = tuple(x if x not in (a, a+1) else 2*a+1-x for x in g)
    windows = order+order[:3]
    changed = set()
    for offset in range(4):
        starts = range(offset, n, 4)
        quads = [(windows[i], windows[i+2], windows[i+1], windows[i+3])
                 for i in starts]
        bits = walsh_bits(alt, quads)
        changed.update(i for i, bit in zip(starts, bits, strict=True) if bit == 0)
    end, = [i for i in changed if (i+1) % n not in changed]
    assert changed == {end, (end-1) % n, (end-2) % n}
    return {order[end], order[(end+1) % n]}


def decode(g):
    """One circular sort, two adjacent value swaps and eight Walsh batches."""
    n = len(g)
    assert n >= 8 and not n & (n-1)
    order = circular(g, list(range(n)))
    edge = swapped_positions(g, order, 1)
    second, = edge & swapped_positions(g, order, 2)
    first, = edge-{second}
    origin = order.index(first)
    step = (order.index(second)-origin) % n
    assert step in (1, n-1)
    answer = [0]*n
    for rank, slot in enumerate(order):
        answer[slot] = 1+(step*(rank-origin)) % n
    return tuple(answer)


def naive_pair_test(n):
    """Shape probabilities from the dense Fourier transform of the sign vector."""
    from .frame_resource import fourier_blocks
    signs = np.array([(-1)**major(g) for g in permutations(range(n))])
    b = fourier_blocks(n)
    # The input is trivial. Record all output weights by final shape.
    return {shape: np.linalg.norm(np.einsum("ijk,k->ij", matrix, signs))**2/len(signs)
            for shape, matrix in b.items()}


def two_row_mass(m):
    """[x^m] sec(sqrt(2*x))^2/(m+1) by exact division of power series."""
    from fractions import Fraction
    from math import factorial
    assert m >= 1
    # cos(sqrt(2*x))^2 = (1+cos(sqrt(8*x)))/2
    den = [Fraction((-8)**j, 2*factorial(2*j)) for j in range(m+1)]
    vals = [Fraction(1)]
    for a in range(1, m+1):
        vals.append(-sum(den[j]*vals[a-j] for j in range(1, a+1)))
    return vals[m] / (m+1)


def cycle_transition(shape, charges):
    """One Fourier output block of the cyclic digit-character state."""
    from .strip_lift import representation
    from .streaming_induction import tableaux
    n = sum(shape)
    d = len(tableaux(shape))
    assert len(charges) == n
    v = np.eye(d, dtype=complex)*np.sqrt(d)
    for size, r in enumerate(charges, 1):
        cycle = (size, *range(1, size), *range(size+1, n+1))
        a = representation(shape, cycle)*np.exp(-2j*np.pi*r/size)
        v = sum(np.linalg.matrix_power(a, i) for i in range(size)) @ v / size
    return v
