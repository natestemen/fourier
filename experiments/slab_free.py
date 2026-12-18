"""Fixed-capacity schedules and rational certificate for routing/slab-free.md.

The band operations below are permutations of whole *positions*. In the
circuit their actions are Young intertwiners. This file checks the order and
the public recursive work, not the elementary gate counts.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from typing import NamedTuple

M = 1 << 70
CONTRACTION = F(39, 40)
# Multipliers of b^(3/2) for Fourier, N^(3/10) b^(6/5) otherwise.
FOURIER, ACTION, GATHER, PANEL = F(4), F(1), F(1, 20), F(1, 100)
FRAME_FACTOR = FOURIER / ((1 - CONTRACTION) * PANEL)


def positive(x):
    if type(x) is not int or x < 1:
        raise ValueError("expected a positive integer")
    return x


def ranked_caps(w):
    """Public widths for one batch on one chunk, including empty ranks."""
    return tuple(w//r for r in range(1, positive(w).bit_length()+1))


def public_keys(w, z):
    """Collapse horizontal and vertical extremes, retaining the middle keys.

    z is ceil(Z). The integer tests implement V >= Z and H >= Z.
    This map has one entry per band. Multiple bands can share a key.
    """
    if positive(z)**2 <= positive(w):
        raise ValueError("extreme keys must be disjoint")
    return tuple(-1 if w >> j >= z else w.bit_length() if 1 << j >= z else j
                 for j in range(w.bit_length()))


def group_keys(w, z):
    """Distinct exchange slots, including both empty extreme sentinels."""
    return tuple(sorted({-1, *public_keys(w, z), w.bit_length()}))


class Band(NamedTuple):
    side: int
    chunk: int
    key: int


@dataclass(frozen=True)
class Event:
    kind: str
    left: tuple[Band, ...]
    right: tuple[Band, ...] = ()

    def inverse(self):
        if self.kind == 'turn':
            return self
        return Event(self.kind, self.right, self.left)


def blocks(side, count, keys):
    return [tuple(Band(side, c, k) for k in keys) for c in range(positive(count))]


def _merge(left, right):
    """Stable merge of sorted lists, with the left V and the right H."""
    for y in right:
        for x in reversed(left):
            if x.key <= y.key:
                break
            yield Event('mixed', (x,), (y,))


def _collect(chunks, end_v):
    # Appending uses an accumulated V prefix. Prepending uses an H suffix.
    order = chunks if end_v else chunks[::-1]
    acc = order[0]
    for new in order[1:]:
        left, right = (acc, new) if end_v else (new, acc)
        yield from _merge(left, right)
        yield Event('turn', new)
        acc = tuple(sorted(left + right, key=lambda a: a.key))


def exchange(left, right, keys, *, extremes=False):
    """Return initial signs and all steps of a panel exchange.

    A 'turn' covers a whole chunk's movable bands, even after they have
    separated. For the primary panel only, the two extreme keys are fixed
    throughout. Each same-sign event operates on both entire key groups.
    """
    if not keys or sorted(set(keys)) != list(keys) or (extremes and len(keys) < 2):
        raise ValueError("sorted distinct keys needed")
    a, b = blocks(0, left, keys), blocks(1, right, keys)
    fixed = {keys[0]: 'H', keys[-1]: 'V'} if extremes else {}
    signs = {x: fixed.get(x.key, 'V' if i == 0 else 'H')
             for i, chunk in enumerate(a) for x in chunk}
    signs.update({x: fixed.get(x.key, 'H' if i == len(b)-1 else 'V')
                  for i, chunk in enumerate(b) for x in chunk})
    aa, bb = (tuple(sorted(sum(chunks, ()), key=lambda x: x.key)) for chunks in (a, b))

    def steps():
        yield from _collect(a, True)
        yield from _collect(b, False)
        yield from _merge(aa, bb)
        # The lists now interleave as A_k B_k in increasing k.
        for k, orientation in fixed.items():
            yield Event(orientation*2, tuple(x for x in aa if x.key == k),
                        tuple(y for y in bb if y.key == k))
        for chunk in a+b:
            yield Event('turn', chunk)
        for y in bb:
            for x in reversed(aa):
                if x.key < y.key or (x.key == y.key and x.key not in fixed):
                    yield Event('mixed', (x,), (y,))
        for chunks, end_v in ((b, True), (a, False)):
            for event in reversed(list(_collect(chunks, end_v))):
                yield event.inverse()

    def movable(ev):
        if ev.kind != 'turn':
            return ev
        return Event('turn', tuple(x for x in ev.left if x.key not in fixed))

    return signs, tuple(movable(ev) for ev in steps())


def fractions():
    """Upper bounds, using only rational comparisons of fixed powers."""
    root = 1 << 14
    if M != root**5 or M**3 < 1024**10 or 2**3 > F(5, 4)**10:
        raise ArithmeticError("bad split or ambient factor")
    # Both bisections have maximum child fraction <= .51 above the base.
    if F(51, 100) > F(7, 8)**5 or F(51, 100)**6 > F(1, 2)**5:
        raise ArithmeticError("bad bisection bound")
    # A batch has sum of width^q at most 6 w^q. The factors of two
    # inside the counts are the two directions of extraction.
    panel_chunk = 4 + 3*2*6
    grid_chunk = 4 + 2*6
    return {
        'panel': 3*panel_chunk*(1+F(2, M))*(ACTION+FOURIER/1024)/(root*PANEL),
        'gather': F(7, 8) + PANEL/(2*GATHER),
        'action': F(7, 8) + 2*GATHER/ACTION,
        'fourier': (2*F(5, 4)*ACTION/FOURIER
                    + 2*grid_chunk*(1+F(1, M))*(1+F(5, 4)*ACTION/FOURIER)/root),
    }


def local_bits(n, p, slots):
    """p = ceil(log2(1/epsilon)), slots = public number in this frame."""
    size_bits = ((positive(n)**3-1).bit_length()+1)//2
    return positive(p) + 15 + size_bits + (positive(slots)-1).bit_length()


if __name__ == '__main__':
    for name, ratio in fractions().items():
        print(f'{name}: child fraction <= {float(ratio):.6f}')
    print(f'Sufficient direct threshold: {M:,}')
