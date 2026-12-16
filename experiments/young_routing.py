"""Classical routing reference for Sections 4–5 of docs/qft/induction/routing.md.

g[i] is the destination of input i. Records trace the physical permutation
whose Young representation the circuit uses. The control calculation never
reads those records. Python sorts stand for whole batched sorted joins, not
a gate implementation of their reversible sorting networks.
"""
from functools import lru_cache
from typing import NamedTuple


class Split(NamedTuple):
    before: tuple[bool, ...]
    after: tuple[bool, ...]
    upper: tuple[int, ...]
    lower: tuple[int, ...]


class Exchange(NamedTuple):
    """A fixed panel exchange (enabled=None) or an adjacent switch."""
    start: int
    left: int
    right: int
    enabled: bool | None = None


def _scatter(destinations, values):
    """Write the records in key order. Destinations form a permutation."""
    return tuple(v for _, v in sorted(zip(destinations, values, strict=True)))


def _lookup(table, keys):
    """Join all the permuted keys to the table and return in query order."""
    return _scatter(_scatter(keys, range(len(keys))), table)


def split_controls(g):
    """Compute the two switch layers and the two child permutations."""
    g = tuple(g)
    b = len(g)
    if sorted(g) != list(range(b)):
        raise ValueError("expected a zero-based destination permutation")
    full = g + ((b,) if b % 2 else ())
    inverse = _scatter(full, range(len(full)))
    t = _lookup(inverse, tuple(j ^ 1 for j in full))
    # Each pair is (jump, orbit minimum). The dummy edge ranks first.
    state = tuple((j ^ 1, i if i < b else -1) for i, j in enumerate(t))
    for _ in range(b.bit_length()):
        following = _lookup(state, tuple(p for p, _ in state))
        state = tuple((q, min(x, y)) for (_, x), (q, y) in zip(state, following))

    lower = tuple(state[i][1] < state[i ^ 1][1] for i in range(b))
    # Only real pairs have switches. An odd final edge is always upper.
    before = lower[:b-1:2]
    after = _scatter(g, lower)[:b-1:2]
    top = (b+1)//2
    children = _scatter((i//2 + top*color for i, color in enumerate(lower)),
                        (j//2 for j in g))
    return Split(before, after, children[:top], children[top:])


@lru_cache(maxsize=1024)
def gather_schedule(b, start=0):
    """Stable even-first gather relative to a fixed interval start."""
    if b < 0 or start < 0:
        raise ValueError("negative length or start")
    if b < 4:
        return (Exchange(start+1, 1, 1),) if b == 3 else ()
    a = 2*(b//4)
    return (gather_schedule(a, start) + gather_schedule(b-a, start+a)
            + (Exchange(start+a//2, a//2, (b-a+1)//2),))


def _adjoint(schedule):
    for start, a, b, enabled in reversed(schedule):
        yield Exchange(start, b, a, enabled)


def route_schedule(g, start=0):
    """Retain every switch location, including switches that are off."""
    if start < 0:
        raise ValueError("negative start")
    split = split_controls(g)
    b = len(split.upper) + len(split.lower)
    if b < 2:
        return ()
    gather = gather_schedule(b, start)

    def switches(bits):
        return tuple(Exchange(start+2*i, 1, 1, bit) for i, bit in enumerate(bits))

    return (switches(split.before) + gather
            + route_schedule(split.upper, start)
            + route_schedule(split.lower, start+len(split.upper))
            + tuple(_adjoint(gather)) + switches(split.after))


def apply_schedule(records, schedule, *, inverse=False):
    """Trace labels through panel permutations without computing any controls."""
    data = list(records)
    for start, a, b, enabled in (_adjoint(schedule) if inverse else schedule):
        mid, end = start+a, start+a+b
        if min(a, b) < 1 or start < 0 or end > len(data):
            raise ValueError("exchange outside record interval")
        if enabled is not False:
            data[start:end] = data[mid:end] + data[start:mid]
    return tuple(data)
