"""Balanced induction using orthogonal swaps in content coordinates.

This independent dense reference enumerates every physical coordinate,
including the internal channels which must vanish at the end. It applies
each cut to all input columns at once, using the original vector on both
sides of every swap. It never discards a source after sending its amplitude
to the next vertex. Enumeration is only for checking the algebra, with
no claim about the cost of a coherent implementation.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from streaming_induction import (
    InductionOutput, Partition, Word, add_row, addable_rows, induction_bases,
    reference_a, tableau_contents, tableaux,
)


class Ray(NamedTuple):
    t: int
    w: Word  # entire tableau word in signed contents
    x: int   # addable content at w[:t], possibly zero


@lru_cache(maxsize=None)
def decode(contents: Word) -> tuple[Partition, Word]:
    """From a content word, reconstruct both endpoint and one-based rows."""
    if not contents:
        return (), ()
    shape, rows = decode(contents[:-1])
    for row in addable_rows(shape):
        if (shape[row - 1] if row <= len(shape) else 0) + 1 - row == contents[-1]:
            return add_row(shape, row), rows + (row,)
    raise ValueError("invalid tableau content word")


@lru_cache(maxsize=None)
def block(prefix: Word):
    """Return signed content labels and A. None denotes the star column."""
    shape, _ = decode(prefix)
    adds, removes, matrix = reference_a(shape)
    xs = tuple((shape[r - 1] if r <= len(shape) else 0) + 1 - r for r in adds)
    ys = (None,) + tuple(shape[r - 1] - r for r in removes[1:])
    return xs, ys, matrix


def successor(source: Ray) -> tuple[int, Word, int] | None:
    """An internal destination is specified by a *column* content."""
    t, w, x = source
    if x not in w[t:]:
        return None
    i = w.index(x, t)
    return i + 1, w[:t] + (x,) + w[t:i] + w[i + 1:], x


def terminal(ray: Ray) -> InductionOutput:
    t, w, x = ray
    if x in w[t:]:
        raise ValueError("internal channel is not an output")
    shape, rows = decode(w[:t] + (x,) + w[t:])
    return InductionOutput(shape, rows)


def cuts(l: int, r: int):
    """Each internal edge crosses the cut at its unique separating node."""
    if r - l > 1:
        m = (l + r) // 2
        yield from cuts(l, m)
        yield l, m, r
        yield from cuts(m, r)


@dataclass(frozen=True)
class Swap:
    source: int
    target: tuple[int, ...]
    coefficients: np.ndarray


def swaps_at_cut(rays: tuple[Ray, ...], l: int, m: int, r: int) -> tuple[Swap, ...]:
    """Pair each crossing basis vector with the relevant destination column."""
    position = {ray: i for i, ray in enumerate(rays)}
    swaps = []
    for i, source in enumerate(rays):
        if not l <= source.t < m:
            continue
        dest = successor(source)
        if dest is None or not m <= dest[0] < r:
            continue
        s, w, y = dest
        xs, ys, matrix = block(w[:s])
        target = tuple(position[Ray(s, w, x)] for x in xs)
        swaps.append(Swap(i, target, matrix[:, ys.index(y)]))
    return tuple(swaps)


def apply_cut(state: np.ndarray, swaps: tuple[Swap, ...]) -> np.ndarray:
    """Direct sum of swaps, with the identity on all orthogonal complements."""
    result = state.copy()
    for swap in swaps:
        target = list(swap.target)
        v = swap.coefficients
        a = state[swap.source]
        b = v.conj() @ state[target]
        result[swap.source] = b
        result[target] += np.multiply.outer(v, a - b)
    return result


def initial_columns(shape: Partition) -> tuple[tuple[Ray, ...], np.ndarray]:
    """Put the star column at every possible root vertex (i-1,w)."""
    inputs, _ = induction_bases(shape)
    rays = tuple(
        Ray(t, w, x)
        for rows in tableaux(shape)
        for w in (tableau_contents(rows),)
        for t in range(len(w) + 1)
        for x in block(w[:t])[0]
    )
    position = {ray: i for i, ray in enumerate(rays)}
    state = np.zeros((len(rays), len(inputs)))
    for k, (index, rows) in enumerate(inputs):
        t, w = index - 1, tableau_contents(rows)
        xs, ys, matrix = block(w[:t])
        for x, weight in zip(xs, matrix[:, ys.index(None)]):
            state[position[Ray(t, w, x)], k] = weight
    return rays, state


def induction_swaps(shape: Partition, *, reverse_order: bool = False):
    """Return the output matrix and the full residual on internal coordinates.

    reverse_order deliberately uses the inverse product on the same inputs
    to check that the tests detect the direction of information flow.
    """
    rays, state = initial_columns(shape)
    schedule = list(cuts(0, sum(shape) + 1))
    for cut in reversed(schedule) if reverse_order else schedule:
        state = apply_cut(state, swaps_at_cut(rays, *cut))
    _, outputs = induction_bases(shape)
    exits = {}
    internal = []
    for i, ray in enumerate(rays):
        if successor(ray) is None:
            exits[terminal(ray)] = i
        else:
            internal.append(i)
    if len(exits) + len(internal) != len(rays) or exits.keys() != set(outputs):
        raise AssertionError("terminal content coordinates do not biject to the output basis")
    return state[[exits[out] for out in outputs]], state[internal]
