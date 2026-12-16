"""Dense witnesses for the signed-frontier batching obstruction.

At fixed endpoints compare the actual product, the Markov chain obtained
by squaring entries early, and the number of compatible internal paths.
The last two quantities are diagnostics only. See docs/qft/routing/stripe-barrier.md.
"""

from functools import lru_cache
from itertools import product
from math import log2

import numpy as np

if __package__:
    from .double_pieri import cell
    from .signed_tile import _lower, _upper
    from .strip_exchange import exchange
else:
    from double_pieri import cell
    from signed_tile import _lower, _upper
    from strip_exchange import exchange


def schedules(rows, cols):
    """Three linear extensions in coordinates from the northwest."""
    cells = list(product(range(rows), range(cols)))
    return (cells, sorted(cells, key=lambda z: z[::-1]),
            sorted(cells, key=sum))


def _initial(v_lengths, h_lengths, start, end, grid):
    rows, cols = len(v_lengths), len(h_lengths)
    for mask in range(1 << (rows*cols)) if grid else (0,):
        def hit(i, j):
            return (mask >> (i*cols+j)) & 1
        v = [v_lengths[i]-sum(hit(i, j) for j in range(cols)) for i in reversed(range(rows))]
        h = [h_lengths[j]-sum(hit(i, j) for i in range(rows)) for j in range(cols)]
        if min(v+h) < 0:
            continue
        paths = [(start,)]
        for a, sign in [(a, -1) for a in v]+[(a, 1) for a in h]:
            move = _lower if grid and sign < 0 else _upper
            paths = [path+(dest,) for path in paths for dest in move(path[-1], a, sign)]
        for path in paths:
            if path[-1] == end:
                yield path, mask


@lru_cache(maxsize=512)
def _panel_rows(a, middle, c, length):
    b = exchange(a, c, length)
    return tuple(zip(b.horizontal, b.matrix[:, b.vertical.index(middle)], strict=True))


def _step(basis, index, bit, grid, length):
    entries = []
    for j, (path, mask) in enumerate(basis):
        a, middle, c = path[index-1:index+2]
        moves = (cell(middle, a, c, int(bool(mask & bit)), -1, 1)
                 if grid else _panel_rows(a, middle, c, length))
        for new, value in moves:
            dest = path[:index]+(new,)+path[index+1:], mask & ~bit
            entries.append((dest, j, value))
    new_basis = tuple(sorted({s for s, _, _ in entries}))
    position = {label: i for i, label in enumerate(new_basis)}
    u = np.zeros((len(new_basis), len(basis)))
    for label, j, value in entries:
        u[position[label], j] = value
    return new_basis, u


def layers(rows, cols, length, start, end, *, grid, order=None):
    """Use a common length or a pair of run-length vectors in grid order."""
    if isinstance(length, int):
        v, h = (length,)*rows, (length,)*cols
    else:
        v, h = length
        if (len(v), len(h)) != (rows, cols) or min(*v, *h) < 0:
            raise ValueError("invalid run lengths")
    basis = tuple(sorted(_initial(v, h, start, end, grid)))
    if not basis:
        raise ValueError("empty sector")
    if order is None:
        order = schedules(rows, cols)[0]
    used = set()
    for i, j in order:
        if (not 0 <= i < rows or not 0 <= j < cols or (i, j) in used
                or i and (i-1, j) not in used or j and (i, j-1) not in used):
            raise ValueError("not a legal exchange order")
        pos = rows-i+j
        basis, u = _step(basis, pos, 1 << (i*cols+j), grid, v[i])
        used.add((i, j))
        yield (i, j), pos, u


def filter_weights(s):
    """Nonnegative-frequency coefficients of the normalized fourth-power kernel."""
    if s < 1:
        raise ValueError("need a nonempty set of marked cells")
    m = s//4 + 1
    triangle = np.convolve(np.ones(m, dtype=np.int64), np.ones(m, dtype=np.int64))
    kernel = np.correlate(triangle, triangle, mode="full")
    return kernel[len(triangle)-1:]


def filtered_product(sequence, bad_columns):
    """Evaluate the phase-marked product by its polynomial coefficients."""
    terms = [np.eye(sequence[0][2].shape[1])]
    for (_, _, a), bad in zip(sequence, bad_columns, strict=True):
        marked = a * np.asarray(bad)[None, :]
        coeffs = [(a-marked) @ u for u in terms]
        coeffs.append(np.zeros_like(coeffs[0]))
        for i, u in enumerate(terms):
            coeffs[i+1] += marked @ u
        terms = coeffs
    weights = filter_weights(len(terms)-1)
    return sum(c*u for c, u in zip(weights / weights[0], terms))


def entropy(probabilities):
    positive = probabilities[probabilities > 0]
    return float(-np.dot(positive, np.log2(positive))/probabilities.shape[1])


def compose(sequence):
    iterator = iter(sequence)
    _, _, a = next(iterator)
    u, markov, histories = a, a*a, (a != 0).astype(np.int64)
    bits = entropy(markov)
    for _, _, b in iterator:
        u = b @ u
        markov = (b*b) @ markov
        histories = (b != 0).astype(np.int64) @ histories
        bits += entropy(b*b)
    return u, markov, histories, bits


def report(sequence):
    u, markov, histories, bits = compose(sequence)
    return dict(dimension=len(u), max_histories=int(histories.max()),
                max_probability_change=float(np.max(abs(u*u-markov))),
                mean_history_bits=bits, mean_output_bits=entropy(u*u),
                max_output_bits=log2(len(u)))


if __name__ == "__main__":
    for grid in (False, True):
        for r, s in ((1, 2), (2, 1), (2, 2)):
            start = (2, 1)
            # The endpoint area changes by s-r for a growth grid and
            # by r+s for the two increasing panels.
            end = ((2+s-r, 1) if grid else (2+s, 1+r))
            seq = list(layers(r, s, 1, start, end, grid=grid))
            print("grid" if grid else "panel", r, s, report(seq))
