"""Finite reference for a controlled skew action via signed color words.

The left runs cover the whole ambient word. Only the last B domain points
are new. The old input retains its signed prefix chain, and the new input
contains one color per point. The color basis carries a signed permutation
action. Dense enumeration and products below check this reduction, not
the gate count. See docs/qft/routing/skew-action.md.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import product

import numpy as np

if __package__:
    from .double_pieri import cell, chains
    from .pieri_stream import strip_paths, skew_weight
    from .seed_both import biased_seed
    from .streaming_induction import add_row, tableaux, young_generator
    from .strip_lift import extensions
else:
    from double_pieri import cell, chains
    from pieri_stream import strip_paths, skew_weight
    from seed_both import biased_seed
    from streaming_induction import add_row, tableaux, young_generator
    from strip_lift import extensions


def color_bases(base, runs):
    width = sum(h for h, _ in runs)-sum(base)
    inputs = []
    for word in product(range(len(runs)), repeat=width):
        old = tuple((h-word.count(i), sign) for i, (h, sign) in enumerate(runs))
        if any(k < 0 for k, _ in old):
            continue
        inputs.extend((word, path) for path in chains(old) if path[-1] == base)
    left = chains(runs)
    outputs = [(path, word) for end, word in extensions(base, width)
               for path in left if path[-1] == end]
    assert len(inputs) == len(outputs)
    return tuple(inputs), tuple(outputs)


def extend_grid(path, runs, colors):
    """Singleton columns. The fixed old path initializes the live boundary."""
    active = {(((),)+path, ()): 1.}
    for color in colors:
        pending = {(old, ((),), word): amp for (old, word), amp in active.items()}
        for i, (_, sign) in enumerate(runs):
            nxt = defaultdict(float)
            for (old, new, word), amp in pending.items():
                for end, weight in cell(old[0], old[1], new[-1], int(i == color), sign, 1):
                    nxt[old[1:], new+(end,), word] += amp*weight
            pending = nxt
        active = {}
        for (old, new, word), amp in pending.items():
            after = new[-1]
            row = next(i for i, part in enumerate(after, 1)
                       if i > len(old[0]) or old[0][i-1] != part)
            assert add_row(old[0], row) == after
            active[new, word+(row,)] = amp
    return {(front[1:], word): amp for (front, word), amp in active.items()}


@lru_cache(maxsize=128)
def color_transform(base, runs):
    inputs, outputs = color_bases(base, runs)
    position = {key: i for i, key in enumerate(outputs)}
    u = np.zeros((len(outputs), len(inputs)))
    for j, (colors, path) in enumerate(inputs):
        for key, z in extend_grid(path, runs, colors).items():
            u[position[key], j] = z
    return inputs, outputs, u


def adjacent_color(inputs, runs, i, *, omit_sign=False):
    pos = {key: j for j, key in enumerate(inputs)}
    matrix = np.zeros((len(inputs), len(inputs)))
    for j, (w, chain) in enumerate(inputs):
        x, y = w[i:i+2]
        swapped = w[:i]+(y, x)+w[i+2:]
        matrix[pos[swapped, chain], j] = 1 if omit_sign or x != y else runs[x][1]
    return matrix


def action_check(base, end, cutoff, *, omit_sign=False):
    """All adjacent generators, all skew columns and all off-seed leakage."""
    runs, seed = biased_seed(end, cutoff)
    current = ()
    chain = []
    for size, _ in runs:
        start = sum(current)
        for row in seed[start:start+size]:
            current = add_row(current, row)
        chain.append(current)
    inputs, outputs, u = color_transform(base, runs)
    prefix = tableaux(base)[0]
    paths = [path for final, path in extensions(base, sum(end)-sum(base)) if final == end]
    selection = [outputs.index((tuple(chain), path)) for path in paths]
    ids = [tableaux(end).index(prefix+path) for path in paths]
    errors = []
    for i in range(sum(end)-sum(base)-1):
        move = adjacent_color(inputs, runs, i, omit_sign=omit_sign)
        actual = u @ move @ u[selection].T
        expected = np.zeros_like(actual)
        expected[selection] = young_generator(end, sum(base)+i+1)[np.ix_(ids, ids)]
        errors.append(np.linalg.norm(actual-expected))
    return max(errors, default=0.), np.linalg.norm(u.T @ u-np.eye(len(u)))


def chunk_check(base, runs, right):
    """Check the coarse signed-color action against the singleton-column U.

    Group all compatible color words with the same cell counts. The
    coefficient of a sorted color string is positive. Repeated equal
    colors exclude the sector if the two signs disagree.
    """
    if __package__:
        from .double_pieri import _parity
    else:
        from double_pieri import _parity
    inputs, outputs, u = color_transform(base, runs)
    groups = defaultdict(list)
    for idx, (colors, chain) in enumerate(inputs):
        offset, phase = 0, 1
        table = []
        for length, sign in right:
            w = colors[offset:offset+length]
            offset += length
            counts = tuple(w.count(i) for i in range(len(runs)))
            if any(c > 1 and runs[i][1] != sign for i, c in enumerate(counts)):
                phase = 0
            if sign < 0:
                phase *= _parity(w)
            table.append(counts)
        assert offset == len(colors)
        if phase:
            groups[tuple(table), chain].append((idx, phase))
    destination = {key: i for i, key in enumerate(outputs)}
    error = 0.
    for (table, chain), members in groups.items():
        exact = sum(sign*u[:, j] for j, sign in members)/np.sqrt(len(members))
        state = {(((),)+chain, ()): 1.}
        for counts, (_, char) in zip(table, right):
            active = {(old, ((),), tail): amp for (old, tail), amp in state.items()}
            for i, (_, sign) in enumerate(runs):
                nxt = defaultdict(float)
                for (old, new, tail), amp in active.items():
                    for end, coeff in cell(old[0], old[1], new[-1], counts[i], sign, char):
                        nxt[old[1:], new+(end,), tail] += amp*coeff
                active = nxt
            state = defaultdict(float)
            for (old, new, tail), amp in active.items():
                for final, suffix, contents in strip_paths(old[0], sum(counts), char):
                    if final == new[-1]:
                        state[new, tail+suffix] += amp*skew_weight(contents, char)
        actual = np.zeros_like(exact)
        for (new, tail), amp in state.items():
            actual[destination[new[1:], tail]] = amp
        error = max(error, np.linalg.norm(actual-exact))
    return len(groups), error
