"""Dense check of a change of right carrier at a partial signed-color cut.

At a cut after the first p left colors, a position on the right is either
a pending color or a skew box. The color prefix and suffix chains meet at
different endpoints. Keep both, including the endpoint before induction.
"""

from collections import defaultdict
from functools import lru_cache

import numpy as np

if __package__:
    from .double_pieri import cell
    from .skew_action import color_transform, adjacent_color, extend_grid
    from .streaming_induction import add_row, added_row
else:
    from double_pieri import cell
    from skew_action import color_transform, adjacent_color, extend_grid
    from streaming_induction import add_row, added_row


def _prefix(colors, path, runs, p):
    active = tuple(z for z in colors if z < p)
    for (left, word), amp in extend_grid(path[:p], runs[:p], active).items():
        steps = iter(word)
        # A positive entry is a row. A negative entry denotes color -1-z.
        mixed = tuple(next(steps) if z < p else -1-z for z in colors)
        yield (left, path[p-1:], mixed), amp


@lru_cache(maxsize=2048)
def _suffix(label, runs):
    left, old, mixed = label
    p = len(left)
    live = {(old, ()): 1.}
    for z in mixed:
        after = defaultdict(float)
        for (path, word), a in live.items():
            top = add_row(path[0], z) if z > 0 else path[0]
            fronts = {(top,): a}
            for i in range(p, len(runs)):
                updated = defaultdict(float)
                for new, u in fronts.items():
                    for shape, c in cell(path[i-p], path[i-p+1], new[-1],
                                         int(z == -1-i), runs[i][1], 1):
                        updated[new+(shape,)] += u*c
                fronts = updated
            for new, v in fronts.items():
                after[new, word+(added_row(path[-1], new[-1]),)] += v
        live = after
    return tuple(((left+path[1:], word), a) for (path, word), a in live.items())


def partial_action(labels, runs, i, *, omit_sign=False):
    """Right adjacent generator on the mixed word at the cut."""
    position = {label: j for j, label in enumerate(labels)}
    a = np.zeros((len(labels), len(labels)))
    for j, (left, old, word) in enumerate(labels):
        x, y = word[i:i+2]
        if x < 0 or y < 0:
            off = 1 if omit_sign or x != y else runs[-1-x][1]
        else:
            base = old[0]
            for row in word[:i]:
                if row > 0:
                    base = add_row(base, row)
            mid = add_row(base, x)
            top = add_row(mid, y)
            diagonal = 1/((top[y-1]-y)-(mid[x-1]-x))
            a[j, j] = diagonal
            off = np.sqrt(1-diagonal**2)
        if off:
            swap = word[:i]+(y, x)+word[i+2:]
            a[position[left, old, swap], j] += off
    return a


def check_cut(base, runs, p, *, omit_sign=False):
    if not 0 < p < len(runs):
        raise ValueError("need an interior color cut")
    inputs, outputs, total = color_transform(base, runs)
    temporary = [list(_prefix(w, path, runs, p)) for w, path in inputs]
    labels = tuple(sorted({z for column in temporary for z, _ in column}))
    pos = {label: i for i, label in enumerate(labels)}
    dest = {label: i for i, label in enumerate(outputs)}
    pre = np.zeros((len(labels), len(inputs)))
    post = np.zeros((len(outputs), len(labels)))
    for j, column in enumerate(temporary):
        for label, amp in column:
            pre[pos[label], j] += amp
    for j, label in enumerate(labels):
        for end, amp in _suffix(label, runs):
            post[dest[end], j] += amp
    if len(inputs) != len(labels):
        raise AssertionError("non-square partial transformation")
    err = max(np.linalg.norm(post @ pre-total),
              np.linalg.norm(pre.T @ pre-np.eye(len(inputs))),
              np.linalg.norm(post.T @ post-np.eye(len(inputs))))
    action_err = 0.
    for i in range(len(inputs[0][0])-1):
        full = adjacent_color(inputs, runs, i)
        mid = partial_action(labels, runs, i, omit_sign=omit_sign)
        action_err = max(action_err, np.linalg.norm(pre @ full-mid @ pre),
                         np.linalg.norm(post @ mid-total @ full @ pre.T))
    return len(inputs), float(err), float(action_err)
