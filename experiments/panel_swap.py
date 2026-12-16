"""Dense end-to-end checks of routing two consecutive skew panels.

Each panel saves its small-group irrep and basis index, replaces it by a
biased seed, and compresses to signed runs. Adjacent opposite signs use
the exterior exchange. Equal signs first expand the shorter run into
singletons of the other sign, then recombine those singletons in their
signed skew state. The saved indices return on the opposite panel.
No gate-count claim follows from this explicit enumeration.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import permutations
from math import factorial

import numpy as np

if __package__:
    from .pieri_stream import strip, skew_weight
    from .seed_both import biased_seed
    from .streaming_induction import add_row, partitions, tableaux, young_generator
    from .strip_exchange import _paths, exchange
    from .strip_lift import digits, representation
else:
    from pieri_stream import strip, skew_weight
    from seed_both import biased_seed
    from streaming_induction import add_row, partitions, tableaux, young_generator
    from strip_exchange import _paths, exchange
    from strip_lift import digits, representation


def _chain_basis(base, end, runs):
    """Return all chains and their normalized expansions in skew paths."""
    paths = _paths(base, end)
    columns = defaultdict(lambda: np.zeros(len(paths)))
    for i, (rows, contents) in enumerate(paths):
        j, mid, weight, chain = 0, base, 1., ()
        for width, sign in runs:
            prior = mid
            for r in rows[j:j+width]:
                mid = add_row(mid, r)
            if not strip(prior, mid, sign):
                break
            weight *= skew_weight(contents[j:j+width], sign)
            chain += (mid,)
            j += width
        else:
            assert mid == end
            columns[chain][i] = weight
    if not columns:
        return (), np.empty((len(paths), 0))
    return tuple(columns), np.column_stack(list(columns.values()))


def _opposite(base, end, runs, i):
    """A signed-run swap using only its two neighboring endpoints."""
    original, _ = _chain_basis(base, end, runs)
    new = runs[:i] + (runs[i+1], runs[i]) + runs[i+2:]
    target, _ = _chain_basis(base, end, new)
    pos = {chain: j for j, chain in enumerate(target)}
    result = np.zeros((len(target), len(original)))
    vertical = runs[i][1] == -1
    assert runs[i][1] != runs[i+1][1]
    h = runs[i if vertical else i+1][0]
    for j, chain in enumerate(original):
        block = exchange(chain[i-1] if i else base, chain[i+1], h)
        if vertical:
            terms = zip(block.horizontal, block.matrix[:, block.vertical.index(chain[i])])
        else:
            terms = zip(block.vertical, block.matrix[block.horizontal.index(chain[i]), :])
        for corner, v in terms:
            result[pos[chain[:i]+(corner,)+chain[i+1:]], j] = v
    return new, result


def _swap_run(base, end, runs, i, omit_phase):
    if runs[i][1] != runs[i+1][1]:
        new, u = _opposite(base, end, runs, i)
        return new, u, 0.
    # The expansion matrices are overlaps of the coarse and refined bases.
    # They implement preparing the shorter run's prescribed signed order.
    new = runs[:i] + (runs[i+1], runs[i]) + runs[i+2:]
    j = i if runs[i][0] <= runs[i+1][0] else i+1
    h, sign = runs[j]
    fine = runs[:j] + ((1, -sign),)*h + runs[j+1:]
    _, q = _chain_basis(base, end, runs)
    _, v = _chain_basis(base, end, fine)
    u = v.T @ q
    if omit_phase and sign == -1:
        u = abs(u)
    for k in (reversed(range(i, i+h)) if i == j else range(i, i+h)):
        fine, local = _opposite(base, end, fine, k)
        u = local @ u
    _, v = _chain_basis(base, end, fine)
    _, q = _chain_basis(base, end, new)
    after = v @ u
    out = q.T @ after
    return new, out, np.linalg.norm(after - q @ out)


def run_exchange(base, end, left, right, *, omit_phase=False):
    """Return the full skew-space action on the specified signed subspace."""
    runs = left+right
    _, q = _chain_basis(base, end, runs)
    u = q.T
    leak = 0.
    for j in range(len(right)):
        for i in reversed(range(j, j+len(left))):
            runs, op, loss = _swap_run(base, end, runs, i, omit_phase)
            u = op @ u
            leak = max(leak, loss)
    assert runs == right+left
    _, v = _chain_basis(base, end, runs)
    return v @ u, leak


@lru_cache(maxsize=64)
def _adjacent(base, end):
    """Restrict the actual Young matrices to one fixed preceding tableau."""
    start = sum(base)
    prefix = tableaux(base)[0]
    position = {w: i for i, w in enumerate(tableaux(end))}
    index = [position[prefix+w] for w, _ in _paths(base, end)]
    return tuple(young_generator(end, start+i)[np.ix_(index, index)]
                 for i in range(1, sum(end)-start))


def direct_panel(base, end, a, b):
    """Literal adjacent block permutation on all skew orders."""
    ops = _adjacent(base, end)
    u = np.eye(len(_paths(base, end)))
    for j in range(b):
        for i in reversed(range(j, j+a)):
            u = ops[i] @ u
    return u


def _units(base, end, size, offset, new_offset, right, cutoff):
    """Extract saved indices at the old position and restore at the new."""
    group = tuple(permutations(range(1, size+1)))
    generators = _adjacent(base, end)

    def actions(start):
        for g in group:
            a = np.eye(len(_paths(base, end)))
            for j, digit in enumerate(digits(g)):
                for i in reversed(range(digit-1, j)):
                    a = generators[start+i] @ a
            yield a

    before = np.array(list(actions(offset)))
    after = np.array(list(actions(new_offset)))
    for part in partitions(size):
        shape = tuple(part)
        runs, word = biased_seed(shape, cutoff, right)
        seed = tableaux(shape).index(word)
        weights = np.array([representation(shape, g)[seed] for g in group]).T
        weights *= len(weights)/factorial(size)
        a = np.einsum("ig,gab->iab", weights, before)
        b = np.einsum("ig,gba->iab", weights, after)
        for x, y in zip(a, b):
            yield runs, x, y


def panel_swap(base, end, a, b, cutoff=1, *, omit_phase=False):
    """Return the restored panel swap and maximum local/seed leakage."""
    if a < 1 or b < 1 or sum(end)-sum(base) != a+b or not _paths(base, end):
        raise ValueError("incompatible panel boundaries")
    first = list(_units(base, end, a, 0, b, False, cutoff))
    second = list(_units(base, end, b, a, 0, True, cutoff))
    result = np.zeros((len(_paths(base, end)),)*2)
    leak = 0.
    cache = {}
    for l, before_l, after_l in first:
        for r, before_r, after_r in second:
            encoded = before_l @ before_r
            if (l, r) not in cache:
                cache[l, r] = run_exchange(base, end, l, r, omit_phase=omit_phase)
            action, loss = cache[l, r]
            moved = action @ encoded
            restored = after_r @ after_l @ moved
            leak = max(leak, loss, np.linalg.norm(encoded - action.T @ moved),
                       np.linalg.norm(moved - after_l.T @ after_r.T @ restored))
            result += restored
    return result, leak
