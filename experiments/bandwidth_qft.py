"""Finite references for moving-window Young induction. No gate simulation."""

from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import cache
from itertools import permutations
from math import factorial, prod, sqrt

import numpy as np

if __package__:
    from .streaming_induction import add_row, fourier_basis, tableaux
    from .strip_lift import digits, extensions
else:
    from streaming_induction import add_row, fourier_basis, tableaux
    from strip_lift import digits, extensions


def bandwidth(g):
    return max((abs(i - v) for i, v in enumerate(g, 1)), default=0)


def decode(ranks, base=0):
    slots = list(range(1, base + 1))
    for k, rank in enumerate(ranks, base + 1):
        slots.insert(rank - 1, k)
    return tuple(slots.index(i) + 1 for i in range(1, len(slots) + 1))


def cells(word):
    counts = Counter()
    result = []
    for row in word:
        counts[row] += 1
        result.append((row, counts[row]))
    return tuple(result)


def content(cell):
    return cell[1] - cell[0]


def _rotate(state, k):
    result = defaultdict(float)
    for order, value in state.items():
        a, b = order[k:k + 2]
        diag = 1 / (content(b) - content(a))
        result[order] += value * diag
        if abs(diag) < 1:
            result[order[:k] + (b, a) + order[k + 2:]] += value * sqrt(1 - diag**2)
    return result


def insert(old, new, rank, recent, b):
    """One unscaled column via the two branches of section 2, one-based rank."""
    assert 1 <= rank <= len(old) + 1 and len(old) + 1 - rank <= b
    assert set(old[-b:]) <= set(recent)
    distances = [abs(content(new) - content(z)) for z in recent]
    scale2 = 1 + 32 * (b + 1) * sum((F(1, 1 + d) for d in distances), F())
    order = old + (new,)
    if any(d < 2 for d in distances):
        assert b + 1 <= scale2
        state = {order: 1.0}
        for k in range(len(old) - 1, rank - 2, -1):
            state = _rotate(state, k)
        return state

    a2 = 2 * sum(F(1, d*d) for d in distances)
    assert (1 + sqrt((b + 1) * a2))**2 <= float(scale2) + 1e-12
    weight = 1.0
    result = defaultdict(float)
    selector_norm2 = 0.0
    for k in range(len(old) - 1, rank - 2, -1):
        diag = 1 / (content(new) - content(order[k]))
        selector_norm2 += (weight * diag)**2 / float(a2)
        state = {order: weight * diag}
        for r in range(k - 1, rank - 2, -1):
            state = _rotate(state, r)
        for word, value in state.items():
            assert word[k + 1] == new
            result[word] += value
        order = order[:k] + (new, order[k]) + order[k + 2:]
        weight *= sqrt(1 - diag**2)
    assert selector_norm2 <= 0.5 + 1e-12 and order[rank - 1] == new
    result[order] += weight
    return result


def column(g, b, batch):
    """Consume ranks, with an actual right path and a moving left word."""
    assert bandwidth(g) <= b and b > 0 and batch > 0
    code = digits(g)
    state = {((), (), ()): 1.0}
    n = len(g)
    m = 0
    while m < n:
        h = min(batch, n - m)
        assert bandwidth(decode(code[m:m + h], m)) <= b
        out = defaultdict(float)
        for (mu, left, right), value in state.items():
            initial = left[-b:]
            for nu, path in extensions(mu, h):
                new = cells(right + path)[m:]
                current = {left: value}
                for j, x in enumerate(new):
                    recent = initial + new[max(0, j - 2*b):j]
                    nxt = defaultdict(float)
                    for word, amp in current.items():
                        terms = insert(word, x, code[m+j], recent, b)
                        for dest, v in terms.items():
                            nxt[dest] += amp * v
                    current = nxt
                factor = sqrt(F(len(tableaux(nu)) * factorial(m),
                                len(tableaux(mu)) * factorial(m+h)))
                for dest, amp in current.items():
                    assert set(dest[-(b+h):]) - set(new) == set(initial)
                    out[nu, dest, right + path] += amp * factor
        state = out
        m += h
    flat = {(nu, tuple(x[0] for x in word), q): val
            for (nu, word, q), val in state.items()}
    return np.array([flat.get(label, 0.0) for label in fourier_basis(n)])


@cache
def offset_law(n, e):
    levels = (2*n + 1).bit_length() + 1
    return sum((F(1, levels * (2 * 2**l + 1)) for l in range(levels)
                if abs(e) <= 2**l), F())


def likelihood(mu, left, path, b, *, scale=32, theta=None):
    """Exact squared factors for (8), with optional small test parameters."""
    n = sum(mu) + len(path)
    theta = theta if theta is not None else F(1, 16*len(path))
    old = cells(left)[-b:]
    new = cells(left + path)[len(left):]
    attempt = F(1, 4) / (1-theta)**len(path)
    target = F(1, 4)
    clip = F(1)
    for j, x in enumerate(new):
        nu = add_row(mu, x[0])
        q = F(len(tableaux(nu)), (sum(mu)+1) * len(tableaux(mu)))
        ds = [abs(content(x)-content(z)) for z in old + new[max(0, j-2*b):j]]
        s2 = 1 + scale * (b+1) * sum(F(1, 1+d) for d in ds)
        r = (1-theta)*q + theta * sum(offset_law(n, d) for d in ds) / len(ds)
        atten = min(1, (1-theta)*q*s2/r)
        attempt *= r * atten / s2
        target *= q
        clip *= min(1, r / ((1-theta)*q*s2))
        mu = nu
    return attempt, target, clip


def cycle_type(g):
    todo = set(range(1, len(g)+1))
    lengths = []
    while todo:
        i = min(todo)
        length = 0
        while i in todo:
            todo.remove(i)
            i = g[i - 1]
            length += 1
        if length > 1:
            lengths.append(length)
    return tuple(sorted(lengths))


def class_bound(n, b):
    inside, sizes = Counter(), Counter()
    for g in permutations(range(1, n+1)):
        key = cycle_type(g)
        sizes[key] += 1
        if bandwidth(g) <= 2*b:
            inside[key] += 1
    for key, count in inside.items():
        multiplicity = Counter(key)
        bound = F(n**len(key) * (4*b)**(sum(key)-len(key)),
                  prod(factorial(v) for v in multiplicity.values()))
        assert count <= bound
    return sum(F(v*v, sizes[k]) for k, v in inside.items())
