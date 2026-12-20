"""Check the greedy transfer schedule, erasure and both tableau conventions."""
from collections import defaultdict
from itertools import combinations, permutations, product
from math import comb, factorial, prod

import pytest

from experiments.streaming_induction import partitions


def parity(w):
    return (-1)**sum(x > y for i, x in enumerate(w) for y in w[i+1:])


def schedule(shape, cap):
    q = max(len(shape), (sum(shape)+cap-1)//cap)
    initial = tuple(shape)+(0,)*(q-len(shape))
    weights = list(initial)
    donors = [i for i in reversed(range(q)) if weights[i] > cap]
    receivers = [j for j in range(q) if weights[j] < cap]
    edges = []
    j = 0
    for i in donors:
        while weights[i] > cap:
            k = receivers[j]
            amount = min(cap-weights[k], weights[i]-cap)
            edges.append((i, k, amount, weights[i]-weights[k]))
            weights[k] += amount
            weights[i] -= amount
            j += weights[k] == cap
    return initial, tuple(weights), edges


def histories(shape, cap):
    initial, target, edges = schedule(shape, cap)
    source = tuple(frozenset(range(a)) for a in initial)
    states = {source: ()}
    for i, j, count, permitted in edges:
        nxt = {}
        for sets, history in states.items():
            assert sets[j] <= sets[i] and len(sets[i]-sets[j]) == permitted
            for choice in combinations(sorted(sets[i]-sets[j]), count):
                dst = list(sets)
                dst[i] = sets[i]-set(choice)
                dst[j] = sets[j]|set(choice)
                dst = tuple(dst)
                assert dst not in nxt
                nxt[dst] = history+tuple((i, j, c) for c in choice)
        states = nxt
    assert len(states) == prod(comb(b, r) for _, _, r, b in edges)
    for sets, history in states.items():
        assert tuple(map(len, sets)) == target
        restored = []
        for c in range(max(shape)):
            missing = [i for i in reversed(range(len(sets))) if c in source[i]-sets[i]]
            added = [j for j in range(len(sets)) if c in sets[j]-source[j]]
            restored.extend((i, j, c) for i, j in zip(missing, added, strict=True))
        assert sorted(restored) == sorted(history)
    return states


def ordered_draws(shape, cap):
    """Factorial digits on nested eligibility sets, using one donor at a time."""
    initial, _, edges = schedule(shape, cap)
    states = {tuple(frozenset(range(a)) for a in initial): 1}
    for i in dict.fromkeys(e[0] for e in edges):
        labels = [j for d, j, r, _ in edges if d == i for _ in range(r)]
        nxt = defaultdict(int)
        for sets, weight in states.items():
            allowed = [sets[i]-sets[j] for j in labels]
            assert all(x <= y for x, y in zip(allowed, allowed[1:]))
            order = sorted(sets[i], key=lambda c: next(
                (t for t, pool in enumerate(allowed) if c in pool), len(labels)))
            for digits in product(*(range(len(s)-l) for l, s in enumerate(allowed))):
                slots = order.copy()
                dst = list(sets)
                for j, digit, pool in zip(labels, digits, allowed, strict=True):
                    c = slots.pop(digit)
                    assert c in pool
                    dst[i] = dst[i]-{c}
                    dst[j] = dst[j]|{c}
                nxt[tuple(dst)] += weight
        states = nxt
    assert set(states.values()) == {prod(factorial(r) for _, _, r, _ in edges)}
    return states.keys()


@pytest.mark.parametrize('shape,cap', [
    ((6, 1, 1), 3), ((5, 4, 2, 1), 3), ((5, 4, 1), 3), ((7, 1), 3),
    ((5, 4, 4, 1, 1), 3), ((6, 5, 2, 1), 4),
])
def test_nested_digits_match_uniform_unordered_choices(shape, cap):
    assert ordered_draws(shape, cap) == histories(shape, cap).keys()


def test_injective_transfers_small_diagrams():
    for n in range(1, 9):
        for shape in partitions(n):
            for t in range(2, n+1):
                histories(shape, t)


def seed(shape, cap, negative):
    terms = {}
    for history in histories(shape, cap).values():
        replacement = {(i, c): j for i, j, c in history}
        blocks = [tuple(replacement.get((i, c), i) for i, a in enumerate(shape) if c < a)
                  for c in range(shape[0])]
        for choices in product(*(permutations(range(len(b))) for b in blocks)):
            w = tuple(b[i] for b, perm in zip(blocks, choices, strict=True) for i in perm)
            assert w not in terms
            terms[w] = prod(map(parity, choices))*(parity(w) if negative else 1)
    return terms


def exchange(w, j, k, negative):
    labels = list(w)
    sign = 1
    for i in [*range(j, k), *reversed(range(j, k-1))]:
        if negative and labels[i] == labels[i+1]:
            sign *= -1
        labels[i], labels[i+1] = labels[i+1], labels[i]
    return tuple(labels), sign


@pytest.mark.parametrize('shape,cap', [
    ((5, 1), 3), ((4, 3, 1), 2), ((4, 4, 1), 3), ((6, 1, 1), 3), ((6, 2, 1), 3),
])
@pytest.mark.parametrize('negative', [True, False])
def test_exact_jucys_murphy_eigenvector(shape, cap, negative):
    # The signed case transposes the diagram, so the contents change sign.
    terms = seed(shape, cap, negative)
    contents = [(c-i)*(-1 if negative else 1) for c in range(shape[0])
                for i, a in enumerate(shape) if c < a]
    for k, eigenvalue in enumerate(contents):
        residual = defaultdict(int)
        for w, amp in terms.items():
            residual[w] -= eigenvalue*amp
            for j in range(k):
                v, sign = exchange(w, j, k, negative)
                residual[v] += amp*sign
        assert not any(residual.values())
