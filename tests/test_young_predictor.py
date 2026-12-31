"""Small checks for the arbitrary-depth permutation predictor reduction."""

from collections import Counter
from itertools import permutations, product
from math import factorial
from random import Random

import pytest


def concatenate(words, width):
    value = 0
    for word in words:
        value = (value << width) | word
    return value


def invert(table):
    assert len(set(table.values())) == len(table)
    assert set(table.values()) == table.keys()
    return {v: k for k, v in table.items()}


@pytest.mark.parametrize("width,lanes", [(1, 2), (2, 2), (1, 4)])
def test_packed_inversions(width, lanes):
    # Construct a legal first map with nontrivial keys, payloads and padding.
    # In each h use the same permutations in a different order over l.
    rng = Random(101)
    length = 1 << width
    high = length**lanes
    low = high**2
    keys = [[rng.sample(range(length), length) for _ in range(lanes)]
            for _ in range(low)]
    bins = {(u, j): rng.sample(range(low), low)
            for u, j in product(range(high), range(length))}
    first, truth = {}, {}
    for h in range(high):
        for l, group in enumerate(rng.sample(keys, low)):
            for j in range(length):
                indices = [perm[j] for perm in group]
                u = h ^ concatenate(indices, width)
                v = bins[u, j].pop()
                first[h, l, j] = (u, v, j)
                payload = (v ^ l) // high
                for s, i in enumerate(indices):
                    shift = width * (lanes - 1 - s)
                    truth[s, h, l, i] = (payload >> shift) % length

    second = {}
    for (u, v, j), (h, l, _) in invert(first).items():
        for s in range(lanes):
            i = ((u ^ h) >> (width * (lanes - 1 - s))) % length
            second[s, u, v, j] = (s, h, l, i)
    actual = {}
    for (s, h, l, i), (_, u, v, j) in invert(second).items():
        actual[s, h, l, i] = ((v ^ l) >> (width * (2 * lanes - 1 - s))) % length
    assert actual == truth


def test_histogram_event_and_low_part_probability():
    # Exhaust all choices for two high parts, two low parts and two
    # positions. The general counting identity also holds with no padding.
    length = high = low = 2
    slots = list(product(range(high), range(low), range(length)))
    common, legal, total = 0, 0, 0
    for keys in product(list(permutations(range(length))), repeat=high * low):
        total += 1
        histograms = [Counter((j, keys[h * low + l][j])
                              for l, j in product(range(low), range(length)))
                      for h in range(high)]
        if histograms[0] != histograms[1]:
            continue
        common += 1
        groups = [(h ^ keys[h * low + l][j], j) for h, l, j in slots]
        assert set(Counter(groups).values()) == {low}
        for values in product(range(low), repeat=len(slots)):
            targets = {(group, l ^ v) for group, (_, l, _), v
                       in zip(groups, slots, values)}
            legal += len(targets) == len(slots)
    assert common * (low + 1)**(length * high * (high - 1)) >= total
    assert legal == common * factorial(low)**(length * high)


def test_invalid_branch_cannot_cancel_bias():
    # Exhaust every possible predicted string, including arbitrary failures.
    for predicted, routed in product(range(16), repeat=2):
        bias = sum((-1)**((predicted & y).bit_count() + (routed & y).bit_count())
                   for y in range(16))
        assert bias == 16 * (predicted == routed)
