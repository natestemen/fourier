"""Compute the permutation selected by an entire geometric JM word at once."""
from itertools import product

import numpy as np


def destinations(n, choices):
    """Wire endpoints by sorted occurrences, then parallel pointer doubling."""
    length = len(choices)
    end = n+2*length
    links = np.arange(end+n)
    last = list(range(n))
    events = [(slot, t, n+2*t+side)
              for t, choice in enumerate(choices)
              for side, slot in enumerate((choice, n-1))]
    for slot, _, node in sorted(events):
        links[last[slot]] = node
        last[slot] = node
    for i, node in enumerate(last):
        links[node] = end+i
    for j in range(n, end, 2):
        links[j], links[j+1] = links[j+1], links[j]
    for _ in range((length+1).bit_length()):
        links = links[links]
    return links[:n]-end


def block(n, a, cap):
    """Exhaust the positive geometric average in the defining representation."""
    result = np.zeros((n, n))
    for r in range(cap):
        for choices in product(range(n-1), repeat=r):
            result[destinations(n, choices), np.arange(n)] += (1-(n-1)/a)*a**(-r)
    return result
