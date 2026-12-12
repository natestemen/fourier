"""Exact bookkeeping for the capped two-child decoder recursion.

Products are *squares* of the stripped square-root-binomial path costs,
not elementary gate estimates. Repeated uses of the same child degree
still count as separate nodes in the binary recursion tree.
"""

from __future__ import annotations

import argparse
from functools import cache
from math import comb, factorial


def _positive(m: int) -> None:
    if isinstance(m, bool) or not isinstance(m, int) or m < 1:
        raise ValueError("degree must be a positive integer")


def cutoff(m: int) -> int:
    _positive(m)
    # bit_length(m) = ceil(log2(m+1)), even at exact powers of two.
    return max(6, m // m.bit_length() ** 2)


def depth_bound(m: int) -> int:
    """Geometric height certificate, using integers only."""
    threshold = cutoff(m)
    if m <= threshold:
        return 0
    left, right, depth = m - 2, threshold - 2, 0
    # Both children satisfy child - 2 <= 2(n - 2)/3.
    while left > right:
        left *= 2
        right *= 3
        depth += 1
    return depth


def path_resources(m: int, *, degree_guard: int = 16_384) -> dict:
    """Count both children, with one top-level cutoff for the entire run.

    ``outer_squared`` is max over paths of product binomial(n, floor(n/3)).
    ``including_leaf_squared`` also charges factorial(leaf), the square
    of the stripped candidate-stack benchmark. No floating-point
    logarithms, precision costs, sample multipliers, or voting factors
    occur in this finite check.
    """
    threshold = cutoff(m)
    _positive(degree_guard)
    if m > degree_guard:
        raise ValueError("degree exceeds exact integer resource guard")

    @cache
    def visit(n):
        if n <= threshold:
            return 0, 1, 1, 0, 1, factorial(n), n
        b = n // 3
        index = comb(n, b)
        x, y = visit(n - b), visit(2 * b)
        return (
            1 + max(x[0], y[0]), 1 + x[1] + y[1], x[2] + y[2],
            n + max(x[3], y[3]), index * max(x[4], y[4]),
            index * max(x[5], y[5]), max(x[6], y[6]),
        )

    depth, nodes, leaves, degree_sum, outer, with_leaf, largest_leaf = visit(m)
    upper_depth = depth_bound(m)
    return dict(degree=m, cutoff=threshold, depth=depth, depth_bound=upper_depth,
                binary_nodes=nodes, binary_leaves=leaves, largest_leaf=largest_leaf,
                max_internal_degree_sum=degree_sum, outer_squared=outer,
                including_leaf_squared=with_leaf)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("degree", type=int)
    report = path_resources(parser.parse_args().degree)
    for key, value in report.items():
        if key.endswith("_squared"):
            # Exact powers may exceed decimal integer printing limits.
            print(f"{key}: positive integer of {value.bit_length()} bits")
        else:
            print(f"{key}: {value}")
