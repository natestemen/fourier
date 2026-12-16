"""Two ordered insertions via the commuting right S2, in Young's convention.

Let m=|lambda| and n=m+2.  The basis label (a,b) means the images of m+1,n.
The other images are increasing, so reversing a,b is *exactly* right
multiplication by sigma_(n-1), with no lambda-dependent cocycle.  The two
insertion digits are i=a-[a>b], j=b.  On the output the same operation is
Young's seminormal generator on the two-box skew path, not a swap of
the two new row letters.  Same-row and same-column strips have opposite
parities.  A disconnected strip has both parities, one copy of each.

For a<b and parity e, form the normalized signed input pair and the
matching unit skew vector v_e.  The fused matrix on this sector is

 sqrt(2*d_mu / (n*(n-1)*d_lambda)) * [rho_mu(t_b t_a) (P,v_e)]_Q.

The direct formula does not sum over an intermediate left tableau.  Its
selected representative admits one descending sweep of overlapping
generators.  The sweep alone is not a clean erasure of the subset label.
These dense numerical references do not establish any gate bound.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, permutations
from math import sqrt
from typing import NamedTuple

import numpy as np

if __package__:
    from .streaming_induction import (
        Partition, Word, add_row, addable_rows, added_row, streaming_column,
        tableau_contents, tableaux, young_generator, young_transversal,
    )
else:
    from streaming_induction import (
        Partition, Word, add_row, addable_rows, added_row, streaming_column,
        tableau_contents, tableaux, young_generator, young_transversal,
    )


class PairInput(NamedTuple):
    a: int
    b: int
    word: Word


class PairOutput(NamedTuple):
    endpoint: Partition
    word: Word
    path: tuple[int, int]


def insertion_digits(n: int, a: int, b: int) -> tuple[int, int]:
    """Undo the shift of the first inserted image caused by the second."""
    if a == b or not (1 <= a <= n and 1 <= b <= n):
        raise ValueError("need two distinct images in 1..n")
    return a - int(a > b), b


@lru_cache(maxsize=None)
def extensions(shape: Partition):
    """Group the one or two possible right paths by final shape."""
    paths = defaultdict(list)
    for u in addable_rows(shape):
        mid = add_row(shape, u)
        for v in addable_rows(mid):
            paths[add_row(mid, v)].append((u, v))
    return tuple((mu, tuple(sorted(uv))) for mu, uv in paths.items())


@lru_cache(maxsize=None)
def pair_bases(shape: Partition):
    n = sum(shape) + 2
    inputs = tuple(PairInput(a, b, p) for a, b in permutations(range(1, n+1), 2)
                   for p in tableaux(shape))
    outputs = tuple(PairOutput(mu, q, path) for mu, paths in extensions(shape)
                    for path in paths for q in tableaux(mu))
    return inputs, outputs


def pair_sequential(shape: Partition) -> np.ndarray:
    """Composition reference retaining the right path through both steps."""
    inputs, outputs = pair_bases(shape)
    pos = {key: i for i, key in enumerate(outputs)}
    result = np.zeros((len(outputs), len(inputs)), dtype=complex)
    for col, (a, b, p) in enumerate(inputs):
        i, j = insertion_digits(sum(shape)+2, a, b)
        for mid, c1 in streaming_column(i, p).items():
            u = added_row(shape, mid.endpoint)
            for out, c2 in streaming_column(j, mid.word).items():
                v = added_row(mid.endpoint, out.endpoint)
                result[pos[out.endpoint, out.word, (u, v)], col] += c1*c2
    return result


def pair_direct(shape: Partition) -> np.ndarray:
    """Ordered cosets via the direct matrix coefficient, with no S2 split."""
    inputs, outputs = pair_bases(shape)
    n = sum(shape)+2
    d = len(tableaux(shape))
    block = np.empty((len(outputs), len(inputs)))
    start = 0
    for mu, paths in extensions(shape):
        basis = tableaux(mu)
        stop = start + len(basis)*len(paths)
        factor = sqrt(len(basis) / len(inputs))
        cols = [basis.index(p + path) for path in paths for p in tableaux(shape)]
        for h, (a, b) in enumerate(permutations(range(1, n+1), 2)):
            i, j = insertion_digits(n, a, b)
            action = young_transversal(mu, n, j) @ young_transversal(mu, n-1, i)
            entries = action[:, cols].reshape(len(basis), len(paths), d)
            block[start:stop, h*d:(h+1)*d] = factor * entries.transpose(1, 0, 2).reshape(-1, d)
        start = stop
    return block


def skew_vector(shape: Partition, paths, sign: int) -> np.ndarray | None:
    """Analytic S2 eigenvector. Fix the first nonzero entry positive."""
    if sign not in (-1, 1):
        raise ValueError("sign must be +1 or -1")
    x, y = tableau_contents(tableaux(shape)[0] + paths[0])[-2:]
    distance = y-x
    if len(paths) == 1:
        if abs(distance) != 1:
            raise ValueError("a forced pair must occupy adjacent cells")
        return np.ones(1) if sign == distance else None
    if len(paths) != 2 or abs(distance) <= 1 or paths[0][::-1] != paths[1]:
        raise ValueError("invalid two-box extension")
    return np.array([sqrt((1 + sign/distance)/2), sign*sqrt((1 - sign/distance)/2)])


def sweep_indices(n: int, a: int, b: int) -> tuple[int, ...]:
    """Generator application order for increasing image pairs."""
    if not 1 <= a < b <= n:
        raise ValueError("the representative sweep requires increasing images")
    # In t_b^(n) t_a^(n-1) move sigma_(j+1) before every remaining sigma_k,
    # k<j. Their index difference is at least two, so they commute.
    return tuple(k for j in range(n-2, 0, -1) for k, lower in ((j, a), (j+1, b))
                 if k >= lower)


@dataclass(frozen=True)
class Sector:
    sign: int
    source: np.ndarray  # columns in ordered-image coordinates
    target: np.ndarray  # columns in skew-path coordinates
    matrix: np.ndarray  # from unordered pairs to (final shape, left word)


def pair_sectors(shape: Partition) -> tuple[Sector, Sector]:
    """Construct the two parity transforms directly, not by projecting U."""
    inputs, outputs = pair_bases(shape)
    n = sum(shape)+2
    d = len(tableaux(shape))
    half = len(inputs)//2
    pairs = tuple(combinations(range(1, n+1), 2))
    src = {key: i for i, key in enumerate(inputs)}
    dst = {key: i for i, key in enumerate(outputs)}
    sectors = []
    for sign in (1, -1):
        source = np.zeros((len(inputs), half))
        target = np.zeros((len(outputs), half))
        block = np.empty((half, half))
        for h, (a, b) in enumerate(pairs):
            for i, p in enumerate(tableaux(shape)):
                source[src[a, b, p], h*d+i] = 1/sqrt(2)
                source[src[b, a, p], h*d+i] = sign/sqrt(2)
        start = 0
        for mu, paths in extensions(shape):
            coeff = skew_vector(shape, paths, sign)
            if coeff is None:
                continue
            basis = tableaux(mu)
            stop = start + len(basis)
            seeds = np.zeros((len(basis), d))
            for path, weight in zip(paths, coeff):
                for i, p in enumerate(tableaux(shape)):
                    seeds[basis.index(p+path), i] = weight
                for i, q in enumerate(basis):
                    target[dst[mu, q, path], start+i] = weight
            for h, (a, b) in enumerate(pairs):
                action = seeds
                for k in sweep_indices(n, a, b):
                    action = young_generator(mu, k) @ action
                block[start:stop, h*d:(h+1)*d] = sqrt(len(basis)/half)*action
            start = stop
        if start != half:
            raise AssertionError("Pieri dimension sum does not match the input parity sector")
        sectors.append(Sector(sign, source, target, block))
    return tuple(sectors)


def pair_fused(shape: Partition) -> np.ndarray:
    """Reassemble the signed blocks on the original ordered bases."""
    return sum(s.target @ s.matrix @ s.source.T for s in pair_sectors(shape))


if __name__ == "__main__":
    from fourier.diagrams import partitions

    for m in range(6):
        count = 0
        worst = 0.0
        for part in partitions(m):
            shape = tuple(part)
            current = pair_fused(shape)
            count += len(current)
            worst = max(worst, np.max(np.abs(current-pair_sequential(shape))))
        print(f"m={m} columns={count} max entry discrepancy={worst:.3g}")
