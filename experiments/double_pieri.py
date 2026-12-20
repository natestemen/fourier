"""Two-sided signed induction in the double-coset and strip-chain bases.

Dense correctness reference. A character-incompatible cell has no orbit
vector. In each compatible cell we consume the old corner and the cell
count, producing a new corner. No previous path of interior shapes is
part of the output. Explicit permutations and minors are only oracles
for the finite checks, not the proposed gate implementation.
"""

from collections import defaultdict
from functools import lru_cache
from itertools import permutations, product
from math import sqrt

import numpy as np

if __package__:
    from .hecke_hooks import skew_weight as hecke_weight
    from .exterior_window import exterior
    from .pieri_stream import difference, skew_weight, strip_paths
    from .signed_tile import fast_tile, tile_bases
    from .streaming_induction import fourier_basis
else:
    from hecke_hooks import skew_weight as hecke_weight
    from exterior_window import exterior
    from pieri_stream import difference, skew_weight, strip_paths
    from signed_tile import fast_tile, tile_bases
    from streaming_induction import fourier_basis


def _parity(word):
    return (-1)**sum(x > y for j, y in enumerate(word) for x in word[:j])


def orbit_label(perm, left, right):
    """Signs relative to the increasing-within-cells representative.

    Sort each domain run by image. Inside each image run the list now
    consists of increasing groups, one per domain run. Their shuffle
    determines the remaining sign.
    """
    images = []
    phase = 1
    for j, (k, sign) in enumerate(right):
        part = perm[len(images):len(images)+k]
        if sign < 0:
            phase *= _parity(part)
        images.extend((v, j) for v in sorted(part))
    offset = 0
    cells = []
    for h, sign in left:
        selected = [(v, j) for v, j in images if offset < v <= offset+h]
        if sign < 0:
            phase *= _parity([v for v, _ in selected])
        counts = tuple(sum(j == i for _, j in selected) for i in range(len(right)))
        if any(c > 1 and sign != run[1] for c, run in zip(counts, right)):
            return None, 0
        cells.append(counts)
        offset += h
    return tuple(cells), phase


def orbit_basis(left, right):
    n = sum(h for h, _ in left)
    if n != sum(k for k, _ in right):
        raise ValueError("run lengths must give the same size")
    orbits = defaultdict(dict)
    for i, perm in enumerate(permutations(range(1, n+1))):
        table, phase = orbit_label(perm, left, right)
        if phase:
            orbits[table][i] = phase
    matrix = np.zeros((i+1, len(orbits)))
    for j, states in enumerate(orbits.values()):
        for pos, phase in states.items():
            matrix[pos, j] = phase / sqrt(len(states))
    return tuple(orbits), matrix


def chains(runs, t=0.):
    """Expand a chain of signed strips in the left/right path basis."""
    state = {((), ()): 1.}
    for size, sign in runs:
        updated = {}
        for (chain, word), amp in state.items():
            base = chain[-1] if chain else ()
            for end, suffix, contents in strip_paths(base, size, sign):
                weight = hecke_weight(contents, sign, t) if t else skew_weight(contents, sign)
                updated[chain+(end,), word+suffix] = amp*weight
        state = updated
    out = defaultdict(dict)
    for (chain, word), amp in state.items():
        out[chain][word] = amp
    return out


def path_basis(left, right):
    rows = fourier_basis(sum(h for h, _ in left))
    position = {z: i for i, z in enumerate(rows)}
    a, b = chains(left), chains(right)
    labels = tuple((u, v) for u in a for v in b if u[-1] == v[-1])
    mat = np.zeros((len(rows), len(labels)))
    for j, (u, v) in enumerate(labels):
        for p, q in product(a[u], b[v]):
            mat[position[u[-1], p, q], j] = a[u][p]*b[v][q]
    return labels, mat


@lru_cache(maxsize=4096)
def cell(base, r, s, stars, left_sign, right_sign):
    """Column of a signed tile. Canonical stars are LAST in each run."""
    h = sum(r)-sum(base)+stars
    k = sum(s)-sum(base)+stars
    if left_sign == right_sign:
        ins, outs = tile_bases(r, s, h, left_sign)
        return tuple(zip(outs, fast_tile(r, s, h, left_sign)[:, ins.index((base, stars))]))
    if stars > 1:
        raise ValueError("incompatible intersection")
    if right_sign == -1:
        # Mirror so the old window is vertical and insertion horizontal.
        r, s, h = s, r, k
    wedge = exterior(r, s, h)
    label = (None,)*stars + tuple(sorted(difference(base, r)))
    phase = (-1)**(stars*(h-stars))
    result = []
    for xs, amp in zip(wedge.outputs, wedge.matrix[:, wedge.inputs.index(label)]):
        # Vertical: add the selected box in every marked row of s.
        lengths = s+(0,)*(h+1)
        end = tuple(v+int(v-i in xs) for i, v in enumerate(lengths) if v or v-i in xs)
        assert len(difference(s, end)) == h and sum(end) == sum(s)+h
        result.append((end, phase*amp))
    return tuple(result)


def grid_column(table, left, right):
    """A column-major sweep. Merge amplitudes on the live boundary only."""
    states = {(((),)*(len(left)+1), ()): 1.}
    for j, (_, right_sign) in enumerate(right):
        active = {(front, ((),), done): amp for (front, done), amp in states.items()}
        for i, (_, left_sign) in enumerate(left):
            updated = defaultdict(float)
            for (old, new, done), amp in active.items():
                for end, factor in cell(old[0], old[1], new[-1], table[i][j],
                                        left_sign, right_sign):
                    updated[old[1:], new+(end,), done] += amp*factor
            active = updated
        states = {(new, done+(new[-1],)): amp for (old, new, done), amp in active.items()}
    return {(front[1:], done): amp for (front, done), amp in states.items()}


@lru_cache(maxsize=128)
def signed_transform(left, right):
    """Return computational embedding, Fourier embedding and grid matrix."""
    tables, p = orbit_basis(left, right)
    labels, q = path_basis(left, right)
    pos = {label: i for i, label in enumerate(labels)}
    assert len(labels) == len(tables)
    mat = np.zeros((len(labels), len(tables)))
    for j, table in enumerate(tables):
        for key, amp in grid_column(table, left, right).items():
            mat[pos[key], j] = amp
    return p, q, mat
