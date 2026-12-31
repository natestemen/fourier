"""Small matrix checks for the collective row circuit, with zero-based colors."""
from itertools import product, combinations_with_replacement
from math import factorial, sqrt

import numpy as np
from scipy.linalg import expm

from .sign_grid import words


def ordered_row(blocks, s):
    """Leaves-to-center block from a product of dense star exponentials."""
    center = blocks[0].shape[0]
    total = center + sum(b.shape[1] for b in blocks)
    sweep = np.eye(total, dtype=np.result_type(s, *blocks))
    start = center
    for x in blocks:
        end = start + x.shape[1]
        indices = [*range(center), *range(start, end)]
        gen = np.zeros((len(indices), len(indices)), dtype=sweep.dtype)
        gen[:center, center:] = x
        gen[center:, :center] = -x.conj().T
        sweep[indices] = expm(s * gen) @ sweep[indices]
        start = end
    return sweep[:center, center:]


def radius(count):
    return .5/sqrt(1 + (count - 1).bit_length())


def differentiate(blocks, degree):
    """Centered Lagrange difference on the guaranteed disk."""
    h = radius(len(blocks))/(2*degree)
    out = 0.
    for k in range(1, degree+1):
        weight = ((-1)**(k+1) * factorial(degree)**2 /
                  (k*h*factorial(degree-k)*factorial(degree+k)))
        out = out + weight*(ordered_row(blocks, k*h) - ordered_row(blocks, -k*h))
    return out


def configurations(counts, size):
    """Symmetric particles of each species. Repeated sites are allowed."""
    return list(product(*(combinations_with_replacement(range(size), k)
                          for k in counts)))


def occupation_matrices(hist):
    """Compare the compressed list operator with direct word changes.

    Color 0 is the hidden center. All other colors form one packet.
    Return clean blocks from center to leaves in the word bases.
    """
    size = sum(hist) - 1
    counts = hist[1:]
    cfg = configurations(counts, size)
    source = words((hist[0]-1, *counts))

    def encode(tape):
        return tuple(tuple(i for i, a in enumerate(tape) if a == j)
                     for j in range(1, len(hist)))

    index = {x: i for i, x in enumerate(cfg)}
    central = [index[encode(x)] for x in source]
    annihilators = []
    leaf_indices = []
    direct = []
    start = 0
    for j, count in enumerate(counts):
        left = list(counts)
        left[j] = count-1
        targets = configurations(left, size)
        rank = {x: i for i, x in enumerate(targets)}
        a = np.zeros((len(targets), len(cfg)))
        for col, state in enumerate(cfg):
            for site in set(state[j]):
                rest = list(state[j])
                rest.remove(site)
                key = state[:j] + (tuple(rest),) + state[j+1:]
                a[rank[key], col] = sqrt(state[j].count(site)/size)
        annihilators.append(a)
        tapes = words((hist[0], *left))
        leaf_indices.extend(start + rank[encode(t)] for t in tapes)
        start += len(targets)
        row = {x: i for i, x in enumerate(tapes)}
        changes = np.zeros((len(tapes), len(source)))
        for col, tape in enumerate(source):
            for u, color in enumerate(tape):
                if color == j+1:
                    changes[row[tape[:u]+(0,)+tape[u+1:]], col] = 1
        direct.append(changes)
    stacked = np.vstack(annihilators)
    eig, vec = np.linalg.eigh(stacked.T @ stacked)
    keep = vec[:, eig < 2.5]
    compressed = (stacked[leaf_indices] @ keep) @ keep[central].T / sqrt(2)
    plain = stacked[np.ix_(leaf_indices, central)] / sqrt(2)
    return np.vstack(direct)/sqrt(2*size), plain, compressed, eig


def spin_columns(length):
    """Coupled qubit basis with twice-spin and twice-magnetization labels."""
    vectors = {((), 0): np.ones(1)}
    for k in range(length):
        nxt = {}
        for path in {p for p, _ in vectors}:
            prev = path[-1] if path else 0
            for total in (prev+1, prev-1):
                for z in range(-total, total+1, 2):
                    p = (prev+1+z)/(2*(prev+1))
                    q = 1 - p
                    up, down = ((sqrt(p), sqrt(q)) if total > prev
                                else (-sqrt(q), sqrt(p)))
                    y = np.zeros(2**(k+1))
                    if abs(z-1) <= prev:
                        y[::2] = up*vectors[path, z-1]
                    if abs(z+1) <= prev:
                        y[1::2] = down*vectors[path, z+1]
                    nxt[path + (total,), z] = y
        vectors = nxt
    return vectors
