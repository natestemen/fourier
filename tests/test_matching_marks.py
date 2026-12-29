"""Check marked exposure, the signed half-Hahn block and the walk signal."""
from collections import defaultdict
from itertools import product
from math import sqrt
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from matching_marks import orbit_analysis, orbit_key, pair_frame  # noqa: E402
from pieri_stream import skew_weight  # noqa: E402
from streaming_induction import shape_of_word  # noqa: E402
from threshold_geometry import labels, matching_basis  # noqa: E402


def compressed(k, a, b):
    """Project the full matching matrix to positive S_a x S_b lines."""
    matches, f = matching_basis(k)
    orbits = defaultdict(list)
    for j, m in enumerate(matches):
        orbits[orbit_key(m, a, b)].append(j)
    young = defaultdict(list)
    for i, (shape, word) in enumerate(labels(k)):
        if word[:a] != (1,)*a:
            continue
        prefix = word[:a+b]
        nu = shape_of_word(prefix)
        if len(nu) > 2 or (len(nu) == 2 and nu[1] > a):
            continue
        c = [prefix[:j+1].count(prefix[j])-prefix[j] for j in range(a, a+b)]
        young[shape, word[a+b:]].append((i, skew_weight(c, 1)))
    assert len(young) == len(orbits)
    orbit_frame = np.zeros((len(matches), len(orbits)))
    for j, ids in enumerate(orbits.values()):
        orbit_frame[ids, j] = 1/sqrt(len(ids))
    young_frame = np.zeros((len(matches), len(young)))
    for j, col in enumerate(young.values()):
        for i, amp in col:
            young_frame[i,j] = amp
    return tuple(orbits), tuple(young), orbit_frame.T @ f.T @ young_frame


@pytest.mark.parametrize('k', range(1, 5))
def test_all_marked_orbits(k):
    for d in range(2*k+1):
        for a in range(2*k-d+1):
            b = 2*k-d-a
            orbits, young, expected = compressed(k, a, b)
            index = {z:i for i,z in enumerate(orbits)}
            actual = np.zeros_like(expected)
            for j, (shape, suffix) in enumerate(young):
                for key, amp in orbit_analysis(shape, suffix, a, b).items():
                    actual[index[key], j] = amp
            np.testing.assert_allclose(actual, expected, atol=1e-13,
                                       err_msg=f"{k=}, {a=}, {b=}, {d=}")


@pytest.mark.parametrize("mag, p, n", product([0, 1, -1, 7, -31], [0, 1], range(5)))
def test_signed_hahn_directions(mag, p, n):
    """Recover the signed spin columns independently from the spin-one Casimir."""
    a = abs(mag)
    t = np.arange(n+1)
    full, split = a+2*t, 2*(n-t)+p
    diagonal = mag**2 + (2*split+1)*full + 2*split
    off = 2*np.sqrt((a+t+1)*(t+1)*split*(split-1))[:-1]
    j_squared = np.diag(diagonal) + np.diag(off, 1) + np.diag(off, -1)
    _, columns = np.linalg.eigh(j_squared)
    columns *= np.sign(columns[-1])  # Positive at t=n for every spin, even for odd n.

    frame = pair_frame(a+2*n+p, mag)
    np.testing.assert_allclose(frame.T, columns, rtol=0, atol=2e-12)
    np.testing.assert_allclose(frame @ columns, np.eye(n+1), rtol=0, atol=2e-12)


@pytest.mark.parametrize("mu, endpoint", [
    ((), (3, 2)), ((2,), (2,)), ((2,), (3, 2, 1)),
    ((4, 2), (5, 3, 1)), ((4, 2), (4, 4, 2)),
    ((4, 4, 2), (5, 5, 3, 1)), ((8, 6, 4, 2), (9, 7, 5, 3)),
])
def test_short_product(mu, endpoint):
    from matching_marks import short_product

    cut, direct = short_product(mu, endpoint)
    np.testing.assert_allclose(cut, direct, atol=2e-14)
    np.testing.assert_allclose(cut.T @ cut, np.eye(len(cut)), atol=2e-14)


@pytest.mark.parametrize("k", [2, 3, 4])
def test_standard_channels_and_signal(k):
    a = b = k-1
    orbits, young, f = compressed(k, a, b)
    computed = np.array([[orbit_analysis(shape, suffix, a, b).get(key, 0.)
                          for shape, suffix in young] for key in orbits])
    data = defaultdict(list)
    for edges, free, bb in orbits:
        bits = dict(free)
        red, blue = 2*k-2, 2*k-1
        matched = int(bool(edges))
        x = matched or bits[red]
        y = matched or (1-bits[blue])
        j = bb+(1-y)
        data[j].append((x, y, matched))
    assert sum(len(block) for block in data.values()) == len(young)
    for j, records in data.items():
        c = k-2*j
        p = c/k
        cols = []
        for x, y, z in records:
            prob = (p if x else 1-p)*(p if y else 1-p)
            if x*y:
                prob *= 1/c if z else 1-1/c
            functions = [1.]
            if 0 < c < k:
                dx = (x-p)/sqrt(p*(1-p))
                dy = (y-p)/sqrt(p*(1-p))
                functions.extend((dx, dy, dx*dy))
            if c >= 2:
                functions.append((z-x*y/c)/(p*sqrt((1-1/c)/c)))
            cols.append(np.array(functions)*sqrt(prob))
        h = np.stack(cols)
        np.testing.assert_allclose(h @ h.T, np.eye(len(h)), atol=2e-14)

    # Compare the signed block to literal powers of the walk on actual pair lists.
    matches, _ = matching_basis(k)
    lookup = {key:i for i, key in enumerate(orbits)}
    u = np.ones(k)/sqrt(k)
    refl = 2*np.outer(u, u)-np.eye(k)
    by_orbit = np.zeros(len(orbits))
    fast = np.zeros(len(orbits))
    degree = 11
    for m in matches:
        bits = tuple([0]*a+[1]*b+[0, 1])
        signs = [1 if bits[i] != bits[j] else -1 for i, j in m]
        signal = u @ np.linalg.matrix_power(refl @ np.diag(signs), degree) @ u
        key = orbit_key(m, a, b)
        _, free, bb = key
        j = bb+dict(free).get(2*k-1, 0)
        by_orbit[lookup[key]] = signal
        fast[lookup[key]] = np.cos(degree*np.arccos(1-4*j/k))
        assert abs(signal-fast[lookup[key]]) < 1e-13
    np.testing.assert_allclose(f.T @ (by_orbit[:, None]*f),
                               computed.T @ (fast[:, None]*computed), atol=1e-13)


@pytest.mark.parametrize("m", range(2, 8))
def test_pair_test_contraction(m):
    from streaming_induction import partitions, tableaux, young_generator

    for part in partitions(m):
        shape = tuple(part)
        words = tableaux(shape)
        ident = np.eye(len(words))
        minus = [(ident-young_generator(shape, j))/2 for j in range(m-1, 0, -2)]
        deficit = m-shape[0]
        mean = sum(np.trace(p) for p in minus)/len(words)
        assert mean+1.e-12 >= deficit/4
        proj = ident
        for h, p in enumerate(minus, 1):
            # By conjugacy move the selected negative pairs to the end.
            proj = proj @ p
            for i, w in enumerate(words):
                subdeficit = m-2*h-w[:m-2*h].count(1)
                if subdeficit > deficit-h:
                    np.testing.assert_allclose(proj[i], 0., atol=1.e-13)
