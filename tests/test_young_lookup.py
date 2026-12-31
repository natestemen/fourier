"""Finite checks for the all-sizes packed lookup reduction and sparse hash."""

from collections import Counter
from fractions import Fraction
from itertools import permutations, product
from math import factorial, log2
from random import Random

import numpy as np
import pytest


def inverse(g):
    answer = [None] * len(g)
    for i, j in enumerate(g):
        assert answer[j] is None
        answer[j] = i
    return tuple(answer)


def encode(words, w):
    return sum(x << (w * i) for i, x in enumerate(words))


def parity_hash(x, rows):
    return encode([(x & row).bit_count() % 2 for row in rows], 1)


@pytest.mark.parametrize("w,b,r,rows", [(2, 1, 16, (1, 2, 3)), (1, 2, 8, (1, 4))])
def test_fixed_wiring_packs_entire_lists(w, b, r, rows):
    # Small analogue with prescribed parities. The w=2 example uses the
    # proof's actual q and has both empty fibers and non-singleton fibers.
    length, m, q = 1 << w, 1 << r, len(rows)
    v = w * length * b
    assert r // 4 < v <= r // 2
    if w == 2:
        assert q == int(b * log2(factorial(length)) - b * length / w**2)

    reps = {}
    for keys in product(permutations(range(length)), repeat=b):
        packed = encode([x for key in keys for x in key], w)
        reps.setdefault(parity_hash(packed, rows), keys)
    assert len(reps) >= 1 << (q - 1)
    assert w != 2 or len(reps) == 1 << (q - 1)

    # Only this offline loop sees the representatives. Its output is a
    # fixed wiring permutation on all m slots, including unused codes.
    wiring = []
    legal_words = []
    for x in range(m):
        h = x >> (r - q)
        if h not in reps:
            wiring.append(x)
            continue
        legal_words.append(x)
        y = x >> v << v
        for s, key in enumerate(reps[h]):
            for j, i in enumerate(key):
                z = (x >> (w * (s * length + j))) % length
                y |= z << (w * (s * length + i))
        wiring.append(y)
    assert len(set(wiring)) == m
    if w == 2:
        assert tuple(wiring) != inverse(wiring)

    # Sample a complete table conditioned on the favorable event.
    rng = Random(71)
    active = rng.sample(legal_words, m // 4)
    remaining = list(set(range(m)) - set(active))
    rng.shuffle(remaining)
    g = active + remaining
    # Use both inversions on the larger group, including a fixed tail.
    tail = list(range(m, m + 17))
    first = inverse(g + tail)
    middle = [first[i] for i in inverse(wiring)] + tail
    output = inverse(middle)
    assert output == tuple([wiring[x] for x in g] + tail)
    for slot, x in enumerate(active):
        for s, key in enumerate(reps[x >> (r - q)]):
            # Compute the expected pullback independently by reading π(i).
            for i, j in enumerate(inverse(key)):
                source = (x >> (w * (s * length + j))) % length
                target = (output[slot] >> (w * (s * length + i))) % length
                assert source == target


def test_joint_probability_with_coincident_hashes():
    # Two lists of two labels each, two payloads and one hash output.
    # Count canonical hits AND occupied values, not just hash collisions.
    keys = list(product(permutations(range(2)), repeat=2))
    rows = (0b0101,)
    reps, counts = {}, Counter()
    for x in keys:
        h = parity_hash(encode(x[0] + x[1], 1), rows)
        if reps.setdefault(h, x) == x:
            for z in range(16):
                counts[h, z] += 1
    m, active_count = 32, 8
    assert len(counts) == m
    assert set(counts.values()) == {1}
    mass = Fraction(1, len(keys) * 16)
    exact = Fraction(1)
    for i in range(active_count):
        exact *= (len(counts) - i) * mass
    exact *= Fraction(factorial(m - active_count), m**(m - active_count))
    lower = (Fraction(2, 4 * len(keys)))**active_count
    lower *= Fraction(factorial(m), m**m)
    assert exact >= lower


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_collision_formula_including_repeated_samples(k):
    v, q = 8, 3
    strings = [encode(p, 2) for p in permutations(range(4))]
    rows = Counter()
    for samples in product(range(v), repeat=k):
        mask = 0
        for i in samples:
            mask ^= 1 << i
        rows[mask] += 1
    collision = Fraction(0)
    for x, y in product(strings, repeat=2):
        diff = x ^ y
        hits = sum(count for row, count in rows.items() if (diff & row).bit_count() % 2 == 0)
        probability = Fraction(hits, v**k)
        assert probability == (1 + (1 - Fraction(2 * diff.bit_count(), v))**k) / 2
        collision += probability**q
    assert collision / len(strings)**2 >= Fraction(1, 2**q)


def test_parameter_endpoints_and_threshold():
    # These checks don't enumerate the enormous tables of the theorem.
    # At ε=1/4, β² > 1/2, so log₂(1/β²)/M < 1.
    for w in (1024, 2048, 4096):
        length = 1 << w
        for r in (2 * w * length, 4 * w * length - 1, 1 << (2 * w)):
            b = 1 << ((r // (2 * w * length)).bit_length() - 1)
            v = b * w * length
            assert 2 * v <= r < 4 * v
            # d = w maximizes the bound, and log₂(e) < 1.5.
            assert Fraction(1, w) + Fraction(10 * w, b * length) < 1


def test_average_error_wiring_with_padded_tail():
    # One shared choice of B must work on average over the packed inputs.
    # Use nonuniform input weights and concentrate failures on a few inverses.
    group = list(permutations(range(5)))
    inputs = [g + (4,) for g in permutations(range(4))]
    q = (2, 0, 1, 3, 4)

    def compose(a, b):
        return tuple(a[i] for i in b)

    def success(x):
        return Fraction(1, 3) if x[0] == 4 else Fraction(1)

    mean = sum(map(success, group)) / len(group)
    rates = Counter()
    for weight, g in enumerate(inputs, 1):
        first, second = Counter(), Counter()
        for wiring in group:
            x = compose(g, wiring)
            y = compose(inverse(x), inverse(q))
            first[x] += 1
            second[y] += 1
            assert compose(inverse(y), inverse(wiring)) == compose(q, g)
            rates[wiring] += weight * success(x) * success(y)
        assert first == second == Counter(group)
    total_weight = sum(range(1, len(inputs) + 1))
    assert max(rates.values()) >= sum(rates.values()) / len(group) >= total_weight * (2 * mean - 1)


def test_swap_with_discarded_workspace():
    # Work in the basis F|g>.  S then acts by inversion.  A controlled
    # rotation leaks information about one of the 3-cycles to the workspace.
    group = list(permutations(range(3)))
    inv = [group.index(inverse(g)) for g in group]
    swap = np.eye(len(group))[inv]
    i = next(i for i, j in enumerate(inv) if i < j)
    j = inv[i]
    delta = 0.5
    env = np.zeros((len(group), 2))
    env[:, 0] = 1
    env[i] = [1 - delta, np.sqrt(1 - (1 - delta) ** 2)]
    # U restricted to the clean input subspace.
    basis = np.eye(len(group))
    u = np.stack([np.kron(x, e) for x, e in zip(basis, env)]).T
    amplitude = u.T @ np.kron(swap, np.eye(2)) @ u
    for sign in (1, -1):
        psi = (basis[i] + sign * basis[j]) / np.sqrt(2)
        out = (u @ psi).reshape(len(group), 2)
        reduced = out @ out.T
        error = np.linalg.norm(reduced - np.outer(psi, psi), ord="nuc")
        assert error == pytest.approx(delta)
        assert np.trace(swap @ reduced) == pytest.approx(sign * (1 - delta))
    assert amplitude[j, i] ** 2 == pytest.approx((1 - delta) ** 2)
    assert all(amplitude[k, k] == 1 for k, h in enumerate(inv) if k == h)
