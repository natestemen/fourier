"""Components of the labelled arbitrary-shuffle construction."""

from fractions import Fraction
from itertools import product
from math import prod
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from pieri_parking import (  # noqa: E402
    masses, park, probabilities, proposal, reference, special, trial,
)
from pieri_stream import add_content, add_row, step, strip_paths  # noqa: E402
from streaming_induction import partitions  # noqa: E402


@pytest.mark.parametrize("reverse", [False, True])
def test_exact_laws_against_active_young_rotations(reverse):
    for size in range(6):
        for shape in partitions(size):
            old = tuple(shape)
            for k in range(4):
                for emitted, _, _ in strip_paths(old, k, 1):
                    fixed = list(masses(old, emitted, not reverse))
                    if not reverse:
                        fixed.append(None)
                    for z in fixed:
                        law = probabilities(old, emitted, z, reverse)
                        signed = reference(old, emitted, z, reverse)
                        assert law.keys() == signed.keys()
                        assert sum(law.values()) == 1
                        for x, a in signed.items():
                            assert abs(float(law[x])-a*a) < 2e-13
                            assert (a > 0) == (x is None or z is None or
                                               (z > x if reverse else x > z))


def test_repeated_centers_and_merges():
    centers = [5, 23, -4, 5, -1, 38, 5, 5, 120, 72, 85, 86, 120]
    sites = set()
    budget = 4
    for t, center in enumerate(centers, 1):
        park(sites, center, budget)
        assert len(sites) <= t*(2*budget+1)
        for x in set(range(-30, 155))-sites:
            for r in (1, 3, 7, 15, 31, 63, 127):
                assert budget*sum(x-r <= s < x for s in centers[:t]) <= r
                assert budget*sum(x < s <= x+r for s in centers[:t]) <= r


@pytest.mark.parametrize("reverse", [False, True])
def test_window_with_static_tail_detour_and_cancelled_sites(reverse):
    # Large empty gaps leave nonempty *and* changing static tails.
    old = (100000, 80000, 60000, 40000, 20000)
    emitted = old
    trajectory = []
    for letter, chosen in [(1, 1), (0, 3), (3, 1), (0, 1), (0, 4), (4, 4)]:
        p = add_content(old, letter) if letter else None
        q = add_content(emitted, chosen)
        new, end, _, _ = next(item for item in step(old, emitted, letter, 1)
                              if item[2] == chosen)
        trajectory.append((old, emitted, p, new, end, q))
        old, emitted = new, end
    first = trajectory[-1][3:5] if reverse else trajectory[0][:2]
    frozen = masses(*first, reverse)
    centers = []
    covered = 0
    h = len(trajectory)
    for old, emitted, p, new, end, q in trajectory[::(-1 if reverse else 1)]:
        fixed = q if reverse else p
        sites = special(centers, sum(end)+h, fixed, h, reverse)
        static = proposal(frozen, fixed, h)
        if any(a > b for a, b in zip(new, emitted)) or len(new) > len(emitted):
            law = {fixed: Fraction(1)}
        else:
            law = probabilities(new, emitted, fixed, reverse)
        covered += len(law.keys()-sites)
        raw = trial(law, sites, static)
        assert min(raw.values()) >= 0 and sum(raw.values()) == 1
        for x in law:
            assert raw[x in sites, x, True] == law[x]/64
        assert sum(v for (_, _, success), v in raw.items() if success) == Fraction(1, 64)
        centers.extend(x for x in (p, q) if x is not None)
    assert covered > 0


def test_conditional_state_of_three_attempts():
    law = {1: Fraction(1, 7), 2: Fraction(3, 7), 3: Fraction(3, 7)}
    raw = trial(law, {1}, {2: Fraction(1, 2), 3: Fraction(1, 2)})
    p = Fraction(1, 64)
    for slots in product(raw, repeat=3):
        first = next((i for i, rec in enumerate(slots) if rec[2]), None)
        if first is None:
            continue
        name = slots[first][1]
        geometric = (1-p)**first * p
        conditioned = prod(raw[s]/(1-p) for s in slots[:first])
        free = prod(raw[s] for s in slots[first+1:])
        assert prod(raw[s] for s in slots) == law[name]*geometric*conditioned*free


def test_joint_window_across_old_starts_masks_and_carriers():
    import numpy as np
    from pieri_parking import window_matrix

    labels, paths, matrix = window_matrix((4, 3, 1), (3, 2, 1), 4)
    assert len(set(old for old, _ in labels)) >= 3
    assert len(set(row.count(0) for _, row in labels)) >= 3
    assert len(paths) == len(labels)
    assert np.any(np.sum(abs(matrix) > 1e-10, axis=1) > 1)
    np.testing.assert_allclose(matrix.T @ matrix, np.eye(len(labels)), atol=2e-14)

    # Old translated shape (2,1), old slots 0,2,3. Both Young generators.
    pair = [labels.index(((2, 2, 1), word)) for word in [(1, 0, 1, 2), (1, 0, 2, 1)]]
    carrier = matrix[:, pair]

    def generator(i):
        g = np.zeros_like(matrix)
        for j, q in enumerate(paths):
            d = q[i+1]-q[i]
            g[j, j] = 1/d
            if abs(d) > 1:
                swap = q[:i]+(q[i+1], q[i])+q[i+2:]
                g[paths.index(swap), j] = (1-1/d**2)**.5
        return g

    first = generator(0) @ generator(1) @ generator(0)
    second = generator(2)
    np.testing.assert_allclose(first @ carrier, carrier @ np.diag([1., -1.]), atol=2e-14)
    young = np.array([[-.5, 3**.5/2], [3**.5/2, .5]])
    np.testing.assert_allclose(second @ carrier, carrier @ young, atol=2e-14)


def test_seed_mass_against_independent_hook_formula():
    from math import comb, factorial
    from pieri_parking import seed_probability

    def dimension(shape):
        hooks = (v-j+sum(t >= j for t in shape[i:])
                 for i, v in enumerate(shape) for j in range(1, v+1))
        return factorial(sum(shape))//prod(hooks)

    for w in range(1, 7):
        for b in range(1, 8):
            for stars in (1, w, 2*w, b*w, 2*b*w):
                total = 0
                for d in range(max(0, w-stars), w+1):
                    shape = (stars+d,)+(w,)*(b-1)+(w-d,)
                    p = seed_probability(w, b, stars, d)
                    expected = Fraction(dimension(shape), comb(stars+w*b, stars)*dimension((w,)*b))
                    assert p == expected
                    if stars == b*w and b >= 2:
                        assert p >= Fraction(1, (12*w)**w)
                    total += p
                assert total == 1


def test_flat_seed_diagonals_in_a_nontrivial_old_carrier():
    """Young actions give shape projectors via total transposition content."""
    from itertools import combinations
    import numpy as np
    from pieri_parking import seed_probability

    # Old (2,2), two stars. Each old tableau is encoded by a content order.
    basis = []
    for occupied in combinations(range(6), 4):
        for contents in [(0, 1, -1, 0), (0, -1, 1, 0)]:
            letters = iter(contents)
            basis.append(tuple(next(letters) if i in occupied else None for i in range(6)))
    eye = np.eye(len(basis))
    generators = []
    for i in range(5):
        g = np.zeros_like(eye)
        for j, word in enumerate(basis):
            a, b = word[i:i+2]
            swap = word[:i]+(b, a)+word[i+2:]
            if a is None or b is None:
                g[basis.index(swap), j] = 1.
            else:
                g[j, j] = 1/(b-a)
                if abs(b-a) > 1:
                    g[basis.index(swap), j] = (1-1/(b-a)**2)**.5
        generators.append(g)
    jm = np.zeros_like(eye)
    total = np.zeros_like(eye)
    for g in generators:
        jm = g @ jm @ g + g
        total += jm
    values = [-3, 0, 5]  # (2,2,2), (3,2,1), (4,2)
    for d, eigenvalue in enumerate(values):
        projector = eye
        for other in values:
            if other != eigenvalue:
                projector = projector @ (total-other*eye)/(eigenvalue-other)
        np.testing.assert_allclose(projector @ projector, projector, atol=1e-13)
        p = float(seed_probability(2, 2, 2, d))
        np.testing.assert_allclose(np.diag(projector), p, atol=1e-13)
