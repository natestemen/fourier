"""Check the cover bound on full cuts, skew actions and recursive charges."""
from itertools import combinations, combinations_with_replacement, permutations
from math import factorial
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from frontier_seed import frontier_actions, frontier_transform  # noqa: E402
from panel_swap import _adjacent  # noqa: E402
from pieri_stream import contains  # noqa: E402
from seed_both import reference  # noqa: E402
from streaming_induction import fourier_basis, partitions, tableaux  # noqa: E402
from strip_lift import digits, representation  # noqa: E402


def hook_size(shape):
    return min(i+w for i, w in enumerate(shape+(0,)))


@pytest.mark.parametrize("n", range(1, 5))
def test_all_inverse_columns_at_every_order_ideal(n):
    labels = fourier_basis(n)
    inverse = reference(n).T
    for h in combinations_with_replacement(range(n+1), n):
        cut = frontier_transform(h[::-1])
        state = cut.matrix @ inverse
        support = np.array([[all(contains(lam, vertex) for vertex in path)
                             for lam, _, _ in labels] for _, path in cut.basis])
        np.testing.assert_allclose(state[~support], 0., atol=3e-14, rtol=0)


@pytest.mark.parametrize("right", (True, False))
def test_extractor_support_before_pending_matches_disappear(right):
    # Three letters at the same reach. Projection on a band shape
    # is done on the whole group, including permutations of holes.
    cut = frontier_transform((5, 4, 4, 4, 1))
    _, ops = frontier_actions(cut, 1, 3, right)
    states = cut.matrix @ reference(5).T
    labels = fourier_basis(5)
    mass = np.zeros(len(labels))
    for nu in map(tuple, partitions(3)):
        chars = [np.trace(representation(nu, g)) for g in permutations((1, 2, 3))]
        part = (len(tableaux(nu))/6) * np.einsum("g,gij->ij", chars, ops) @ states
        forbidden = [j for j, (lam, _, _) in enumerate(labels) if not contains(lam, nu)]
        np.testing.assert_allclose(part[:, forbidden], 0., atol=4e-14, rtol=0)
        outside = np.array([[any(hook_size(v) > hook_size(lam) for v in path)
                             for lam, _, _ in labels] for _, path in cut.basis])
        np.testing.assert_allclose(part[outside], 0., atol=4e-14, rtol=0)
        mass += np.linalg.norm(part, axis=0)**2
    np.testing.assert_allclose(mass, 1., atol=5e-14, rtol=0)


def covers(lo, hi):
    for a in range(len(hi)+1):
        for selected in combinations(range(len(hi)), a):
            cols = {j for i, w in enumerate(hi) if i not in selected
                    for j in range(lo[i] if i < len(lo) else 0, w)}
            yield a, len(cols)


@pytest.mark.parametrize("outer_size", range(2, 9))
def test_skew_cover_for_every_constituent(outer_size):
    # Decompose actual matrices by characters, independently of LR tableaux.
    for hi in map(tuple, partitions(outer_size)):
        for length in range(2, min(5, outer_size)+1):
            group = tuple(permutations(range(1, length+1)))
            for lo in map(tuple, partitions(outer_size-length)):
                if not contains(hi, lo):
                    continue
                costs = set(covers(lo, hi))
                if not lo:
                    assert min(a+b for a, b in costs) == hook_size(hi)
                generators = _adjacent(lo, hi)
                skew_char = []
                for g in group:
                    mat = np.eye(len(generators[0]))
                    for j, digit in enumerate(digits(g)):
                        for i in reversed(range(digit-1, j)):
                            mat = generators[i] @ mat
                    skew_char.append(np.trace(mat))
                total = 0
                for nu in map(tuple, partitions(length)):
                    chi = [np.trace(representation(nu, g)) for g in group]
                    mult = np.dot(skew_char, chi)/factorial(length)
                    assert abs(mult-round(mult)) < 1e-12
                    if round(mult):
                        assert all(a >= len(nu) or nu[a] <= b for a, b in costs)
                        total += round(mult)*len(tableaux(nu))
                assert total == skew_char[0]


@pytest.mark.parametrize("ell", (4, 5, 7, 12, 31, 128))
def test_charges_with_all_ranked_turns_and_both_unsorts(ell):
    inv = 1/(2**20 * ell**3)
    small = inv**ell
    assert 512*ell**2 * 5*(4+6*(1+ell))*(1+2*small)*inv < .75
    assert .5+2.5*(4+2*(1+ell))*(1+small)*inv < .75
    assert .51**(1/ell) + 1/(16*ell) < 1-1/(4*ell)
    for n in (2**8, 2**16, 2**40, 2**80):
        for d in (1, 3, int(n**.25), int(n**.4), int(n**.5)):
            base = max(d, d**4/n)
            for b in (1, max(1, base/3), base):
                weight = b*d*(b/base)**(1/ell)
                assert max(b**1.5, min(b**2, n**.25*b**1.25)) <= weight*(1+1e-13)
