"""Independent small checks for docs/qft/routing/carrier-resources.md."""

from itertools import permutations, product
from math import sqrt
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from band_routing import panel_stages  # noqa: E402
from pieri_stream import transpose  # noqa: E402
from seed_both import reference  # noqa: E402
from streaming_induction import fourier_basis, partitions, tableaux, young_generator  # noqa: E402
from strip_lift import digits, representation  # noqa: E402


@pytest.mark.parametrize("shape", [(1,), (2,), (2, 1), (2, 2), (3, 1)])
def test_actual_extraction_in_two_entangled_copies(shape):
    """Compare every complex column, including the unwanted shape rows."""
    n = sum(shape)
    basis = tableaux(shape)
    d = len(basis)
    group = tuple(permutations(range(1, n+1)))
    # Mix copy and carrier coordinates by a phase-sensitive isometry.
    rng = np.random.default_rng(451)
    z = rng.standard_normal((2*d, 2*d)) + 1j*rng.standard_normal((2*d, 2*d))
    copies, _ = np.linalg.qr(z)
    actions = np.array([
        copies @ np.kron(np.eye(2), representation(shape, g)) @ copies.conj().T
        for g in group
    ])
    actual = np.einsum("fg,gab,bj->faj", reference(n), actions, copies) / sqrt(len(group))
    expected = np.zeros_like(actual)
    for row, (nu, left, right) in enumerate(fourier_basis(n)):
        if nu == shape:
            for copy in (0, 1):
                i, j = copy*d+basis.index(left), copy*d+basis.index(right)
                expected[row, :, j] = copies[:, i] / sqrt(d)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=3e-14)


def test_separate_slot_padding_and_multiplicity():
    for w, j in product(range(1, 17), range(1, 8)):
        u = (w+j-1)//j
        for a, b in product(range(w+1), repeat=2):
            slots = [[min(u, max(0, v-i*u)) for i in range(j)] for v in (a, b)]
            assert list(map(sum, slots)) == [a, b]
            # Empty chunks retain their public locations on both axes.
            active = [(side, i*u+k) for side in [1, 0]
                      for i, length in enumerate(slots[side]) for k in range(length)]
            assert active == [(1, x) for x in range(b)] + [(0, x) for x in range(a)]
    for t, j in product(range(1, 8), (1, 2, 5, 8)):
        stages = list(panel_stages(j, j, t))
        assert len(stages) <= t*t + 4*t
        occurrences = 2*sum(len(s.horizontal) + len(s.vertical) for s in stages)
        occurrences += 4*j*t  # one final reset for all bands
        assert occurrences <= 24*j*t**3
        assert 4*(occurrences+8*j+24*j) <= 224*j*t**3
        pairs = sum(len(s.swaps) for s in stages)
        assert pairs <= 3*j*j*t*t


def test_direct_action_masks_for_all_small_permutations():
    for n in range(8):
        for g in permutations(range(1, n+1)):
            # Rank digits of the original input, before the first move.
            offsets = {value: i-r for i, (value, r) in enumerate(zip(g, digits(g)), 1)}
            live = list(g)
            for i in range(n):
                for k in range(n-1, i, -1):
                    if k <= i+offsets[i+1]:
                        live[k-1], live[k] = live[k], live[k-1]
            assert tuple(live) == tuple(range(1, n+1))


def test_parity_transpose_conjugates_all_adjacent_actions():
    for n in range(2, 8):
        for part in partitions(n):
            shape = tuple(part)
            transposed = transpose(shape)
            basis = tableaux(shape)
            target = tableaux(transposed)
            change = np.zeros((len(target), len(basis)))
            for col, word in enumerate(basis):
                cells = [(r, word[:i+1].count(r)) for i, r in enumerate(word)]
                sign = (-1)**sum(a > b for i, a in enumerate(cells) for b in cells[i+1:])
                change[target.index(tuple(c for _, c in cells)), col] = sign
            np.testing.assert_array_equal(change.T @ change, np.eye(len(basis)))
            for i in range(1, n):
                np.testing.assert_allclose(
                    change @ young_generator(shape, i),
                    -young_generator(transposed, i) @ change,
                    rtol=0, atol=1e-14,
                )
