"""Verify the all-shape matching extension and fixed-line construction."""
from fractions import Fraction as F
from math import prod, sqrt
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from plancherel_path import dim, shapes  # noqa: E402
from streaming_induction import add_row, remove_row, young_generator  # noqa: E402
from threshold_domino import (  # noqa: E402
    charges, double, grow, line, line_squared, names, rational, shrink, sparse_rates, update,
)
from threshold_geometry import extend, labels, matching_basis  # noqa: E402


@pytest.mark.parametrize("k", range(1, 13))
def test_domino_laws_and_sparse_coordinates(k):
    for h in shapes(k):
        up = grow(h)
        down = shrink(h)
        assert sum(up.values()) == sum(down.values()) == 1
        assert sparse_rates(h) == {i: k*p for i, p in down.items()}
        before = names(h)
        for i, p in down.items():
            child = remove_row(h, i)
            assert dim(double(h))*p == (2*k-1)*dim(double(child))*grow(child)[i]
            x = 2*h[i-1]-i
            assert update(charges(h), x) == charges(child)
            event = ("row", i) if h[i-1] >= i else ("column", h[i-1])
            assert before[event] == (x, i)
            for key, (y, _) in names(child).items():
                assert key in before
                delta = (-2 if key[0] == "row" else 1) if key == event else 0
                assert y == before[key][0]+delta


@pytest.mark.parametrize("k", range(6))
def test_double_jump_factors(k):
    for h in shapes(k):
        z = F(43, 2)
        for i in grow(h):
            nxt = add_row(h, i)
            x = 2*nxt[i-1]-i-1
            ratio = prod(1/(1-1/(z-y)**2) for y in (x, x+1))
            assert rational(h, z)/rational(nxt, z) == ratio


@pytest.mark.parametrize("k", range(1, 5))
def test_fixed_line_and_generator_invariance(k):
    for half in shapes(k):
        shape = double(half)
        v = line(half)
        assert sum(p for _, p in line_squared(half)) == 1
        for i in range(1, 2*k, 2):
            np.testing.assert_allclose(young_generator(shape, i) @ v, v, atol=2e-15)
        for i in range(2, 2*k, 2):
            w = v.copy()
            for j in [i, i+1, i-1, i]:
                w = young_generator(shape, j) @ w
            np.testing.assert_allclose(w, v, atol=2e-15)


@pytest.mark.parametrize("k", range(1, 5))
def test_fixed_line_matches_full_column_and_suffix_projection(k):
    matches, frame = matching_basis(k)
    pairing = tuple((i, i+1) for i in range(0, 2*k, 2))
    d = prod(range(1, 2*k, 2))
    consecutive = np.concatenate([sqrt(dim(double(h))/d)*line(h) for h in shapes(k)])
    np.testing.assert_allclose(consecutive, frame[:, matches.index(pairing)], atol=2e-15)
    projector = np.eye(len(frame))
    for m in reversed(range(k)):
        projector = projector @ extend(m)
        assert projector.shape == (len(labels(k)), len(labels(m)))
        exact = np.array([set(pairing[m:]) <= set(p) for p in matches])
        np.testing.assert_allclose((projector @ projector.T) @ frame, frame*exact, atol=3e-15)
