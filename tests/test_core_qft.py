"""Check full two-index columns, reordered negative letters and core cleanup."""
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from core_qft import core_inverse, core_seed, regroup  # noqa: E402
from seed_both import reference  # noqa: E402
from streaming_induction import fourier_basis, tableaux  # noqa: E402


@pytest.mark.parametrize("n,a,b", [(4, 1, 0), (4, 0, 1), (5, 1, 1), (5, 0, 2),
                                    (5, 1, 0), (5, 0, 1)])
def test_every_column(n, a, b):
    expected = reference(n)
    group = tuple(permutations(range(1, n+1)))
    for i, (lam, p, q) in enumerate(fourier_basis(n)):
        col = core_inverse(lam, p, q, a, b)
        np.testing.assert_allclose([col.get(g, 0.) for g in group], expected[i],
                                   atol=3e-14, rtol=0)


@pytest.mark.parametrize("a,b", [(1, 0), (0, 1), (1, 1)])
def test_multiplicities_and_reordering(a, b):
    shape = (3, 2, 1)
    q = tableaux(shape)[-1]
    expected = reference(6)
    group = tuple(permutations(range(1, 7)))
    for i, (lam, p, right) in enumerate(fourier_basis(6)):
        if lam == shape and q == right:
            col = core_inverse(lam, p, q, a, b)
            np.testing.assert_allclose([col.get(g, 0.) for g in group], expected[i],
                                       atol=3e-14, rtol=0)
    if a+b == 1:
        runs = core_seed((2, 1), a, b)[0]
        merged, _, positions = regroup(runs, runs, a, b)
        assert merged[:2] == ((1, 1), (1, 1))
        assert positions == (0, 3, 1, 2, 4, 5)
