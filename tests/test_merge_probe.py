"""Two-column obstruction with separate high and low endpoint gauges."""
import numpy as np
import sympy as sp

from experiments import merge_probe as probe
from experiments.merge_algebra import active_pair
from experiments.square_recoupling import kernel


def test_rational_extreme_rows_against_permutation_algebra():
    a, b = active_pair()
    f = sp.zeros(10, 8)
    for i, (j, scale) in enumerate([(0, 2), (1, 3), (2, -3), (2, -3), (3, 3),
                                   (4, 3), (5, 3), (5, 3), (6, 3), (7, 2)]):
        f[i, j] = sp.Rational(scale, 2)
    k = sp.Matrix(probe.swap4())/4
    assert k*f == f*b
    assert sp.diag(*map(int, 2*probe.HITS-3))*f == f*a
    assert k.rank() == 6
    assert k*sp.Matrix(probe.P) == 5*sp.Matrix(probe.P)
    assert k*sp.Matrix(probe.Q) == -5*sp.Matrix(probe.Q)
    assert (k-5*sp.eye(10)).rank() == (k+5*sp.eye(10)).rank() == 9
    assert probe.P@probe.P == probe.Q@probe.Q == 320 and probe.P@probe.Q == 0
    assert k[:, 2] == k[:, 3] and k[:, 6] == k[:, 7]


def test_corner_convention_and_dark_channels():
    _, _, x = kernel(*[(2, 1)]*4)
    spectrum = [5, 3, 3, 0, 0, 0, 0, -3, -3, -5]
    np.testing.assert_allclose(x.T@np.diag(spectrum)@x, probe.swap4()/4, atol=1.e-13)
    np.testing.assert_allclose(x[[0, -1]]*np.sqrt(320), [probe.P, probe.Q], atol=1.e-13)


def test_finite_certificates():
    assert len(probe.edge_labels()) == 30240
    assert probe.fixed_split_minima() == (264, 180)
    assert probe.certify_splits() == [30240, 63344, 23520, 4304, 1424, 384]
    assert probe.slope_obstructions() == (288, 0)
    assert probe.disjoint_obstructions() == 0


def test_padded_column_ratios():
    from itertools import combinations

    weights = probe.singleton_weights()
    expected = [
        (320, [36, 25, 18, 81, 25, 18, 81, 36]),
        (32, [4, 1, 2, 9, 1, 2, 9, 4]),
        (64, [4, 1, 18, 9, 1, 18, 9, 4]),
    ]
    expected += [(s, row[::-1]) for s, row in (expected[1], expected[2], expected[0])]
    for row, (scale, raw) in zip(weights, expected, strict=True):
        assert [p*scale for p in row] == raw
    for a, b in combinations(weights, 2):
        ratios = {x/y for x, y in zip(a, b, strict=True)}
        assert len(ratios) > 2 or (len(ratios) == 2 and np.prod(list(ratios)) != 1)
