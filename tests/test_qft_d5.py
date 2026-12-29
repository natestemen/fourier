from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import combinations
from math import atan2, pi, prod, sqrt

import pytest

from experiments import exterior_resources as old
from experiments import qft_d5_cost as d5
from experiments import qft_d5_weights as weights
from experiments import qft_recursive_kernels as local
from experiments.qft_d5_compare import breakdown
from experiments.qft_recursive_cost import price
from experiments.qft_recursive_plan import Policy


@pytest.mark.parametrize("k,d", [(1, 1), (2, 3), (141, 15), (2**150, 512)])
def test_mass_guards(k, d):
    for tol in (Fraction(1, 2), Fraction(1, 1000), Fraction(1, 2**751)):
        spec = old.precision(k, d, tol)
        log, approximate = weights.error_bounds(k, d, spec)
        assert log < Fraction(1, 4)
        assert approximate < Fraction(1, 1 << (spec.mass_bits+2))


def test_signed_horner_against_exact_box():
    for c in (-113, -37, -7, -4, 3, 6, 19, 63, 126):
        for p in (12, 30, 70):
            values = [(-1, 0), (1, abs(c)//3), (1, -abs(c)//3+1)]
            moments = [sum(e*u**i for e, u in values) for i in range(p+1)]
            exact = old._box(c, moments, old._log_series(1, 3, p))
            short = weights.box(c, moments, p)
            assert abs(short-exact) <= 4*c.bit_length()+8


def test_sort_before_moments_star_and_square():
    with localcontext() as context:
        context.prec = 70
        logs = {v: Fraction(Decimal(v).ln()) for v in range(1, 8)}
    for length in range(1, 9):
        for points in combinations(range(8), length):
            x, y = points[(length+1) % 2::2], points[length % 2::2]
            spec = old.precision(len(x), 3, Fraction(1, 1000))
            words = weights.log_words(x, y, 3, spec.order)
            # All these coordinates have exact rational residues. Use
            # independent high-precision pairwise logarithms.
            charges = (-1,)*len(x)+(1,)*len(y)
            for i, target in enumerate(x+y):
                direct = sum(-charges[i]*charges[j]*logs[abs(target-source)]
                             for j, source in enumerate(x+y) if i != j)
                assert abs(direct*(1 << spec.order)-words[i]) <= 4*3*2*len(x)*(4*3+24)


@pytest.mark.parametrize("x,y,d", [
    ((0,), (), 1),
    ((1, 4, 7, 10, 14), (0, 3, 5, 9, 13), 4),
    ((0, 127, 255), (126, 128), 8),
    ((1, 6, 7_987, 16_467), (0, 3, 441, 11_790), 15),
])
def test_short_divisor_mass_accuracy(x, y, d):
    spec = old.precision(len(x)+1, d, Fraction(1, 1 << 55))
    row, col = weights.masses(x, y, d, spec)
    for own, other, words in ((x, y, row), (y, x, col)):
        for a, word in zip(own, words, strict=True):
            direct = Fraction(prod(abs(a-b) for b in other),
                              prod(abs(a-b) for b in own if a != b))
            assert abs(word-direct*(1 << spec.mass_bits)) < 1


def test_absolute_depth_omits_target_and_keeps_repeated_queries():
    coordinates = (0, 1, 2, 3, 5, 7)
    masses = (1, 2, 3, 4, 5, 6)
    queries = ((0, 0, 0), (2, 5, 5), (3, 7, 7), (1, 2, 3), (0, 0, 0))
    levels = list(weights.depth_reads(coordinates, masses, 3, queries))
    assert levels[0] == ((10, 11), 1, 1, 0, (10, 11))
    assert levels[1] == ((3, 7), 0, 1, (3, 7), (3, 7))
    assert levels[2] == ((1, 2), (0, 5), 1, (3, 4), (1, 2))
    for depth in range(3):
        changes = [(f, p, w ^ (1 << (2-depth))) for f, p, w in queries]
        flipped = list(weights.depth_reads(coordinates, masses, 3, changes))
        assert levels[depth] == flipped[depth]


def test_probability_angles_and_endpoints():
    for bits in (12, 31, 43):
        for a in (*range(16), 1 << 100):
            for b in (*range(16), 1 << 90):
                actual = weights.probability_angle(a, b, bits)
                desired = 2*atan2(sqrt(b), sqrt(a))/pi
                assert abs(actual-desired*(1 << bits)) < 0.6
    for bits in (64, 200):
        assert weights.probability_angle(1, 3, bits) == round(Fraction(2 << bits, 3))


def test_cost_components_and_common_exponential():
    for n in (100, 9999, 1000000):
        r = breakdown(n)
        assert r["new_reads"] < r["old_reads"]
        assert r["new_boxes"] < r["old_boxes"]
        assert r["new_cell_unchanged_exp"]-r["new_cell_short_exp"] == r["old_exp"]-r["short_exp"]
    for deletion in (False, True):
        k, d, tol = 34, 9, Fraction(1, 10**10)
        def cost(mode):
            return local.kernel(k, d, tol, mode, deletion).gates
        assert cost(True)-cost("series_short") == cost("d5")-cost("d5_short") > 0
        assert cost("d5") < cost(True)
        assert cost("d5_short") < cost("d5_atan")
        if deletion:
            assert d5.components(k, d, tol, True, "d5", local.join).reads == 0


def test_each_backend_reaches_virtual_exchanges_and_internal_grids():
    policy = Policy(3, 2, 23, 50, 51, 1, 2)
    original = price(100, policy, paper=True, synthesize=False)
    for mode in (*d5.MODES, "series_short"):
        result = price(100, policy, paper=mode, synthesize=False)
        assert result["kernel"] == mode
        for name in ("root", "inner_grid", "active", "virtual", "ordinary"):
            assert 0 < result[name] < original[name]
        for name in ("tail_units", "nodes", "F_split", "B_split", "rectangles",
                     "ribbons", "switches", "induction", "controls", "index"):
            assert result[name] == original[name]
    with pytest.raises(ValueError):
        price(100, policy, paper="unknown")
