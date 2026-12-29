"""Independent checks of the induction cost and error calculation."""
import csv
from collections import Counter
from itertools import permutations
from math import asin, ceil, isqrt, pi, sqrt

import numpy as np
import pytest

from experiments import alternative_qft_probe as probe
from experiments import qft_base as base


@pytest.mark.parametrize("n", [2, 3, 4, 5, 9, 16, 17, 100, 1000])
def test_level_sums(n):
    hist = Counter()
    attempts = slots = norm = 0
    for m in range(2, n+1):
        k = ceil(pi/(4*asin(1/sqrt(m)))-0.5-1e-12)
        c = 2*k+1
        a = 1+max(j for j in range(isqrt(2*m)+1) if j*(j+1)//2 <= m-1)
        attempts += c
        slots += c*a
        norm += c*ceil(sqrt(a))
        for i in range(2, m):
            hist[max(4, i.bit_length())] += c
    got = base.schedule(n)
    assert (got.attempts, got.slots, got.grow_norm) == (attempts, slots, norm)
    assert dict(got.widths) == hist


def test_cosets():
    for n in range(1, 8):
        for values in permutations(range(1, n+1)):
            word = tuple(x+1 for x in base.coset_digits(values))
            assert probe.permutation_from_word(word) == values
    with pytest.raises(ValueError):
        base.coset_digits([1, 2, 1])


def test_gap_bound():
    for size in range(2, 11):
        for shape in probe.partitions(size):
            for tab in probe.tableaux(shape):
                x = probe.contents(tab)
                for i in range(1, size):
                    assert 1 <= abs(x[i]-x[i-1]) <= i


def test_gradient_complement():
    for b in range(1, 7):
        n = 1 << b
        for y in range(n):
            for a in range(n):
                for sign in (-1, 1):
                    for ctrl in (0, 1):
                        z = ((y ^ (n-1)) + ctrl*sign*a) % n
                        assert z ^ (n-1) == (y - ctrl*sign*a) % n


def test_grow_norm_on_all_columns():
    def network(angles):
        result = np.eye(len(angles)+1)
        for j, x in enumerate(angles, 1):
            a, b = np.cos(x), np.sin(x)
            result[[0, j]] = np.array([[a, -b], [b, a]]) @ result[[0, j]]
        return result

    rng = np.random.default_rng(37)
    for slots in range(1, 16):
        for scale in (1e-7, .1, 1):
            angles = rng.uniform(-pi, pi, slots)
            delta = rng.normal(size=slots)*scale
            diff = network(angles+delta) - network(angles)
            assert np.linalg.norm(diff, 2) <= np.linalg.norm(delta)+1e-14


def test_qualtran_ledger():
    with (base.DATA/"verified_ladders.csv").open() as handle:
        ladders = list(csv.DictReader(handle))
    with (base.DATA/"base.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert tuple(int(row["n"]) for row in rows) == base.SIZES
    for row in rows:
        steps = [r for r in ladders if r["n"] == row["n"]]
        n, b, g = map(int, (row["n"], row["b"], row["grow_bits"]))
        s = base.schedule(n)
        assert s.grow_bits(b) == g
        assert s.error(b, g) <= base.EPSILON*99/100 < s.error(b, g-1)
        assert float(s.error(b, g)) == float(row["angle_error_bound"])
        assert {int(z["gap_bits"]): int(z["calls"]) for z in steps} == dict(s.widths)
        for z in steps:
            assert int(z["register_inputs"]) == 1 << int(z["gap_bits"])
            assert 4 <= int(z["table_bits"]) <= min(13, int(z["gap_bits"]))
            assert float(z["max_error_ulp"]) <= .51
        assert sum(int(z["step_class"])*int(z["calls"]) for z in steps) == int(row["young_class"])
        total = int(row["toffoli_class"])
        assert sum(int(row[k+"_class"]) for k in ("young", "growth", "other")) == total
        ccx, a, cswap, t = (int(row[k]) for k in ("ccx", "ands", "cswaps", "raw_t"))
        assert ccx+a+cswap+t//4 == total
        assert 7*(ccx+cswap)+4*a+t == int(row["t_before_fixed"])
        assert total+base.input_ands(n) == int(row["with_one_line"]) < int(row["rrz_class"])
