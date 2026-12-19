"""Core plus tails mass compiler checks independent of its gate ledger."""
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import product
from math import isqrt, prod
from random import Random

import pytest

from experiments.fast_log_masses import (
    CHUNK, _decompose, _exp_fraction, _factor, _log_entry, _negacyclic,
    _tail_caps, at_radius, fast_plan, residues,
)
from experiments.normalized_masses import table_cost, table_space
from experiments.open_cell_cost import events, toggles
from experiments.strip_frontier import intervals


@pytest.mark.parametrize("n", [4, 8, 16, 32, 64, 128, 256, 512])
def test_scaled_negacyclic_against_schoolbook_including_wrap(n):
    rng = Random(302+n)
    h = prod(2*m for m, _ in _decompose(n))
    for bits in (11, 61, 132):
        mask = (1 << bits)-1
        x = [rng.randrange(-1, 2) for _ in range(n)]
        y = [rng.getrandbits(bits) for _ in range(n)]
        out = [sum(t*y[i-j]*(1 if j <= i else -1) for j, t in enumerate(x))*h & mask
               for i in range(n)]
        assert _negacyclic(x, y, mask) == out


def test_log_and_exp_constants_against_high_precision_arithmetic():
    with localcontext() as ctx:
        ctx.prec = 110
        two = Decimal(2)
        for f in (12, 33, 100):
            for i in [1, 2, 3, 5, 17, 71, 123, 255, 256, 32767, 1 << 22]:
                assert abs(_log_entry(i, f)-Decimal(i).ln()/two.ln()*(1 << f)) < 2
            p = f+5
            for j, digit in product((1, 2, 13), (0, 1, 127, 255)):
                expected = two**(Decimal(digit)/(1 << (j*CHUNK)))*(1 << (p-1))
                assert 0 <= expected-_factor(j, digit, p) < 2
            for i in [0, 1, (1 << (f-1))-1, (1 << f)-1]:
                y = two**(Decimal(i)/(1 << f))*(1 << (p-1))
                assert 0 <= y-_exp_fraction(i, f, p) < 6*((f+7)//8)


def _partitions(n, cap):
    if n == 0:
        yield ()
    for i in range(1, min(n, cap)+1):
        for rest in _partitions(n-i, i):
            yield (i,)+rest


def test_geometric_packing_for_weakly_interlacing_neighbors_and_strips():
    n = 13
    k = 1+(isqrt(1+8*n)-1)//2
    parts = [p for size in range(n+1) for p in _partitions(size, size)]
    words = {p: toggles(p, n) for p in parts}
    seen = 0
    for shape in parts:
        s = shape+(0,)*(n+1-len(shape))
        for other in parts:
            r = other+(0,)*(n-len(other))
            # x_i = S_i + 1-i, y_i = R_i-i before cancellation.
            if not all(s[i]+1 >= r[i] >= s[i+1] for i in range(n)):
                continue
            g = events(words[other], words[shape])
            x = [e.site for e in g if e.free(True)]
            y = [e.site for e in g if e.free(False)]
            for radius in [1, 2, 4, 8]:
                def check(x, y, star):
                    for seq, maximum in zip((x, y), _tail_caps(n, k, radius, star)):
                        assert sum(t < n-radius or t >= n+radius for t in seq) <= maximum
                check(x, y, True)
                if all(a >= b for a, b in zip(s, r)):
                    strips = intervals(words[other], words[shape], n)
                    check([b for a, b, _ in strips], [a for a, b, _ in strips], False)
            seen += 1
    assert seen > 1000


@pytest.mark.parametrize("star", [False, True])
@pytest.mark.parametrize("b", [1, 9, 80])
def test_mixed_residues_exact_ratios_and_padding(star, b):
    n, k, d = 128, 12, 9
    rng = Random(52)
    for radius in (1, 8, 16, 64, 128):
        cfg = at_radius(n, k, d, b, radius, star=star)
        for active in (0, 1, 3, k-1, k):
            total = active+max(0, active-star)
            if radius <= 8:
                nodes = sorted(rng.sample(range(2*n+1), total))
            else:
                nodes = sorted(rng.sample(range(n-radius, n+radius), total))
            if active >= 2 and radius < n:
                nodes[0], nodes[-1] = 0, 2*n
            x, y = nodes[int(not star)::2], nodes[int(star)::2]
            measured = residues(cfg, x+[0]*(k-len(x)), y+[99]*(k-star-len(y)), active)
            for own, other, data in [(x, y, measured[:k]), (y, x, measured[k:])]:
                assert not any(data[len(own):])
                for z, m in zip(own, data):
                    exact = Fraction(prod(abs(z-t) for t in other),
                                     prod(abs(z-t) for t in own if z != t))
                    assert 0 < m < (1 << cfg.layout.mass)
                    got = Fraction(m, 1 << (b+2*d))
                    assert abs(got-exact)*(1 << b) <= exact


def test_bad_layout_and_tail_promise_rejected():
    with pytest.raises(ValueError):
        at_radius(64, 4, 8, 80, 7)
    cfg = at_radius(128, 7, 9, 80, 64)
    with pytest.raises(ValueError, match="geometric tail"):
        residues(cfg, list(range(0, 14, 2)), list(range(1, 12, 2)), 7)


def test_winning_layout_includes_adjoint_and_prefixes():
    n, k, d, b = 1250000, 1581, 22, 80
    cfg = fast_plan(n, k, d, b)
    assert (cfg.radius, cfg.tail_x, cfg.tail_y) == (16384, 78, 76)
    assert (cfg.scale, cfg.charge_bits, cfg.fft_bits, cfg.mantissa) == (17, 16, 124, 96)
    assert cfg.table.total == 293243697538
    assert cfg.table.relative_total == 206483669374
    assert cfg.space == 10510940962
    assert cfg.space*4 < table_space(cfg.layout)
    assert cfg.table.total*5 < table_cost(cfg.layout).total
    assert cfg.table.total == min(at_radius(n, k, d, b, 1 << j).table.total
                                  for j in range(n.bit_length()))


def test_full_precision_large_staircase_with_both_tails():
    """Exercise the entire sampled convolution width and check every mass."""
    n, k, d, b = 1_250_000, 1581, 22, 80
    cfg = fast_plan(n, k, d, b)
    shape = [1500+62125]+list(range(1499, 0, -1))+[1]*62125
    assert sum(shape) == n
    x = [n+a-j for j, a in enumerate(shape+[0]) if j == 0 or a < shape[j-1]][::-1]
    y = [n+a-1-j for j, a in enumerate(shape) if j == len(shape)-1 or a > shape[j+1]][::-1]
    assert len(x) == len(y)+1 == 1501
    assert x[0] < n-cfg.radius and x[-1] >= n+cfg.radius
    output = residues(cfg, x+[0]*(k-len(x)), y+[0]*(k-1-len(y)), len(x))
    for own, other, masses in ((x, y, output[:k]), (y, x, output[k:])):
        assert not any(masses[len(own):])
        for site, measured in zip(own, masses):
            num = prod(abs(site-t) for t in other) << (b+2*d)
            den = prod(abs(site-t) for t in own if site != t)
            # This particular example stays within one thousandth of the allowance.
            assert (1000*abs(measured*den-num) << b) < num
