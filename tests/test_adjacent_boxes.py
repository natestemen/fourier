"""Check the adjacent-box launch, its compressed moments and precision."""
from fractions import Fraction as F
from itertools import combinations, product
from math import acos, pi, sqrt
from pathlib import Path
from random import Random
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from adjacent_boxes import Window, factor, launch, pairs, plan, precision, prefix, short_ratio


def test_exact_envelope_certificate():
    # On half i, q(x)=a_i(c_i-x). AM-GM on (u+v)/2 twice, c_i-u,
    # c_j-v gives the maximum. Concavity of log gives the corner minimum.
    coefficients = [(F(64, 60), F(100, 64)), (F(21, 60), F(57, 21))]
    for i, j in product(range(2), repeat=2):
        a, c = coefficients[i]
        b, e = coefficients[j]
        assert a*b*(c+e)**4/64 <= F(7, 5)**2
        for u, v in product((i, i+1), (j, j+1)):
            if max(u, v) >= 1:
                assert (u+v)**2 * a*(c-u)*b*(e-v) >= 1


@pytest.mark.parametrize("d", [1, 2, 3, 5, 7])
def test_all_integer_pairs_are_assigned_once(d):
    # Every disjoint pair including reversed signs and top-level partners.
    nodes = tuple(range(1 << d))
    seen, left, right = set(), set(), set()
    for p in pairs(nodes, nodes, d):
        assert 0 <= p.descriptor < 2*d-1
        for i in p.rows:
            assert (p.descriptor, i) not in left
            left.add((p.descriptor, i))
        for j in p.columns:
            assert (p.descriptor, j) not in right
            right.add((p.descriptor, j))
        for i, j in product(p.rows, p.columns):
            ratio = F(4*(i-j)**2*factor(i,p.face,p.width)*factor(j,p.face,p.width),
                      60**2*p.width**4)
            assert ratio <= F(7, 5)**2
            if p.assigned(i, j):
                assert ratio >= 1
                assert (i, j) not in seen
                assert p.width == next(1 << a for a in range(d)
                                       if abs((i >> a)-(j >> a)) == 1)
                seen.add((i, j))
    assert len(seen) == len(nodes)*(len(nodes)-1)


def test_rank_splits_and_padded_default_via_two_prefix_fields():
    rng = Random(349)
    for d in range(1, 9):
        size = min(25, 1 << d)
        nodes = sorted(rng.sample(range(1 << d), size))
        masses = [rng.getrandbits(124)+1 for _ in nodes]
        table = prefix(nodes, masses)
        for level in range(d):
            width = 1 << level
            for side in (-1, 1):
                for face in range(width, 1 << d, width):
                    window = Window(face, width, side)
                    bounds = window.boundaries(table)
                    weights = [factor(x, face, width)*m
                               if 0 < side*(2*x+1-2*face) < 2*width else 0
                               for x, m in zip(nodes, masses)]
                    # Includes padded/zero subtree prefixes outside the box.
                    end = 1 << size.bit_length()
                    values = [window.cumulative(table, bounds, i) for i in range(end+1)]
                    assert values == [sum(weights[:i]) for i in range(end+1)]
                    if values[-1]:
                        for rank, weight in enumerate(weights):
                            if not weight:
                                continue
                            probability, a, b = F(1), 0, end
                            while b-a > 1:
                                middle = (a+b)//2
                                before = values[b]-values[a]
                                if rank < middle:
                                    b = middle
                                else:
                                    a = middle
                                probability *= F(values[b]-values[a], before)
                            assert probability == F(weight, values[-1])


def _check(x, y, **kwargs):
    model = launch(x, y, **kwargs)
    k = len(x)
    for matrix in (model.left, model.right, model.target):
        np.testing.assert_allclose(matrix.T @ matrix, np.eye(k), atol=2e-14, rtol=0)
    np.testing.assert_allclose(model.left.T @ model.right,
                               model.schedule.scale*model.target, atol=2e-14, rtol=0)
    np.testing.assert_allclose(model.walk(), model.left @ model.target, atol=8e-14, rtol=0)
    assert model.max_accept <= 1-1/(6*model.schedule.bits)


def test_all_three_bit_interlacings_and_large_unbalanced_gaps():
    for count in range(1, 9):
        for points in combinations(range(8), count):
            x, y = points[::2], points[1::2]
            if count % 2 == 0:
                x, y = y, x
            _check(x, y, bits=3, capacity=len(x)+1)
    _check((0,), (), bits=1)
    _check((1,), (0,), bits=1)
    _check((1, 3, 1234, 65535), (2, 1233, 65534), bits=17, capacity=21)
    _check((2, 122, 65535), (0, 4, 65534), bits=16, capacity=100)


@pytest.mark.parametrize("k,d", [(1, 1), (4, 3), (1414, 21), (2**86+1, 500)])
def test_precision_and_launch_count(k, d):
    cfg = plan(k, d)
    assert cfg.descriptors == 2*d
    assert cfg.rounds == (11*d+4)//5
    assert cfg.descriptors*cfg.scale*7/5 < 1-1/(6*d)
    assert cfg.per_particle == (2*cfg.rounds+1)*(2*(k-1).bit_length()+1)
    assert cfg.public_per_particle == (4*cfg.rounds+2)*(2*d-1).bit_length()
    for xi in (F(1, 2), F(1, 10**18), F(3, 2**181)):
        p = precision(k, d, xi)
        assert p.arithmetic + p.slots*p.synthesis_per_slot <= xi
        assert p.mass_bits == p.angle_bits+2*d
        assert p.operand_bits == 2*p.angle_bits+6
        assert (1 << p.angle_bits) >= 256*d
        gamma_bits = p.angle_bits+4
        assert p.flag_bits >= gamma_bits+2*p.weighted_bits
        assert p.slots == k*(p.angle_bits+1)*(
            cfg.per_particle+cfg.public_per_particle+2*k.bit_length())
    if k == 1414:
        assert cfg.rounds == 47 and cfg.per_particle == 2185


def test_common_truncation_handles_endpoint_angles():
    rng = Random(191)
    for b in (2, 4, 8, 16, 64, 130):
        for size in (4, 25, 64, 183, 532):
            n = rng.getrandbits(size) or 1
            for m in (0, 1, n-1, n, rng.randrange(n)):
                a, c = short_ratio(m, n, b)
                assert c.bit_length() <= 2*b+6
                assert abs(F(a, c)-F(m, n)) <= F(1, 2**(2*b+4))
                if b < 20:
                    assert abs(acos(sqrt(a/c))-acos(sqrt(m/n))) < 2**-b
    assert short_ratio(0, 0, 12) == (0, 0)


@pytest.mark.parametrize("x,y", [((), ()), ((0,), (1,)), ((1, 1), (0,)),
                                 ((0, 2), (2,)), ((2, 4), ()), ((-1,), ())])
def test_invalid_input(x, y):
    with pytest.raises(ValueError):
        launch(x, y)
