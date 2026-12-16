"""Check the three-halves resource proof with exact rational inequalities."""

from fractions import Fraction as F
from math import isqrt
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from three_halves import scales
from direct_qft_precision_schedule import column_precision_schedule, full_qft_column_error
from exterior_resources import precision as exterior_precision
from three_halves_resources import (
    BASE, CONTRACTION, GAMMA, M, Precision, ceil_log2, split, verify_constants,
)


def test_contractivity():
    r = verify_constants()
    assert r["chunks"] == F(1, 64)
    assert r["slabs"] == F(1, 256)
    assert r["gather"] < r["action"] < CONTRACTION
    assert 1 / ((1-CONTRACTION)*GAMMA**2) == 2**21
    assert split(BASE) is None


@pytest.mark.parametrize("b", [BASE+1, BASE*2, BASE*2+1, 2**5117-173, 2**11000+17])
def test_rounded_children(b):
    node = split(b)
    assert node.t == 1 + (2*b-1).bit_length()
    assert 32*node.w <= node.u**2 and node.u*M*node.slabs <= 2*b
    assert node.u <= node.w <= b//2
    # Check the actual caps with fifth powers, independently of the
    # radical estimates. The last check breaks the grouping rule.
    for (v, count), limit in zip(node.child_caps, (F(1, 64), F(1, 256))):
        assert (4*count/GAMMA**2)**5 * v**6 <= limit**5 * b**6
    assert (node.slabs*node.child_caps[1][1])**5 * node.u**6 > b**6


@pytest.mark.parametrize("n", [1, 2, 7, 32, 33, 93**5, 2**5000+1])
@pytest.mark.parametrize("err", [F(1, 2), F(1, 10**6), F(3, 2**117)])
def test_global_error(n, err):
    budget = Precision.for_error(n, err)
    frames = budget.frame_count_bound()
    assert (frames//2)**5 < (2**21)**5*n**6 <= frames**5
    assert F(1, 2**budget.channel_bits) <= err < F(2, 2**budget.channel_bits)
    for slots in (1, 2, 7, 2**81, 2**500+31):
        local = F(1, 2**budget.local_bits(slots))
        assert frames*slots*local <= err/2
        assert 2*slots*local > F(1, 2**budget.frame_bits)
        assert Precision(n, budget.channel_bits+20).local_bits(slots) == budget.local_bits(slots)+20


def test_invalid_targets():
    for error in (0.01, F(0), F(2, 3)):
        with pytest.raises(ValueError):
            Precision.for_error(12, error)
    for b in (0, -1, True):
        with pytest.raises(ValueError):
            ceil_log2(b)
    with pytest.raises(ValueError):
        Precision(4, 3).local_bits(0)
    with pytest.raises(ValueError):
        Precision(4, 3).width_bits(5)


@pytest.mark.parametrize("err", [F(1, 2), F(1, 10**6), F(1, 2**500)])
def test_root_budget_reaches_rotation_synthesis(err):
    # Use a symbolic root above the cutoff and two different descendants.
    n = 2**4517 + 3
    root = Precision.for_error(n, err)
    for b in (3, 120, BASE, BASE+1, n):
        tolerance = F(1, 2**root.width_bits(b))
        if b <= BASE:
            # The base theorem pays for all M stages and all amplification.
            eta = full_qft_column_error(b, tolerance)
            c = column_precision_schedule(b, eta)
            assert c.weight_state_error_bound_squared <= (eta/8)**2
            assert eta/8 + c.angle_error_bound + c.synthesis_error_bound <= eta
            assert (4*(isqrt(b-1)+1)+1)*b*eta <= tolerance/2
            slots = b*b
        else:
            t = split(b).t
            assert 2*M*t <= b
            # Include every inverse in the local slot, not just one walk.
            e = exterior_precision(1+isqrt(2*b), ceil_log2(2*b+5), tolerance)
            assert e.arithmetic + e.slots*e.synthesis_per_slot <= tolerance
            assert e.pre_rounding_error < F(1, 2**(e.mass_bits+2))
            slots = 512*b**9 + b**2*(17*b**6 + 24*b**5 + 112*b**4)
            assert slots <= b**10
        assert 2*root.frame_count_bound()*slots*tolerance <= err


def test_virtual_layout_space():
    for n in (10**4, 10**9+7, 2**2048+9):
        for b in (n//2, n//8, isqrt(n), isqrt(isqrt(n))):
            p = scales(n, b)
            if not p.direct:
                assert p.rounding*(1+isqrt(2*n)) <= 5*p.target**2
                assert p.target**2 <= 4*n


def test_reference_and_shared_dirty_scratch():
    # Random off-promise actions can mix leaked amplitude back in.
    rng = np.random.default_rng(142)
    clean = np.eye(8, dtype=complex)[:, :4]
    ideal, actual = clean.copy(), clean.copy()
    budget = 0

    def unitary():
        return np.linalg.qr(rng.normal(size=(4, 4)) + 1j*rng.normal(size=(4, 4)))[0]

    for i in range(11):
        good, bad = unitary(), unitary()
        angle = (i+1)/10**5
        c, s = np.cos(angle), np.sin(angle)
        physical = np.block([[c*good, -s*bad], [s*good, c*bad]])
        expected = clean @ good
        error = np.linalg.norm(physical @ clean - expected, 2)
        reverse = np.linalg.norm(physical.conj().T @ expected - clean, 2)
        assert abs(error-reverse) < 2e-14
        budget += error
        actual = physical @ actual
        ideal = expected @ (clean.T @ ideal)
        assert np.linalg.norm(actual-ideal, 2) <= budget + 2e-14
    assert np.linalg.norm(actual[4:], 2) > 1e-5
    assert np.linalg.norm(np.kron(actual-ideal, np.eye(2)), 2) <= budget + 2e-14
