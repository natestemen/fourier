"""Independent high-precision checks of the exact rotation certificates."""

from dataclasses import replace
from fractions import Fraction
from math import pi
from pathlib import Path
import sys

import mpmath as mp
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from exterior_certificate import certified_error  # noqa: E402
from finite_gate_lowering import GridSynthesizer, _record  # noqa: E402
from reversible_gate_ir import Gate  # noqa: E402


def _reference(record):
    """Multiply both physical control blocks independently of the verifier."""
    x = mp.matrix([[0, 1], [1, 0]])
    gates = {
        'x': x, 'z': mp.diag([1, -1]),
        'h': mp.matrix([[1, 1], [1, -1]])/mp.sqrt(2),
        's': mp.diag([1, 1j]), 'sdg': mp.diag([1, -1j]),
        't': mp.diag([1, mp.exp(1j*mp.pi/4)]),
        'tdg': mp.diag([1, mp.exp(-1j*mp.pi/4)]),
    }
    off, on = mp.eye(2), mp.eye(2)
    for g in record.controlled_word:
        if g.op == 'cx':
            on = x*on
        else:
            m = gates[g.op]
            off, on = m*off, m*on
    t = mp.mpf(record.angle)/2
    c, s = mp.cos(t), mp.sin(t)
    delta = on - mp.matrix([[c, -s], [s, c]])
    return max(mp.norm(off-mp.eye(2), 2), max(mp.svd(delta, compute_uv=False)))


def _check(record):
    bound = certified_error(record)
    assert isinstance(bound, Fraction)
    distance = _reference(record)
    slack = mp.mpf(bound.numerator)/bound.denominator - distance
    assert 0 <= slack < mp.mpf("1e-34")
    return bound


def test_exact_word_certificate_dominates_independent_high_precision_svd():
    backend = GridSynthesizer(1e-9)
    with mp.workdps(80):
        for angle in [pi, pi/2, pi/4, pi/64, pi/1024, .5, 2.193]:
            bound = _check(backend.synthesize(angle))
            assert bound < Fraction(1, 10**9)
            assert bound == certified_error(backend.synthesize(-angle))
        record = _record(1.237, [Gate(op, (0,)) for op in
                                ("h", "x", "t", "z", "tdg", "h", "s", "h", "sdg", "t")],
                         1., 0, 0)
        _check(record)


def test_verifier_uses_actual_word_and_exact_binary64_angle_only():
    backend = GridSynthesizer()
    record = backend.synthesize(pi)
    bound = certified_error(record)
    # Binary64 pi is slightly smaller than mathematical pi.
    assert Fraction(6123, 10**20) < bound < Fraction(6124, 10**20)
    assert bound == certified_error(replace(record, operator_error=0., active_matrix=None,
                                              half_word=()))
    identity = backend.synthesize(0.)
    assert certified_error(replace(record, controlled_word=identity.controlled_word)) > 1
    with mp.workdps(170):
        # Exercise scaling and squaring far outside the compiler's angle range.
        for angle in (0., 5e-324, 50., 1.37e80):
            _check(replace(identity, angle=angle))


def test_every_public_grid_angle_has_a_small_rational_bound():
    backend = GridSynthesizer(1e-9)
    errors = [certified_error(backend.synthesize(pi/(1 << i))) for i in range(25)]
    assert max(errors) <= Fraction(1, 10**9)


def test_malformed_or_unsupported_sandwiches_fail_closed():
    record = GridSynthesizer().synthesize(pi)
    w = record.controlled_word
    for word in ((), w[:-1], w[1:-1], (Gate("s", (1,)),)+w[1:],
                 (Gate("s", (0,)),)+w[1:], (Gate("ry", (1,), 0.),)+w[1:],
                 (Gate("sdg", (1,), 0.),)+w[1:], w[:-1]+(Gate("cx", (1, 0)),)):
        with pytest.raises(ValueError):
            certified_error(replace(record, controlled_word=word))
    for angle in (float("inf"), float("nan")):
        with pytest.raises(ValueError):
            certified_error(replace(record, angle=angle))
