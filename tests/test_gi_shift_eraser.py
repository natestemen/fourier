"""Small independent checks of coherent tag erasure and inverse pairing."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from gi_shift_eraser import c2_erasure, check_s3_pairing, s3_pgm_erasure  # noqa: E402


@pytest.mark.parametrize("t", range(1,6))
def test_literal_coherent_recovery_and_erasure(t):
    d = 2**t
    p = c2_erasure(t)
    assert p["conditional_error"] == pytest.approx([0,1/d], abs=2e-14)
    assert p["source_norm2"] == pytest.approx(1)
    assert p["output_norm2"] == pytest.approx(1)
    assert p["formal_norm2"] == pytest.approx(1 + 1/d)
    assert p["formal_empty_mass"] == pytest.approx(2/d)
    assert p["formal_nonempty_norm2"] == pytest.approx(1)
    assert p["residual_tag_mass"] == pytest.approx(1/(2*d))
    assert p["error2"] == pytest.approx(1/d)
    assert p["output_empty_mass"] == pytest.approx((2*d-1)/d**2)
    assert p["error2_nonempty"] <= 8/d


def test_odd_mask_pair_orbit_for_noncommuting_s3_shifts():
    p = check_s3_pairing()
    assert p == dict(checked_pairs=216, mismatch_count=0,
                     odd_probability_numerator=1, odd_probability_denominator=2)


@pytest.mark.parametrize("t", [1,2])
def test_noisy_nonabelian_tag_decoder_and_literal_uncomputation(t):
    r = s3_pgm_erasure(t)
    q = 1 << t
    assert r["tag_decoder_isometry_error"] < 3e-12
    assert r["output_norm2"] == pytest.approx(1)
    assert r["formal_norm2"] == pytest.approx(1+5/q)
    assert r["empty_formal_mass"] == pytest.approx(6/q)
    assert r["formal_nonempty_norm2"] == pytest.approx(1)
    assert 0 < r["erasure_error2"] <= r["cauchy_bound2"]+1e-12
    # Covariance can cancel the uncomputed complement on these particular
    # columns; a physical inverse must allow either zero or nonzero garbage.
    assert 0 <= r["leftover_garbage"] <= 1+1e-12
    assert r["residual_tag_mass"] == pytest.approx(sum(r["conditional_error"])/6)
    assert min(r["conditional_error"]) == pytest.approx(max(r["conditional_error"]))


def test_nonabelian_dense_guard():
    with pytest.raises(ValueError):
        s3_pgm_erasure(3)


@pytest.mark.parametrize("t",[0,6,True])
def test_dense_guard(t):
    with pytest.raises(ValueError):
        c2_erasure(t)
