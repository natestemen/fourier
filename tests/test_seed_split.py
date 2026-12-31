"""Signed inverse checks for a rounded H chain followed by row remainders."""

from functools import lru_cache

import numpy as np
import pytest

from experiments.collective_reset import _closed, _columns, _inverse, _join, _lengths
from experiments.fused_frontier import _initial
from experiments.open_window import evolve


@lru_cache(maxsize=32)
def _grid(v, h, southwest, northeast, order):
    initial = sorted(_initial(v, h, southwest, northeast, True))
    final, matrix = evolve(initial, v, len(h), order)
    return initial, {label: i for i, label in enumerate(final)}, matrix


def _rounded(shape, unit, method):
    q = len(shape)
    if method == "length":
        base = tuple(x // unit * unit for x in shape)
    else:
        padded = shape + (0,) * unit
        base = tuple(padded[(j // unit + 1)*unit - 1] for j in range(q))
    assert sum(shape) - sum(base) <= unit * max(q, shape[0])
    coarse = tuple(tuple(x for x in base[:j] if x) for j in range(q + 1))
    fine = tuple(tuple(x for x in shape[:j] + base[j:] if x) for j in range(q + 1))
    return coarse, fine


def _check_deletions(reference, current, steps):
    assert len(current) <= len(reference)
    padded = current + (0,) * (len(reference) - len(current))
    assert all(0 <= x-y <= steps for x, y in zip(reference, padded, strict=True))


@pytest.mark.parametrize("method", ["length", "row"])
@pytest.mark.parametrize("mu,shape,v,unit", [
    ((1,), (2, 1), (1, 1), 2),
    ((2, 1), (3, 2), (1, 1), 2),
    ((2, 1), (3, 2, 1), (2, 1), 2),
    ((2, 2), (3, 3, 1), (2, 1), 2),
    ((2, 1), (3, 2), (1, 1), 4),  # empty coarse part
    ((2, 1), (3, 2), (1, 1), 1),  # empty fine part
])
def test_split_seed_signed_inverse(mu, shape, v, unit, method):
    b, q, a = len(v), len(shape), mu[0]
    prefix = _columns(mu, a)
    coarse, fine = _rounded(shape, unit, method)
    mu_coarse, mu_fine = _rounded(mu + (0,) * (q-len(mu)), unit, method)
    anchor = mu_coarse + mu_fine[1:]
    h_path = coarse + fine[1:]
    h = _lengths(h_path)

    # Reference 1. Undo the lower rectangle as one b by 2q grid.
    inputs, outputs, direct = _grid(v, h, (), mu, 0)
    targets = [path for path, mask in outputs if not mask and path[:2*q+1] == h_path]
    assert targets
    where = {label: i for i, label in enumerate(inputs)}
    # Reference 2. Undo the entire closed grid, including the old V prefix.
    masks, labels, full = _closed(_lengths(prefix) + v, h)
    physical = {mask: i for i, mask in enumerate(masks)}
    fine_inputs, fine_outputs, right = _grid(v, h[q:], coarse[-1], mu, 1)
    for target in targets:
        got = np.zeros(len(inputs))
        # Undo the fine grid first. Its V input is the coarse grid's output.
        amplitudes = right[fine_outputs[target[q:], 0]]
        for (path, bits), amp in zip(fine_inputs, amplitudes, strict=True):
            if amp == 0:
                continue
            kappa = path[b]
            _check_deletions(coarse[-1], kappa, b)
            v_old = _lengths(path[b::-1])
            assert all(x-y == ((bits >> (i*q)) & ((1 << q)-1)).bit_count()
                       for i, (x, y) in enumerate(zip(v, v_old, strict=True)))
            left_inputs, left_outputs, left = _grid(v_old, h[:q], (), kappa, 2)
            values = left[left_outputs[coarse + path[1:b+1], 0]]
            for (cut, old_bits), value in zip(left_inputs, values, strict=True):
                for ref, current in zip(coarse, cut[b:], strict=True):
                    _check_deletions(ref, current, b)
                joined = cut + path[b+1:], _join(old_bits, bits, b, q, q)
                residual = joined[0][b:]
                off_schedule = [0] * q
                for j, current in enumerate(residual):
                    _check_deletions(h_path[j], current, b)
                    if method == "row":
                        _check_deletions(h_path[j], anchor[j], b)
                        for x, y in zip(anchor[j]+(0,)*q, current+(0,)*q):
                            assert abs(x-y) <= b
                    if j:
                        before = residual[j-1] + (0,) * q
                        for i, new in enumerate(current):
                            if i != (j-1) % q:
                                off_schedule[i] += new - before[i]
                assert max(off_schedule) <= 2*b
                got[where[joined]] += amp * value
        np.testing.assert_allclose(got, direct[outputs[target, 0]], atol=2e-13, rtol=0)

        # The residual H chain is a quantum input to the old rectangle.
        raw = np.zeros(len(masks))
        for (path, lower), amp in zip(inputs, got, strict=True):
            if amp == 0:
                continue
            for upper, weight in _inverse(prefix, path[b:]):
                raw[physical[upper | (lower << (a*2*q))]] += amp * weight
        expected = full[labels.index(target + prefix[-2::-1])]
        np.testing.assert_allclose(raw, expected, atol=2e-13, rtol=0)
