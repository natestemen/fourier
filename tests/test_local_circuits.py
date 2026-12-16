"""Compare the moving frontier, star-last phases and exact deletion residues."""

from collections import defaultdict
from itertools import product
from math import sqrt
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from audit_frontier import _outgoing, singletons, valleys  # noqa: E402
from double_pieri import cell  # noqa: E402
from local_circuits import (  # noqa: E402
    deletion_amplitudes, outgoing_chains, star_cell, sweep, valley_state,
)
from pieri_stream import skew_weight, strip_paths  # noqa: E402
from streaming_induction import partitions  # noqa: E402


@pytest.mark.parametrize("sign", [-1, 1])
def test_star_last_cell_against_full_minors(sign):
    seen = 0
    for n in range(5):
        for part in partitions(n):
            base = tuple(part)
            for a in range(4):
                for b in range(4):
                    if a + b + n > 7:
                        continue
                    for r in {t for t, *_ in strip_paths(base, a, sign)}:
                        for s in {t for t, *_ in strip_paths(base, b, -sign)}:
                            for hit in (0, 1):
                                expected = dict(cell(base, r, s, hit, sign, -sign))
                                out = list(star_cell(r, s, base, hit, sign))
                                assert all(bit == 0 for _, bit, _ in out)
                                assert {t: z for t, _, z in out} == pytest.approx(expected, abs=2e-14)
                                seen += 1
    assert seen > 1000


@pytest.mark.parametrize("sign", [-1, 1])
def test_sweep_and_adjoint_keep_only_one_vertex(sign):
    rows = ((None, "r", None), (None,), ("hole",), (None,))
    cols = ((None, None), ("c", None))
    sw, ne = (3, 1), (2, 1)
    raw = list(valleys(rows, cols, sw, ne, sign))
    inputs = [valley_state(*v, sign) for v in raw]
    assert len(inputs) > 10
    start = {key: (1j ** j) / sqrt(len(inputs)) for j, key in enumerate(inputs)}
    assert len(start) == len(inputs)
    end = sweep(start, len(rows), len(cols), sign)
    assert all(shape == sw and not any(bits) for shape, _, bits in end)
    assert sum(abs(z)**2 for z in end.values()) == pytest.approx(1, abs=2e-14)
    # Compare the whole word output, including leakage from the signed sector.
    emitted = defaultdict(complex)
    for state, amp in end.items():
        left, right = outgoing_chains(state, len(cols), sign)
        p = _outgoing(left, rows, sign)
        q = _outgoing(right, cols, -sign)
        for (x, a), (y, b) in product(p.items(), q.items()):
            emitted[x, y] += amp * a * b
    reference = singletons(rows, cols, sign, dict(zip(raw, start.values())))
    assert max(abs(emitted[k] - reference.get(k, 0)) for k in emitted.keys() | reference.keys()) < 2e-14
    back = sweep(end, len(rows), len(cols), sign, inverse=True)
    assert back == pytest.approx(start, abs=2e-14)


@pytest.mark.parametrize("sign", [-1, 1])
def test_signed_deletion_law_on_whole_words(sign):
    checked = 0
    for n in range(6):
        for part in partitions(n):
            for length in range(1, 6):
                for _, _, word in strip_paths(tuple(part), length, sign):
                    coeff = 1
                    for end in range(length, 0, -1):
                        masses = deletion_amplitudes(word[:end], sign)
                        assert sum(p for p, _ in masses.values()) == 1
                        p, phase = masses[word[end-1]]
                        coeff *= phase * sqrt(p)
                    assert coeff == pytest.approx(skew_weight(word, sign), abs=2e-14)
                    checked += 1
    assert checked > 200
