"""Exercise a compressed sweep with a live table and fixed exterior assignments."""

from math import sqrt
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from audit_frontier import compressed, singletons, valleys  # noqa: E402


ROWS = ((None, "r1", None), (None, "r2", None))
COLS = ((None, "c1", None), (None, "c2", None))


def _compare(actual, expected):
    # Compare the entire ordinary path output, including leakage outside the
    # expanded signed chains. No projection onto the expected sector.
    keys = actual.keys() | expected.keys()
    assert max(abs(actual.get(k, 0.) - expected.get(k, 0.)) for k in keys) < 2e-14
    assert abs(sum(x*x for x in expected.values())-1) < 2e-14


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("rows,cols,sw,ne,counts", [
    (ROWS, COLS, (3, 1), (2, 2), (20, 25)),
    (ROWS, COLS, (3, 2), (3, 2), (43, 43)),
    # Unequal axes, including a whole run with only an exterior edge.
    (((None, "r1", None), ("r2", None), ("r3",), (None,)),
     ((None, "c1", None), (None, "c2")), (3, 1), (2, 1), (45, 55)),
    # One run can mix two distinct future partners with an old letter.
    (((None, "r1", None, None), (None, "r2")),
     ((None, "c1", None, None), (None, "c2")), (3, 2), (3, 2), (13, 13)),
])
def test_all_open_valleys_through_a_whole_rectangle(rows, cols, sw, ne, counts, sign):
    columns = list(valleys(rows, cols, sw, ne, sign))
    assert len(columns) == (counts[0] if sign == -1 else counts[1])
    assert any(left[0] and left[0] != sw and left[0] != ne and any(map(any, table))
               for left, _, table in columns)
    outputs = []
    for key in columns:
        actual = compressed(rows, cols, sign, {key: 1.})
        expected = singletons(rows, cols, sign, {key: 1.})
        _compare(actual, expected)
        outputs.append(actual)
    support = set().union(*outputs)
    matrix = np.array([[out.get(k, 0.) for k in support] for out in outputs])
    np.testing.assert_allclose(matrix @ matrix.T, np.eye(len(columns)), atol=2e-14, rtol=0)


@pytest.mark.parametrize("sign", [-1, 1])
def test_retaining_consumed_match_or_dropping_shuffle_phase_fails(sign):
    # Both columns have the same exterior and the same cut after the first
    # cell. They differ in its NW shape and its pending bit. Their paths must
    # interfere when that bit is consumed.
    def column(start, bit):
        left, top = (start, (2, 2), (3, 2)), (start, (3, 1), (3, 2))
        if sign == 1:
            left, top = top, left
        return left, top, ((bit, 0), (0, 1))

    a, b = column((1, 1), 0), column((2, 1), 1)
    state = {a: 1/sqrt(2), b: 1/sqrt(2)}
    actual = compressed(ROWS, COLS, sign, state)
    _compare(actual, singletons(ROWS, COLS, sign, state))

    # Keeping even just the first consumed bit as unobserved garbage gives
    # the mixture of the separate columns, missing their cross terms.
    x, y = (compressed(ROWS, COLS, sign, {key: 1.}) for key in (a, b))
    mixture = {k: (x.get(k, 0.)**2 + y.get(k, 0.)**2)/2 for k in x.keys() | y.keys()}
    tv = sum(abs(actual.get(k, 0.)**2 - p) for k, p in mixture.items())/2
    assert tv > 0.48

    wrong = singletons(ROWS, COLS, sign, {a: 1.}, omit_phase=True)
    assert sum((x.get(k, 0.) - wrong.get(k, 0.))**2 for k in x.keys() | wrong.keys()) > 1.9


@pytest.mark.parametrize("empty_row", [True, False])
@pytest.mark.parametrize("sign", [-1, 1])
def test_empty_run_replaces_the_valley_even_with_one_dimensional_sector(empty_row, sign):
    # SW and NE differ. Leaving the NW shape on the wire would not
    # describe the unique outgoing edge. The all-exterior run is flat.
    empty, active = (("hole",),), ((None,),)
    rows, cols = (empty, active) if empty_row else (active, empty)
    r, s = ((1,), (2,)) if empty_row else ((2,), (1,))
    key, = valleys(rows, cols, r, s, sign)
    assert key[0][0] == (1,)
    expected = {(("hole",), (1,)): 1.} if empty_row else {((1,), ("hole",)): 1.}
    assert compressed(rows, cols, sign, {key: 1.}) == expected
    assert singletons(rows, cols, sign, {key: 1.}) == expected
    # Here a single part is the entire shape encoding.
    assert (key[0][0][0] ^ r[0] ^ s[0]) == 2
