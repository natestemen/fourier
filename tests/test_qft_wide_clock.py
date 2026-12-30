"""Cross-check sparse compilation and independently replay large certificates."""
from experiments.qft_qualtran import tight_clock as old
from experiments.qft_qualtran import wide_clock as wide


def test_sparse_candidates():
    # Include quotient changes, exact powers of two and a short last band.
    for w, q in [(1, 1), (3, 1), (6, 2), (31, 4), (32, 2), (257, 8),
                 (2000, 23), (65536, 130), (166667, 204), (250000, 250)]:
        assert wide._paths(w, q, False) == old._paths(w, q, False)
    assert wide._paths(166667, 204, True) == old._paths(166667, 204, True)


def test_existing_clock():
    args = (10000, 5, 23, 10001)
    expected = old.adaptive(*args, richer=True)
    assert wide.adaptive(*args, richer=True) == expected
    accelerated = wide.adaptive(*args, richer=True, fast=True)
    assert abs(accelerated.pulses-expected.pulses) < 10
    assert wide.adaptive(1_000_000, 6, 204, 4) is None
    assert wide.adaptive(1_000_002, 4, 204, 1_000_003) is None


def test_million_certificate():
    # Independent integer comparison at every possible column height.
    for m, q in [(6, 204), (4, 250)]:
        n = 1_000_000
        w = (n+m-1)//m
        clock = wide.adaptive(n, m, q, n+1, richer=True)
        assert clock.control > 0 and clock.ratio < 3
        assert clock.bands <= w.bit_length()+2
        changes = [0]*(w+1)
        for path, weight in zip(clock.paths, clock.weights, strict=True):
            assert weight > 0 and path[:2] == (0, 1) and path[-1] == w
            for p, e in zip(path, path[1:]):
                assert p < e and (e == 1 or e-p <= 2*p)
                changes[p+1] += weight*q*(p+e)
                if e-p > q:
                    changes[p+q+1] += weight*2*w
        numerator = clock.ratio.numerator*sum(clock.weights)*2*q
        attained = False
        cost = 0
        for height in range(1, w+1):
            cost += changes[height]
            slack = numerator*height-cost*clock.ratio.denominator
            assert slack >= 0
            attained |= slack == 0
        assert attained
        assert clock.cells == clock.pulses == int(m*m*w*clock.ratio+w)
