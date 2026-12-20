"""Finite arithmetic checks for quasilinear signed-strip preparation.

Small values of the concentration parameter deliberately exercise
nonconstant height choices. They do not test a tail probability bound.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, groupby, permutations
from math import ceil, log, pi, prod, sqrt
from pathlib import Path
from random import Random
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from pieri_stream import skew_weight  # noqa: E402
from skew_batch import exact_weight, intervals  # noqa: E402


def reciprocal(d, z):
    return prod((z-a)/(z-b-1) for a, b in intervals(d))


SMALL = [(0,), (1, 2, 3, 4), (-3, -1, 1, 3, 5),
         (-8, -7, -1, 0, 1, 6), (-2, -1, 0, 2, 4, 5, 7)]


@pytest.mark.parametrize("d", SMALL)
def test_linear_drift_and_conditional_variance(d):
    for size in range(1, len(d)+1):
        for u in combinations(d, size):
            for z in (2+1j, -3+3j, 19j):
                r = reciprocal(u, z)
                drift, variance = 0j, 0.
                for x in u:
                    rate = float(exact_weight(u, x))
                    nxt = tuple(y for y in u if y != x)
                    jump = reciprocal(nxt, z)-r
                    assert abs(jump+r/(z-x)) < 2e-14
                    drift += jump*rate
                    variance += abs(jump)**2*rate
                assert abs(drift-(1-r)) < 1e-13
                assert abs(variance+r.imag/z.imag) < 1e-13


@pytest.mark.parametrize("d", SMALL)
def test_expected_reciprocal_tracks_the_discrete_chord(d):
    z = d[0]+2j
    law = {d: F(1)}
    k = len(d)
    for step in range(k+1):
        assert sum(law.values()) == 1
        mean = sum(float(prob)*reciprocal(u, z) for u, prob in law.items())
        assert abs(mean-((1-step/k)*reciprocal(d, z)+step/k)) < 1e-13
        nxt = defaultdict(F)
        for u, prob in law.items():
            for x in u:
                rate = exact_weight(u, x)
                if rate:
                    nxt[tuple(y for y in u if y != x)] += prob*rate/len(u)
        law = nxt


def power_ceiling(x):
    return 1 << (x-1).bit_length()


def chord_distance(r):
    delta = 1-r
    t = min(.5, max(0., -(r.conjugate()*delta).real/abs(delta)**2))
    return abs(r+t*delta)


def forecast(d, budget):
    k = len(d)
    params = []
    failures = defaultdict(list)
    for l, end in intervals(d):
        y = power_ceiling(max(budget, end-l+1))
        while True:
            r = reciprocal(d, l+1j*y)
            if r.real >= .5 or -y*r.imag >= budget:
                break
            failures[y].append(l)
            y *= 2
        assert y <= power_ceiling(max(8*k, budget))
        # Nearest point on the first half of the chord.
        assert chord_distance(r) >= budget/(4*y)
        peak = 0 if r.real >= .5 else round(-k*r.real/(1-r.real))
        params.append((y, min((k-1)//2, max(0, peak))))
    return params, failures


@pytest.mark.parametrize("d", SMALL + [tuple(range(0, 17, 2))])
def test_discrete_stopped_martingale(d):
    k = len(d)
    last = (k-1)//2
    budget = 2
    params, _ = forecast(d, budget)
    for (head, _), (y, _) in zip(intervals(d), params, strict=True):
        z = head+1j*y
        initial = reciprocal(d, z)
        distance = chord_distance(initial)
        theta = budget/(1024*distance)
        # Keep the largest accumulated conditional variance among
        # non-stopped paths reaching each possible set.
        frontier = {d: 0.}
        for s in range(last+1):
            j = k-s
            nxt = defaultdict(float)
            for u, variance in frontier.items():
                r = reciprocal(u, z)
                m = k*(r-1)/j-(initial-1)
                chord = (j*initial+s)/k
                assert abs(r-chord-j*m/k) < 1e-13
                assert variance <= 40*distance**2/budget
                if abs(m) >= distance/2:
                    continue
                assert abs(r) >= abs(chord)/2
                if s == last:
                    continue
                assert k/(j-1) <= 2
                drift, increment = 0j, 0.
                children = []
                for x in u:
                    prob = float(exact_weight(u, x)/j)
                    if not prob:
                        continue
                    v = tuple(a for a in u if a != x)
                    after = reciprocal(v, z)
                    jump = k*(after-1)/(j-1)-(initial-1)-m
                    centered = k/(j-1)*(after-r-(1-r)/j)
                    assert abs(jump-centered) < 1e-13
                    assert abs(jump) <= 28*distance/budget
                    assert theta*abs(jump) <= 1
                    drift += prob*jump
                    increment += prob*abs(jump)**2
                    children.append(v)
                assert abs(drift) < 1e-13
                assert increment <= -4*r.imag/(j*y)+1e-13
                for v in children:
                    nxt[v] = max(nxt[v], variance+increment)
            frontier = nxt


@pytest.mark.parametrize("d", [
    tuple(range(13))+tuple(range(14, 177)),
    tuple(range(0, 193, 2))+tuple(range(194, 4096)),
    tuple(range(-60, -19, 3))+tuple(range(80, 187))+tuple(range(400, 501, 2)),
    tuple(x for x in range(2300) if x % 41 and x % 307 != 6),
    tuple(i*10**5 for i in range(32)),
])
def test_packing_and_failed_heights(d):
    budget = 2
    params, failures = forecast(d, budget)
    starts = [a for a, _ in intervals(d)]
    levels = sum(y*len(rows) for y, rows in failures.items())
    assert sum(y for y, _ in params) == levels+sum(
        power_ceiling(max(budget, b-a+1)) for a, b in intervals(d))
    if len(d) > 2000:
        assert failures
    for y, bad in failures.items():
        chosen = [next(g) for _, g in groupby(bad, key=lambda a: a//y)]
        for a in chosen:
            count = sum(x//y == a//y for x in starts)
            p = 1/reciprocal(d, a+1j*y)
            assert count <= 11*pi*budget*abs(p-1)
        # One sampled bin per interval, charged by harmonic tails.
        total = sum(abs(1/reciprocal(d, a+1j*y)-1) for a in chosen)
        assert total <= (4+2*log(1+d[-1]-d[0]))*len(d)/y


def weight(k, y, peak, step):
    width = 1 << (abs(step-peak)+1).bit_length()-1
    return min(k, ceil(64*k*y/width))


def dyadic_cover(a, b):
    """Decompose the half-open interval of steps into disjoint aligned ranges."""
    while a < b:
        size = 1 << ((b-a).bit_length()-1)
        if a:
            size = min(size, a & -a)
        yield a, size
        a += size


def codebooks(k, params):
    steps = (k+1)//2
    by_node = defaultdict(list)
    for i, (y, peak) in enumerate(params):
        width = 1
        while width <= steps:
            # 1+|s-peak| lies in [width,2*width).
            spans = [(peak+width-1, peak+2*width-1),
                     (peak-2*width+2, min(peak, peak-width+2))]
            for a, b in spans:
                for node in dyadic_cover(max(0, a), min(steps, b)):
                    by_node[node].append((i, min(k, ceil(64*k*y/width))))
            width *= 2
    for s in range(steps):
        offset = 0
        codes = {}
        for level in range(steps.bit_length()):
            width = 1 << level
            for i, w in by_node[s//width*width, width]:
                assert i not in codes
                assert w == weight(k, *params[i], s)
                codes[i] = (offset, w)
                offset += w
        assert len(codes) == len(params)
        yield power_ceiling(2*(k+offset)), codes


def test_sparse_schedule_matches_full_code_intervals():
    # Small heights and separated peaks make the nonconstant weights visible.
    k = 8193
    params = [(1, 0), (2, 96), (4, 1088), (8, 3710), (1, 4096)]
    total = 0
    seen = set()
    for w, codes in codebooks(k, params):
        current = 0
        for start, width in sorted(codes.values()):
            assert start == current
            current += width
            seen.add(width)
        assert 2*(k+current) <= w < 4*(k+current)
        total += w
    assert len(seen) > 4
    assert total < 4*k*k*(1+256*(1+log(k))*sum(y for y, _ in params))


def evaluate(charges, x):
    return (charges[x], prod((F(abs(x-p))**e for p, e in charges.items() if p != x),
                             start=F(1)))


def update(events):
    edits = Counter()
    for _, x in events:
        edits[x] += 1
        edits[x+1] -= 1
    return edits


def replay(d, attempts):
    """Exact time recursion, backstopped by a separate direct one-box evaluator."""
    chains = intervals(d)
    heads = [x for x, _ in chains]
    charges = Counter(heads)
    charges = Counter({x: -v for x, v in charges.items()})
    charges.update(y+1 for _, y in chains)
    counts = Counter(i for _, i, _ in attempts)
    root = {i: [(x, *evaluate(charges, x)) for x in range(heads[i], heads[i]+c+1)]
            for i, c in counts.items()}
    live = list(d)
    accepted_step = None
    budget = Counter()

    def descend(slots, table, depth):
        nonlocal accepted_step
        records = sum(map(len, table.values()))
        assert records <= 2*len(slots)
        budget[depth] += records
        if len(slots) == 1:
            step, i, threshold = slots[0]
            x, e, mass = table[i][0]
            rate = mass if e == -1 and x <= chains[i][1] else F()
            assert rate == exact_weight(live, x)
            if accepted_step != step and threshold < rate:
                live.remove(x)
                accepted_step = step
                return [(i, x)]
            return []
        mid = len(slots)//2
        left = Counter(i for _, i, _ in slots[:mid])
        right = Counter(i for _, i, _ in slots[mid:])
        picked = descend(slots[:mid], {i: table[i][:c+1] for i, c in left.items()}, depth+1)
        shifts = Counter(i for i, _ in picked)
        edits = update(picked)
        next_table = {}
        for i, count in right.items():
            begin = shifts[i]
            rows = table[i][begin:begin+count+1]
            assert len(rows) == count+1
            next_table[i] = [(x, e+de, v*dv)
                             for x, e, v in rows for de, dv in [evaluate(edits, x)]]
        return picked+descend(slots[mid:], next_table, depth+1)

    out = descend(attempts, root, 0)
    assert max(budget.values()) <= 2*len(attempts)
    return out


@pytest.mark.parametrize("d", SMALL + [tuple(range(12))+tuple(range(14, 23))])
def test_time_recursion_and_positive_conditional_tapes(d):
    k = len(d)
    params, _ = forecast(d, 2)
    rng = Random(k)
    tape = []
    names = list(range(len(params)))
    for s in range((k+1)//2):
        tape.extend((s, rng.choice(names), F(rng.randrange(4*k), 4)) for _ in range(5))
        tape.extend((s, i, F()) for i in rng.sample(names, len(names)))
    chosen = replay(d, tape)
    assert len(chosen) == (k+1)//2
    live = list(d)
    for s, (total, codes) in enumerate(codebooks(k, params)):
        x = chosen[s][1]
        p = F(k-s, total)
        assert 0 < p <= F(1, 2)
        success = {}
        for i, (a, b) in enumerate(intervals(d)):
            target = next((y for y in live if a <= y <= b), None)
            if target is not None:
                rate = exact_weight(live, target)
                width = codes[i][1]
                assert rate <= width
                success[target] = F(width, total)*rate/width
        assert sum(success.values()) == p
        for j in range(4):
            assert (1-p)**j*success[x] == (1-p)**j*p*exact_weight(live, x)/(k-s)
        # In the good/bad plane apply a good-flag sign flip followed by
        # reflection about the prepared vector. Its sign matters when
        # the number of earlier attempts is in superposition.
        good = sqrt(1-p)/(2*sqrt(1-p))
        bad = sqrt(1-good**2)
        overlap = bad**2-good**2
        assert 2*overlap*good+good == pytest.approx(1.)
        assert 2*overlap*bad-bad == pytest.approx(0.)
        live.remove(x)


@lru_cache(maxsize=256)
def _clean_step(start, live, bits, attempts, wrong_sign):
    """Contract the conditional adjoint against the actual uniform tapes.

    Use the small-strip branch of (6), with all proposal widths capped
    at the epoch size. Keep the flag and every comparison-fraction basis
    state explicitly in a slot. Different attempt slots are tensor factors
    at a fixed first-success index, so no dense tape product is needed.
    """
    k = len(start)
    names = intervals(start)
    width = power_ceiling(2*(k+len(names)*k))
    p = len(live)/width
    size = width*(1 << bits)
    outcome = np.full((width, 1 << bits), -1, dtype=int)
    for i, (lo, hi) in enumerate(names):
        x = next((v for v in live if lo <= v <= hi), None)
        if x is not None:
            threshold = round((1 << bits)*exact_weight(live, x)/k)
            outcome[i*k:(i+1)*k, :threshold] = live.index(x)
    outcome = outcome.ravel()
    reject = outcome == -1
    uniform = np.full(size, 1/sqrt(size))

    # U|0> on the tape and flag, followed by the two reflections.
    a = reject/(2*sqrt(1-p))
    state = np.stack((np.sqrt(1-a*a), a))*uniform
    flip = state.copy()
    flip[1] *= -1
    amplified = 2*np.sum(state*flip)*state-flip
    if wrong_sign:
        amplified *= -1
    assert np.sum(amplified**2) == pytest.approx(1.)
    # Projection onto clean flags after the X and rejection at this
    # slot. Only equal first-success indices survive index erasure.
    r = np.sum(uniform[reject]*amplified[1, reject])
    out = {}
    for i, x in enumerate(live):
        allowed = outcome == i
        if not np.any(allowed):
            continue
        success = np.sum(uniform[allowed])/sqrt(np.count_nonzero(allowed))
        # Failure slots precede j. All later uniform factors contract to one.
        out[x] = success*sum(sqrt(p*(1-p)**j)*r**j for j in range(attempts))
    return out


def _strip_error(d, sign, bits, attempts, wrong_sign=False):
    # The joint unit vector includes all flags, indices and timeouts.
    # Only its clean projection contributes to the overlap with the target.
    overlap = 0.
    for order in permutations(d):
        physical = tuple(sign*x for x in order)
        target = skew_weight(physical, sign)
        if not target:
            continue
        amplitude = sign**sum(x > y for i, y in enumerate(physical) for x in physical[:i])
        start = live = d
        for x in order:
            if len(live) == len(start)//2:
                start = live
            amplitude *= _clean_step(start, live, bits, attempts, wrong_sign).get(x, 0.)
            live = tuple(a for a in live if a != x)
        overlap += target*amplitude
    assert overlap <= 1+1e-12
    return sqrt(max(0., 2-2*overlap))


@pytest.mark.parametrize("sign", (1, -1))
@pytest.mark.parametrize("d", [(-3, 0), (0, 1, 4), (-5, -1, 0, 2), (0, 1, 4, 7, 8)])
def test_finite_tape_adjoint_and_signed_word_amplitudes(d, sign):
    coarse = _strip_error(d, sign, 4, 512)
    fine = _strip_error(d, sign, 10, 512)
    assert fine < .005 and fine < coarse
    assert _strip_error(d, sign, 10, 2) > .5
    assert _strip_error(d, sign, 10, 512, wrong_sign=True) > 1.
