"""Compile the balanced grid's public clocks at larger finite widths.

The quantum schedule, controls and per-shape scoring rule are those of
tight_clock. Only the classical search changes. Find vertical constraints
by quotient intervals and solve a smaller linear program, adding violated
heights and improving paths as needed. Validate the resulting distribution
over ALL original column heights using exact integer arithmetic.
"""
from bisect import bisect_left, insort
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import accumulate

from ..slab_crossover import ranked_caps
from . import tight_clock as clock


@lru_cache(maxsize=64)
def _thresholds(w):
    """First forbidden height for each count of qualifying bands.

    M[L] = sum_{dyadic r >= L} floor(w/(r+L-1)) is the number of V
    slots of capacity >= L. Record its plateaus by summing differences
    over constant quotients, including a final plateau of zero slots.
    If the new band follows p rows and is the j-th of height >= L,
    the certificate fails at L iff
        floor(w*j/(p+L)) > M[L], i.e. p <= floor(w*j/(M[L]+1))-L.
    The RHS decreases within each plateau. Only strict left-to-right
    maxima at the first L on plateaus can ever be the first failure.
    """
    changes = Counter()
    for i in range(w.bit_length()):
        r = 1 << i
        lo = 1
        while lo <= min(r, w-r+1):
            v = w//(r+lo-1)
            hi = min(r, w//v-r+1)
            changes[lo] += v
            changes[hi+1] -= v
            lo = hi+1
    heights = sorted(changes)
    capacities = tuple(accumulate(changes[x] for x in heights))
    out = []
    for j in range(1, w.bit_length()+3):
        limits, failures = [], []
        for height, capacity in zip(heights, capacities):
            last = w*j//(capacity+1)-height
            if last >= 0 and (not limits or last > limits[-1]):
                limits.append(last)
                failures.append(height)
        out.append((limits, failures+[w+1]))
    return out


def _paths(w, q, richer):
    """Enumerate the same geometric proposals as tight_clock._paths."""
    usable = 0
    for i, cap in enumerate(ranked_caps(w), 1):
        if cap < 2*w//(2*i+1):
            break
        usable += 1
    thresholds = _thresholds(w)
    seen = set()
    factors = range(18, 31) if richer else range(20, 31, 2)
    phases = 24 if richer else 12
    for tenth in factors:
        for phase in range(phases):
            # All proposal bases are >= 1.8, so this reaches beyond w.
            levels = range(2*w.bit_length()+1)
            geom = [int((tenth/10)**(i+phase/phases)) for i in levels]
            target = ([int((tenth/10)**(i+2*phase/phases)) for i in levels]
                      if richer else geom)
            for cutoff in range(0, (6 if richer else 3)*q, q):
                path, heights = [0, 1], [1]
                i = nontrivial = 0
                while path[-1] < w and len(path) <= w.bit_length()+2:
                    p = path[-1]
                    while geom[i] <= p:
                        i += 1
                    h = min(2*p, w-p, target[i]-p)
                    if p < cutoff:
                        h = min(h, q)
                    # Failure height for j+1 bands is nonincreasing in
                    # j. Scan from largest j and require at least j old
                    # bands reaching this height. A larger actual count
                    # only tightens the inequality. If the old bands
                    # fall short at that failure they also fall short
                    # at every greater height.
                    for j in range(len(heights), -1, -1):
                        limits, failures = thresholds[j]
                        fail = failures[bisect_left(limits, p)]
                        if fail > h:
                            break
                        if not j or heights[-j] >= fail:
                            h = fail-1
                            break
                    nontrivial += h >= 2 and p+1 <= w//2
                    if not h or nontrivial > usable:
                        break
                    insort(heights, h)
                    path.append(p+h)
                if path[-1] == w:
                    seen.add(tuple(path))
    if richer:
        seen.update(_paths(w, q, False))
    return tuple(sorted(seen))


def _certify(paths, weights, q):
    """Exact maximum expected score per box at every increase in cost."""
    changes = Counter()
    for path, weight in zip(paths, weights, strict=True):
        for row, value in clock._coefficients(path, q):
            changes[row+1] += weight*value
    total = best = 0
    height = 1
    for a in sorted(changes):
        total += changes[a]
        if total*height > best*a:
            best, height = total, a
    return Fraction(best, height*2*q*sum(weights))


def _mixture(paths, q):
    """Restricted LP with primal and dual separation on sparse increments.

    Rows are possible column heights and columns are candidate bandings.
    The primal distribution pays a cumulative sum of score increments
    divided by 2*q*height. The dual distribution prices an increment
    via the corresponding suffix sum. Optimality is optional. Even after
    early termination the integer certificate includes every height.
    """
    import numpy as np
    from scipy.optimize import linprog

    if len(paths) < 64:
        return clock._mixture(paths, q)
    heights, candidates, costs = [], [], []
    for i, path in enumerate(paths):
        for row, value in clock._coefficients(path, q):
            heights.append(row+1)
            candidates.append(i)
            costs.append(value)
    levels, index = np.unique(heights, return_inverse=True)
    index = index.ravel()
    scale = 2*q*levels
    candidates = np.asarray(candidates)
    costs = np.asarray(costs, dtype=float)
    rows = np.unique(np.searchsorted(levels, np.geomspace(1, levels[-1], 48)))
    cols = np.linspace(0, len(paths)-1, 24, dtype=int)

    def violated(slack, count):
        take = np.flatnonzero(slack > 1e-6)
        if len(take) > count:
            take = take[np.argpartition(-slack[take], count-1)[:count]]
        return take

    best, result = float("inf"), None
    for _ in range(20):
        # Accumulate each increment at the next selected row.
        which = np.full(len(paths), -1, dtype=int)
        which[cols] = np.arange(len(cols))
        r, c = np.searchsorted(rows, index), which[candidates]
        use = (c >= 0) & (r < len(rows))
        sums = np.bincount(r[use]*len(cols)+c[use], weights=costs[use],
                           minlength=len(cols)*len(rows))
        matrix = sums.reshape(len(rows), len(cols)).cumsum(axis=0)/scale[rows, None]
        opt = linprog([0]*len(cols)+[1], A_ub=np.column_stack((matrix, -np.ones(len(rows)))),
                      b_ub=np.zeros(len(rows)), A_eq=[[1]*len(cols)+[0]], b_eq=[1])
        if not opt.success:
            break
        weights = np.zeros(len(paths))
        weights[cols] = opt.x[:-1]
        duty = np.bincount(index, weights=costs*weights[candidates]).cumsum()/scale
        if duty.max() < best:
            best, result = duty.max(), weights
        dual = np.zeros(len(levels))
        dual[rows] = -opt.ineqlin.marginals/scale[rows]
        prices = np.bincount(candidates, weights=costs*dual[::-1].cumsum()[::-1][index])
        rising = duty > np.r_[0, duty[:-1]]
        more_rows = violated((duty-opt.fun)*rising, 24)
        more_cols = violated(opt.fun-prices, 16)
        if not len(more_rows) and not len(more_cols):
            break
        rows = np.union1d(rows, more_rows)
        cols = np.union1d(cols, more_cols)
    if result is None:
        return clock._mixture(paths[:24], q)
    integers = [max(0, round(1_000_000*x)) for x in result]
    chosen = tuple(p for p, v in zip(paths, integers) if v)
    weights = tuple(v for v in integers if v)
    return chosen, weights, _certify(chosen, weights, q)


@lru_cache(maxsize=4096)
def adaptive(n, chunks, q, moves, *, richer=False, fast=False):
    """Return the same Adaptive schedule type for widths up to 250,000.

    At small widths preserve the original LP's exact tie choices by
    default. fast=True requests the accelerated search at all widths.
    """
    clock._positive(n, chunks, q, moves)
    if not 2 <= chunks <= n:
        raise ValueError("invalid chunk count")
    w = (n+chunks-1)//chunks
    if w <= 20_000 and not fast:
        return clock.adaptive(n, chunks, q, moves, richer=richer)
    if moves < n or w > 250_000 or q > min(n, 2**31):
        return None
    paths = _paths(w, q, richer)
    if not paths:
        return None
    chosen, weights, ratio = _mixture(paths, q)
    pulses = int(chunks*chunks*w*ratio+w)
    control = clock._control(n, chunks, max(map(len, chosen))-1, len(chosen))
    return clock.Adaptive(pulses, control, chosen, q, ratio, weights)
