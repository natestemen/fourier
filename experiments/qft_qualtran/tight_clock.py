"""Public integer bounds on packed Young sweeps.

limits: a vertical *original* column of height A touches all its bands. Charge
the best possible horizontal seed against each such column separately,
then pack columns within each vertical seed's own public capacity.
The relaxations can only enlarge the resulting immutable schedule.

adaptive: choose complete-row bands from the two immutable seed lists.
This changes the stable input relabelings and the two output unsorts.
It preserves a single change of reading at the common cut, all public
rank capacities and the complete strip histogram. See balanced() below.
"""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import isqrt

from ..packed_pulses import Limits, _positive, limits as old_limits
from ..slab_crossover import ranked_caps


def _score(rectangles, height, extras):
    """Best useful-tick count with height rows and extras groups of q boxes.

    The first box in each occupied H row is fixed. The remaining groups
    have multiplicity equal to their coverage by overlapping rectangles.
    This multiplicity decreases weakly rightwards and downwards. Choosing
    the largest values, breaking ties in row order, gives a Young ideal.
    The coverage areas follow the nested-union recursion of packed_pulses.
    """
    rows = reward = 0
    width = min(height, rectangles[-1][0])
    layers = rectangles[-1][1]
    for bound, k in reversed(rectangles[:-1]):
        z = min(bound, height)
        rows += z
        reward += min(extras, z*k + width*layers - z*min(k, layers))
        width, layers = z, min(k, layers)
    return rows+min(height, rectangles[-1][0]), reward+min(extras, width*layers)


@lru_cache(maxsize=32768)
def _profile(rectangles, w, q):
    """Nondominated (cells, extra particle ticks) at one chunk pair."""
    z = rectangles[-1][0]
    if not any(k and bound for bound, k in rectangles):
        return ((sum(bound for bound, _ in rectangles), 0),)
    # Above z occupied rows never improve the reward. For fixed extras
    # take the largest possible height. If q covers all the layers, the
    # first candidate below z can gain at most one extra point. Dropping
    # another q rows then loses at least as many ticks as the next point.
    lo = (w-z)//q
    hi = min((w-1)//q, lo+1 if q >= len(rectangles) else w//q)
    out = []
    for t in range(lo, hi+1):
        h = min(z, w-t*q)
        cells, extra = _score(rectangles, h, t)
        if not out or cells+extra > sum(out[-1]):
            out.append((cells, extra))
    return tuple(out)


@lru_cache(maxsize=8192)
def _pack(w, values):
    """Unbounded knapsack with capacity at most w and integer rewards."""
    if not values:
        return 0
    # A column is dominated if the earlier heights already do better.
    dp = [0]*(w+1)
    for height, gain in values:
        if gain <= dp[height]:
            continue
        for i in range(height, w+1):
            alt = dp[i-height]+gain
            if alt > dp[i]:
                dp[i] = alt
    return dp[w]


@lru_cache(maxsize=32768)
def limits(n, chunks, q, moves, second):
    """Drop-in replacement of packed_pulses.limits at finite widths."""
    _positive(n, chunks, q, moves)
    if not 2 <= chunks <= n:
        raise ValueError("invalid chunk count")
    old = old_limits(n, chunks, q, moves, second)
    w = (n+chunks-1)//chunks
    # The old bound already costs logarithmic work for large blocks.
    if w > 20_000:
        return old
    k = (isqrt(1+8*n)+1)//2
    prefix, entries, turns = [], [], []
    cells = rewinds = 0
    for j in range(w.bit_length()):
        r = 1 << j
        z = min(w, (2*r if second else r)-1)
        cells += chunks*z
        rewinds += max(0, (chunks*z-1)//moves)
        entries.append((r, cells))
        for extra in range(1+(min(r, k, w-r+1)-1)//q):
            height = r+q*extra
            profile = _profile(tuple(prefix+[(z, extra)]), w, q)
            # Two bounds. First, charge every rewind at maximal row
            # count. Second, allow fractional rewind ticks proportional
            # to actual cells. The latter separates over opposite chunks.
            bound = chunks*sum(profile[-1])+rewinds
            scaled = max((a+b)*moves+a for a, b in profile)
            gain = min(bound, chunks*scaled//moves)
            turns.append((height, gain))
        prefix.append((z, (min(r, k)-1)//q))
    tight = min(old.pulses, chunks*_pack(w, tuple(turns)))
    hits = min(old.cells, chunks*_pack(w, tuple(entries)))
    return Limits(hits, tight, old.height)


def _bands(path):
    return zip(path, path[1:])


def _paths(w, q, richer):
    """Candidate endpoints, filtered against both kinds of public slots.

    Band (p,e] has e-p <= 2p, except for the first singleton. Before
    any nontrivial band of area a there must be at least a/2 boxes. Apply
    this to the earliest of the i largest bands to get 2w/(2i+1).
    We also filter by the number of potentially nontrivial bands.

    For a V slot to need length L the source column must reach row p+L
    in a band of height >= L. If this is the j-th such band, at most
    j/(p+L) slots per box are needed in that original column. Maximize
    this ratio over endpoints and multiply by w. Check against M[L],
    the number of slots of capacity >= L in the dyadic V histogram.
    Only test the first L on each plateau of M, since demand decreases.
    Thus assigning V runs by descending length to descending capacity
    works, with their true addresses unchanged. H row i keeps cap w//i.
    """
    import numpy as np

    caps = ranked_caps(w)
    usable = 0
    for i, cap in enumerate(caps, 1):
        if cap < 2*w//(2*i+1):
            break
        usable += 1
    slots = np.zeros(w+1, dtype=np.int64)
    for j in range(w.bit_length()):
        r = 1 << j
        slots[1:r+1] += w//np.arange(r, 2*r)
    lengths = np.flatnonzero(slots[1:] != slots[:-1])+1
    capacity = slots[lengths]
    seen = set()
    # Geometric proposals, shifting breakpoints relative to q. Floating
    # point here generates candidates only. All constraints are integral.
    factors = range(18, 31) if richer else range(20, 31, 2)
    phases = 24 if richer else 12
    for tenth in factors:
        for phase in range(phases):
            for cutoff in range(0, (6 if richer else 3)*q, q):
                path = [0, 1]
                eligible = (lengths == 1).astype(np.int64)
                i = nontrivial = 0
                while path[-1] < w:
                    p = path[-1]
                    while (target := int((tenth/10)**(i+phase/phases))) <= p:
                        i += 1
                    # For the wider search, advance an extra partial
                    # period after each clipped geometric breakpoint.
                    if richer:
                        target = int((tenth/10)**(i+2*phase/phases))
                    h = min(2*p, w-p, target-p)
                    if p < cutoff:
                        h = min(h, q)
                    over = lengths[(lengths <= h) & (w*(eligible+1)//(p+lengths) > capacity)]
                    if len(over):
                        h = int(over[0])-1
                    nontrivial += h >= 2 and p+1 <= w//2
                    if not h or nontrivial > usable or len(path) > w.bit_length()+2:
                        break
                    eligible += lengths <= h
                    path.append(p+h)
                if path[-1] == w:
                    seen.add(tuple(path))
    if richer:
        seen.update(_paths(w, q, False))
    return tuple(sorted(seen))


def _coefficients(path, q):
    """Score numerator as a linear combination of 0-indexed row lengths."""
    for p, e in _bands(path):
        yield p, q*(p+e)
        if e-p > q:
            yield p+q, 2*path[-1]


def _mixture(paths, q):
    """Find a public distribution. The floating LP supplies a hint only.

    For a column of height a sum all coefficients at indices below a.
    The maximum expected score per box need only test heights where
    some column sum increases. Validate rounded weights in Python integers.
    Every seed has a single best candidate at most as costly as the
    expected score summed over its original columns. No randomness, LP
    or division is needed in the quantum computation.
    """
    import numpy as np
    from scipy.optimize import linprog

    levels = sorted({i+1 for path in paths for i, _ in _coefficients(path, q)})
    lookup = {a: j for j, a in enumerate(levels)}
    prices = np.zeros((len(paths), len(levels)), dtype=np.int64)
    for i, path in enumerate(paths):
        for row, coeff in _coefficients(path, q):
            prices[i, lookup[row+1]] += coeff
    prices = prices.cumsum(axis=1)
    cost = prices/(2*q*np.asarray(levels))
    opt = linprog([0]*len(paths)+[1],
                  A_ub=np.column_stack((cost.T, -np.ones(len(levels)))),
                  b_ub=np.zeros(len(levels)), A_eq=[[1]*len(paths)+[0]], b_eq=[1])
    weights = ([max(0, round(1_000_000*v)) for v in opt.x[:-1]] if opt.success else [])
    if not any(weights):
        i = int(cost.max(axis=1).argmin())
        weights = [int(j == i) for j in range(len(paths))]
    active = tuple(i for i, v in enumerate(weights) if v)
    numerator = (sum(weights[i]*int(prices[i, j]) for i in active)
                 for j in range(len(levels)))
    ratio = max(Fraction(value, a*2*q*sum(weights)) for a, value in zip(levels, numerator))
    return tuple(paths[i] for i in active), tuple(weights[i] for i in active), ratio


def _control(n, m, bands, count):
    """Grid-wide extra Toffoli-class allowance, both axes and cleanup.

    Keep the Boolean computations through both final unsorts, then
    reverse from the unchanged shapes. A retained s-bit addition, mux
    or comparison needs <= s ANDs including the measured inverse.
    Allow schoolbook products with up to 4s-bit work registers. The
    two P calls remain in the descendant graph. Their wiring and the
    grouping of actual positions are already in transfer_cost. Only
    immutable descriptors are reranked.
    """
    s = n.bit_length()+2
    b = m*bands
    pairs = b*b
    depth = (pairs-1).bit_length()
    comparisons = (1 << depth)*depth*(depth+1)//4
    # Per candidate band: two terms from fixed row wires, products,
    # sums, min selection and broadcast of endpoints. Include forming
    # live heights and the prefix sums and ranking of chosen bands.
    choose = 2*m*count*bands*256*s*s
    # Compare ratios via 2s x 2s cross products. Sort by a padded
    # bitonic network, compute prefix sums/minimum, undo the routing
    # of membership bits, count by image. Include independent slope ranks.
    prefix = 512*s*s*(comparisons+2*pairs)
    # Per axis: stable ties, assign a unique merged key to each band,
    # scatter to boxes and runs. V adapters rank by (length,original id)
    # within a chunk, then pairwise lookup of the associated capacity
    # slot and inverse on both boundaries (at most w live V records).
    # No movement of quantum data beyond the existing position maps.
    w = (n+m-1)//m
    permutations = 2*64*s*(b*b+n*b+m*w*w)
    return choose+prefix+permutations


@dataclass(frozen=True)
class Adaptive:
    pulses: int
    control: int
    paths: tuple
    q: int
    ratio: Fraction
    weights: tuple

    @property
    def cells(self):
        return self.pulses  # each nonempty cell consumes at least one tick

    @property
    def bands(self):
        return max(map(len, self.paths))-1

    def choose(self, shape):
        """Shape-controlled row intervals, ties by public candidate order."""
        def score(path):
            return sum(c*shape[i] for i, c in _coefficients(path, self.q) if i < len(shape))
        return min(self.paths, key=score)


@lru_cache(maxsize=8192)
def adaptive(n, chunks, q, moves, *, richer=False):
    """Two public region clocks and one extra control budget for their grid.

    Requires no rewind ticks, e.g. all vertices materialized. Return None
    outside this finite search, so callers can use a fixed schedule.
    richer explores more phases, spacing factors and short early bands.
    """
    _positive(n, chunks, q, moves)
    if not 2 <= chunks <= n:
        raise ValueError("invalid chunk count")
    m, w = chunks, (n+chunks-1)//chunks
    if moves < n or w > 20_000 or q > min(n, 2**31) or not (paths := _paths(w, q, richer)):
        return None
    chosen, weights, ratio = _mixture(paths, q)
    pulses = int(m*m*w*ratio+w)
    control = _control(n, m, max(map(len, chosen))-1, len(chosen))
    return Adaptive(pulses, control, chosen, q, ratio, weights)


@dataclass(frozen=True)
class SeedBand:
    chunk: int
    offset: int
    rows: tuple

    @property
    def slope(self):
        return Fraction(len(self.rows), self.rows[0])


def balanced(clock, images, domains):
    """Reference compiler. Return two lists of (merged key, SeedBand).

    Keep seed labels in original complete-row order. The key controls
    a stable relabeling of entire bands on the input permutation. Use
    the SAME keys for both readings of a band and for both whole-tableau
    output unsorts, then restore from the known final seed fillings.
    Endpoints, slopes, prefix membership and keys are functions of the
    two unchanged seed shape lists alone. Uncompute before releasing
    those lists. Neither a mutable matching nor an intermediate word
    is needed for cleanup.

    Proof of the public clock. A band i has h_i rows and v_i columns.
    Each pair costs either x = v_i h_j cells in region one (image V)
    or y = h_i v_j in region two (domain V). The kernel min(x,y) is
    the inner product of functions v_i 1[0,h_i/v_i]. Within a seed its
    self sum is at most S = sum_b (p_b+e_b) v_b. Indeed the diagonal
    costs at most (e_b-p_b) v_b and earlier bands contribute at most
    2 p_b v_b. Thus the two full self sums are bounded by A and B,
    respectively m times the sum of seed S on each axis, by Cauchy.

    For prices u,v >= 0 scale domain heights by u and image heights
    by v. Cauchy and AM-GM give sum min(u x, v y) <= sqrt(u v A B)
    <= (u A + v B)/2. Therefore the convex set of fractionally split
    assignments intersects the rectangle [0,A/2] x [0,B/2]. Otherwise
    a separating line with nonnegative prices contradicts that bound
    (equivalently add the positive quadrant to the assignment set).
    Greedy fractional knapsack, increasing x/y, then suffices. Round
    the split pair by the cheaper overrun, at most xy/(x+y) <= w
    since h_i v_i <= 2w and likewise for j. Minimize the maximum
    integer excess to find a prefix with at most that overrun.

    For a vertical run longer than q each horizontal run of length u
    pays at most u/q EXTRA ticks, so each such vertical run costs at
    most m*w/q extra. In (p,e] there are lambda[p+q] such runs if
    e-p>q and none otherwise (zero-based rows). This is precisely the
    second term of _coefficients after dividing by 2q. Together with
    S/2, each seed can pay this from ratio*w by _mixture. Both clocks
    thus fit floor(m^2*w*ratio + w), including the unsplit last pair.
    """
    if len(images) != len(domains):
        raise ValueError("different chunk counts")
    m = len(images)

    def ordered(seeds, sign):
        bands = []
        budget = 0
        for chunk, shape in enumerate(seeds):
            for p, e in _bands(clock.choose(shape)):
                if p < len(shape):
                    bands.append(SeedBand(chunk, p, tuple(shape[p:e])))
                    budget += (p+e)*shape[p]
        return sorted(bands, key=lambda b: sign*b.slope), m*budget

    left, a = ordered(images, -1)
    right, b = ordered(domains, 1)
    pairs = []
    for i, band in enumerate(left):
        for j, other in enumerate(right):
            x = band.rows[0]*len(other.rows)
            y = len(band.rows)*other.rows[0]
            pairs.append((Fraction(x, y), i, j, x, y))
    # x/y increases weakly in both indices. The integer prefix (ties
    # by i,j) is a northwest ideal and takes one cut through whole bands.
    pairs.sort()
    first, second = 0, sum(item[-1] for item in pairs)
    best, cut = max(-a, 2*second-b), 0
    for count, (_, i, j, x, y) in enumerate(pairs, 1):
        first += x
        second -= y
        excess = max(2*first-a, 2*second-b)
        if excess < best:
            best, cut = excess, count
    # In increasing key order insert image i after exactly k_i domains.
    # Reverse the image list for ties. Now j.key < i.key iff (i,j)
    # belongs to region one. The ordinary strict/weak decoder suffices.
    k = [0]*len(left)
    for _, i, j, _, _ in pairs[:cut]:
        k[i] += 1
    return (tuple((k[i]+len(left)-1-i, band) for i, band in enumerate(left)),
            tuple((j+sum(t <= j for t in k), band) for j, band in enumerate(right)))
