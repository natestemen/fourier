"""Angle counts for one grouped grid with direct children.

These are padded calls to selected angle routines, not gate counts. The
direct and grid sides both omit arithmetic, synthesis, public rotations,
reflections and Boolean wiring. The grid also omits signed conversions,
frontier shuffles, wedge preparation and mass tables. A smaller total here
does not establish a circuit advantage.

Run python -m experiments.slab_crossover for the sweep.
"""

from dataclasses import dataclass
from functools import lru_cache
from math import isqrt


def _positive(n):
    if type(n) is not int or n < 1:
        raise ValueError("expected a positive integer")
    return n


def _sums(r):
    """Sums of powers 1 through 4 from 1 to r."""
    first = r*(r+1)//2
    second = first*(2*r+1)//3
    return first, second, first**2, second*(3*r*r+3*r-1)//5


def _launches(n):
    """Sum of 2 ceil(sqrt(m)) + 1 over 1 <= m <= n."""
    r = isqrt(n)
    return 4*_sums(r)[1] - r + (n-r*r)*(2*r+3)


@lru_cache(maxsize=8192)
def direct_angles(n):
    """Young generator and weight-tree angle counts for the direct QFT.

    For each level m >= 2 the comparison circuit calls the column (or its inverse)
    2 ceil(sqrt(m)) + 1 times. Each column schedules m-1 generators
    and K_m-1 branching nodes. Grouping by squares and by powers of two
    avoids a loop over all levels.
    """
    _positive(n)
    r = isqrt(n)
    s1, s2, s3, s4 = _sums(r)
    # Full sqrt block j contributes (4j²-1) j(j-1) generator angles.
    generators = 4*(s4-s3) - s2 + s1
    generators += (2*r+3)*(n-r*r)*(r*r+n-1)//2
    tree = 0
    end, capacity = 1, 4
    while end < n:
        last = min(n, (capacity-1)**2//2)
        tree += (capacity-1)*(_launches(last)-_launches(end))
        end, capacity = last, 2*capacity
    return generators, tree


def digit_angles(n):
    """One padded binary preparation for each factorial digit, incl. masks."""
    k = (_positive(n)-1).bit_length()
    return k*n - (1 << k) + 1


def _bands(w):
    for j in range(_positive(w).bit_length()):
        r = 1 << j
        yield r, min(r, w-r+1), w//r


def ranked_caps(w):
    """Size caps for nontrivial orientation changes at the common cut.

    A band [r,r+H) with a boxes forces the preceding r-1 rows to have
    at least ceil(a/H) boxes each. Maximize a subject to this condition.
    Omit single rows and columns, whose reading tableaux coincide.
    Rank the remaining bands in each chunk by their actual sizes, using
    saved shapes. For rank s the earliest of the first s bands starts at
    r >= 2. Its predecessors take at least (r-1)/r >= 1/2 times the
    rank-s size in addition to the s disjoint bands.
    """
    caps = []
    for r, h, v in _bands(w):
        q, tail = divmod(w, r+h-1)
        a = q*h + max(0, tail-r+1)
        if h > 1 and v > 1 and a >= 3:
            caps.append(a)
    ordered = sorted(caps, reverse=True)
    return tuple(min(a, 2*w//(2*s+1)) for s, a in enumerate(ordered, 1)
                 if 2*w//(2*s+1) >= 3)


def grid_slots(n, w):
    """Cells and padded one-particle walks for one pair of chunks.

    At a cell v_free = h - #forced = k - sum_i max(S_i-R_i,0).
    Thus at most min(h,k,K) particles are needed at mode cap K. The
    number of cells reaching particle slot p is a product of counts of
    runs of length at least p. For j < k both ordered pairs put H on j
    and V on k. Diagonal pairs count once.
    """
    if _positive(w) > _positive(n):
        raise ValueError("chunk wider than the root")
    bands = tuple(_bands(w))
    modes = 1 + (isqrt(1+8*n)-1)//2
    cells = particles = 0
    for p in range(1, min(w, modes)+1):
        previous = count = 0
        for r, h, _ in bands:
            # Row i has length <= floor(w/i). Column l has at most
            # floor(w/l)-r+1 entries left in this band, capped at h.
            rows = max(0, min(h, w//p-r+1))
            columns = w//(r+p-1) if p <= h else 0
            count += columns*(2*previous+rows)
            previous += rows
        if p == 1:
            cells = count
        particles += count
    return cells, particles


@dataclass(frozen=True)
class Comparison:
    n: int
    chunks: int
    width: int
    band_caps: tuple[int, ...]
    cells: int
    particles: int
    direct_generators: int
    direct_tree: int
    chunk_fourier: int
    band_fourier: int
    chunk_actions: int
    band_actions: int
    unsorts: int
    digits: int
    box_per_particle: int
    dense_per_particle: int

    @property
    def direct(self):
        return self.direct_generators + self.direct_tree

    @property
    def transfers(self):
        return (self.chunk_fourier + self.band_fourier + self.chunk_actions
                + self.band_actions + self.unsorts + self.digits)

    @property
    def available_per_particle(self):
        return (self.direct-self.transfers)/self.particles

    @property
    def box_total(self):
        return self.transfers + self.particles*self.box_per_particle

    @property
    def dense_total(self):
        return self.transfers + self.particles*self.dense_per_particle


def compare(n, chunks):
    """Known-size root, balanced chunks with a common padded width.

    Group rows by descending band index, columns by ascending index.
    All j > k rectangles form one northwest ideal with orientation V/H.
    At its boundary reseed once to H/V, then complete j <= k. Restore
    from the final seeds after two direct whole-tableau unsorts.
    """
    if not 2 <= _positive(chunks) <= _positive(n):
        raise ValueError("need at least two nonempty chunks per axis")
    m, w = chunks, (n+chunks-1)//chunks
    caps = ranked_caps(w)
    cells, particles = grid_slots(n, w)

    # Both axes save and restore at chunk width (four extractions each).
    # Initial permutation-side actions only relabel. At the common cut
    # a band change needs two extractions, both on the moving frontier.
    def action(v):
        return v*(v-1)//2

    d = (2*n).bit_length()  # Translate contents in [-n,n] to [0,2n].
    rounds = 4*(1 << (4*d+3).bit_length())
    # Both directions of each launch count. L has d tree angles and
    # R has d tree angles plus one acceptance angle.
    box = (2*rounds+1)*(2*d+1)

    # Sensitivity only. Pad A by the identity to B modes. The left
    # launch samples uniformly by Hadamards. The right launch prepares
    # a signed column with a public acceptance amplitude sqrt(B) sin θ.
    # t = ceil(11 sqrt(B)/14) suffices as pi < 22/7. This ignores the
    # dense column tables and their coherent access, potentially dominant.
    modes = 1 + (isqrt(1+8*n)-1)//2
    f = (modes-1).bit_length()
    dense_rounds = isqrt((121*(1 << f)-1)//196)+1
    dense = (2*dense_rounds+1)*f

    return Comparison(
        n=n, chunks=m, width=w, band_caps=caps,
        cells=m*m*cells, particles=m*m*particles,
        direct_generators=direct_angles(n)[0], direct_tree=direct_angles(n)[1],
        chunk_fourier=8*m*sum(direct_angles(w)),
        band_fourier=4*m*sum(sum(direct_angles(v)) for v in caps),
        chunk_actions=4*m*action(w), band_actions=4*m*sum(map(action, caps)),
        unsorts=2*action(n),
        digits=8*m*digit_angles(w)+4*m*sum(map(digit_angles, caps)),
        box_per_particle=box, dense_per_particle=dense,
    )


def sweep(n, max_chunks=64):
    """Score each padded layout by its box-walk angle total."""
    if min(_positive(n), _positive(max_chunks)) < 2:
        raise ValueError("no admissible chunk count")
    candidates = (compare(n, m) for m in range(2, min(n, max_chunks)+1))
    return min(candidates, key=lambda row: row.box_total)


if __name__ == "__main__":
    print("Selected angle slots only. Ratios exclude arithmetic and synthesis.")
    print("n    M    w    cells    particles    transfers/direct    "
          "budget/particle    box/particle    box/direct    dense/direct*")
    for size in (100, 1000, 10000, 100000, 1000000, 2000000, 3000000, 10000000):
        row = sweep(size)
        print(size, row.chunks, row.width, row.cells, row.particles,
              f"{row.transfers/row.direct:.3f}",
              f"{row.available_per_particle:.2f}", row.box_per_particle,
              f"{row.box_total/row.direct:.3f}", f"{row.dense_total/row.direct:.3f}")
    print("* Same layout, hypothetical dense column oracle. Table costs excluded.")
