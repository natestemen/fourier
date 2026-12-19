# Finite grid costs with projected children and comparison coins

19 December 2026. **A sub-10,000 advantage depends on the direct
compiler.** The [counter](../../../experiments/seed_walk_cost.py)
replaces the two largest terms of the [packed grid](packed-table-cost.md)
and tightens its boundary and routing charges. At channel error
$10^{-6}$, the first sampled advantage against the previous normalized
CORDIC direct circuit moves from 125,000 to 6,000 with standard
Toffolis and from 175,000 to 7,500 with phase cancellation. The new
constant lookup works on direct induction too. Giving both sides
that option moves the first sampled advantage to **22,500** in both
columns. No tested size through 10,000 separates in favor of the grid
under that stronger comparison.

These are analytical budgets for specified finite implementations on
an all-to-all gate model. Both accept one-line input and return tableau
row words and an endpoint partition. There is one grid with direct or
promised-index children. No measurement, QRAM or data-dependent
stopping is assumed. Several controls have construction estimates.
The complete circuits have yet to be emitted or formally verified.
The results give neither an exact crossover nor a hardware estimate
nor a comparison for the [full recursion](../routing/slab-free.md).

## 1. Fixed comparison and stronger competitor

For each $n$ price the direct circuit's generator rotations alone
as $D_-$, and its complete ceiling as $D_+$. Minimize the grid
ceiling $G_+$ over the sampled layouts. The displayed ratios are
$G_+/D_-$. A ratio below one gives separation for these compilers
even if all direct costs beyond generator rotations were free.
A ratio above one leaves the direction unresolved. In particular,
comparing two ceilings by itself cannot establish which circuit
uses fewer gates.

The first two columns keep the [normalized CORDIC](normalized-angles.md)
on all Young generators. The last two allow the
[public axial table](gap-logs.md#4-the-same-read-makes-direct-induction-cheaper)
where cheaper, independently at each capacity. This option applies
to the direct competitor, all direct and projected children, and
grid actions. The direct comparator uses its full public cap
throughout. All columns count one elementary gate per Clifford
or $T^{\pm1}$ in the previous convention. Phase cancellation uses
nine instead of fifteen gates for CCX only inside Boolean tapes
followed by the physical adjoint after read-only use. This includes
the new read-only coin predicates, with the restrictions in the
[walk audit](uniform-particle.md#4-price-audit).

| $n$ | CORDIC standard | CORDIC phase cancellation | Lookup standard | Lookup phase cancellation |
| ---: | ---: | ---: | ---: | ---: |
| 1,000 | 2.071 | 2.376 | 28.384 | 30.697 |
| 4,000 | 1.115 | 1.255 | 5.918 | 5.976 |
| 5,500 | 1.012 | 1.126 | 4.158 | 4.215 |
| 6,000 | **0.992** | 1.094 | 3.772 | 3.804 |
| 7,000 | 0.929 | 1.024 | 3.151 | 3.111 |
| 7,500 | 0.879 | **0.969** | 2.868 | 2.805 |
| 8,191 | 0.862 | 0.949 | 2.641 | 2.547 |
| 8,500 | 0.937 | 1.042 | 2.820 | 2.739 |
| 9,999 | 0.856 | 0.952 | 2.312 | 2.234 |
| 10,000 | 0.857 | 0.953 | 2.312 | 2.234 |
| 15,000 | 0.756 | 0.840 | 1.475 | 1.390 |
| 20,000 | 0.710 | 0.774 | 1.105 | 1.047 |
| 22,500 | 0.673 | 0.731 | **0.970** | **0.915** |
| 25,000 | 0.653 | 0.711 | 0.869 | 0.819 |
| 30,000 | 0.609 | 0.665 | 0.709 | 0.669 |

At $n=6{,}000$ the standard CORDIC margin is only 0.77%.
Power-of-two widths and the discrete clock cause reversals. For
instance phase cancellation gives a separation at 8,191 and loses
it at 8,500. The [full data](../../../data/seed_walk_cost.csv)
include the three gate counts and the contribution from each part.

At $n=9{,}999$ the effect of changing the compiler is particularly
visible. All values below are in $10^{15}$ elementary gates.

| Standard compiler | Chunks, block, moves | $G_+$ | $D_-$ | $D_+$ |
| --- | --- | ---: | ---: | ---: |
| Normalized CORDIC | 11, 16, 6 | 7.863 | 9.187 | 10.650 |
| Also allow axial tables | 5, 17, 6 | 4.752 | 2.055 | 3.104 |

In the lookup layout, the star tables contribute 1.005, the walks
0.679 and the children 1.171. Even removing all particle gates in
that layout leaves a grid estimate above the direct ceiling. An
improvement to several components or a different schedule would
be needed to certify an advantage at this size.

## 2. Isolating the changes

Hold the old $n=10{,}000$ standard layout fixed at five chunks,
eight particle slots and eight forward moves. Keep CORDIC generators.
The packed clock still has 298,242 entries and 688,222 ticks. The
new walk needs 60 fractional bits in place of the rounded 64.
Counts below are in $10^{15}$ gates.

| Contribution | Previous | Revised |
| --- | ---: | ---: |
| Fourier children | 11.106 | 7.572 |
| Particle rotations and logic | 18.490 | 0.474 |
| Star tables, including adjoints | 2.978 | 1.491 |
| Boundaries | 3.662 | 0.643 |
| Routing and controller | 1.307 | 0.908 |
| Actions, transfers, signed steps, geometry and gradient | 0.916 | 0.865 |
| **Total** | **38.459** | **11.954** |

The old layout by itself still does not give a separation. Searching
the revised prices gives eleven chunks, sixteen particle slots and
six moves, with total 7.871 against 9.189 in direct rotations alone.
Keeping the older boundary allowance in this new layout would put
the grid at 12.616. Boundary accounting, the new kernels and the
layout choice all matter.

* **Children.** In an extraction with a known right seed, project
  the inverse transversal onto its prescribed last box. The number
  of amplification waves depends on a hook dimension ratio.
  A public calendar based on all possible boxes handles coherent
  shapes. The [projected child proof](packed-children.md) obtains
  $\widetilde O(v^{9/4})$ gates at child width $v$ for this
  promise. The $4m$ full-width calls with unrestricted right
  indices still use the original direct algorithm. Each known
  call can also use that fallback when cheaper.
* **Particles.** The [uniform-rank proposal](uniform-particle.md)
  replaces computed rotations with dyadic intervals, comparison
  coins and a uniform launch on the opposite side. At $K=141,d=15$
  and $b=60$ it takes 86,119,656 standard gates per particle.
  At the old $b=64$ it takes 88,719,728, still about 38 times
  cheaper than the earlier eight-slot walk. The
  [common-interval alternative](local-particle.md) needs fewer
  signal bits and has a literal launch emitter. Take the cheaper
  complete tick at public widths. Both options use the same
  [logarithms of squared residues](gap-logs.md). The dyadic
  proposal wins the recorded layouts.
* **Other gates.** Keep the previous extraction counts and shrinking
  signed interval tables. The public lookup rule changes generator
  cost, preserving the sign and transversal controls. The star
  table is computed and erased once per tick, even across a split
  cell. The column called mass_bits is the maximum table allocation
  across star and signed uses. It excludes other components. For
  example at $10{,}000$ the new standard CORDIC layout still needs
  about 51 million table qubits, plus all other work. No total
  peak is claimed.

## 3. Revised finite control allowances

Write $s=\operatorname{bitlength}(n)+2$, $C$ for the sum of the
two region entry bounds, $I$ for their maximum and $T$ for the
total tick bound. Use the same [immutable clock](packed-pulses.md).
All charges in this section are constructive allowances with
explicit sizes, not gate-by-gate checks.

### Routing and clock decoding

In the [frontier prices](stream-frontier.md) write $G(a)$ for a
gather and return over $a$ seed positions. Replace twice the cell
price by one cell price plus $2G(n)$. Entry and exit have separate
pairs of gathers but together still perform just one turn's
symmetric differences. Within a tick the step back always addresses
V and each forward move addresses H. Use $G(n)$ for these moves.
Keep $G(2n)$ for the $8n$ prefix and suffix moves, and the previous
two boundary operations per public run. Inactive requests have
length zero. The reported cost still allows the full move count
on every tick.

Use the previous $20000sn^2$ directory budget. Per tick allow
$$
 (1700+120B)sn+70I+10000s^2
$$
for $B\le16$ forward moves. Here are explicit refinements to
the [earlier scan](packed-table-cost.md#3-workspace-and-control-charges).

* In each of at most $n$ V records compare the public tick with
  two $2s$-bit endpoints and copy at most $14s$ selected fields
  and indicators. At $24$ gates per comparison bit and 15 per
  conditional XOR bit, $700s$ covers computation and reversal.
* Scan at most $n$ H records. Use two range tests on $s$ bits,
  a comparison, a minimum select, a live mask, a $2s$-bit prefix
  addition and two $2s$-bit elapsed-time comparisons. Select the
  $2s$-bit cursor, duration, index and two address fields in
  $6s$ bits. Store fresh prefix history until reversal. At
  $24s+1$ per word addition, $18s$ per select and $15s$ per
  conditional XOR, $1000s$ covers both directions with predicates.
* For each forward rank scan H records by one equality to a public
  index, one enable and a two-word conditional copy, with reversal.
  This costs at most $2(20s+15+30s)\le120s$ for $s\ge4$.
  Keep the $10000s^2$ budget for scalar and slice arithmetic.
* Gather the selected pending bit by a controlled swap tree with
  fewer than $2I$ leaves. The two passes require at most
  $2\cdot17(2I-1)$ gates. A 17-gate controlled swap takes the
  bit only on entry, all within $70I$.

### Boundary descriptions

In the [old boundary budget](shared-table-cost.md#3-two-boundary-conversions-per-region)
write $R$ for runs across both regions, $L$ for twice the sum
of run caps and $H_2$ for their sum of squares. Keep the 512
sort-and-scan passes but operate on **occupied** positions, with
capacity the next power of two above or equal to $8n$. The two
position arrays have at most $2n$ live records. Generating run
addresses needs at most $3m\lceil n/m\rceil\le6n$ run descriptors.
After that join, retain only nonempty descriptors, at most $2n$.
A matching has at most $n$ pairs. Endpoint and ordinal joins then
fit even with two copies of the pair list and two additional
$n$-slot lists. The descriptions are unchanged, with separate
adapters for the two padded arrays.

Charge $1000sn(L+C)$ for those adapters. For each public run slot
scan the $n$ positions on its axis for the run and local ordinal.
Use comparisons on at most $3s$ bits and masked transfers of at
most four $s$-bit words. The inverse uses the same identifiers.
For the hit array, form prefix counts of the set bits, giving
each match a unique rank among at most $n$ nonempty matches.
Gather the corresponding $2s$-bit cell ordinals into those $n$
records. In the other direction use equality of ordinals to
scatter each match bit to the public slots. All rank histories
are reversed before changing the matching. A comparison, live
test and four-word transfer cost under $150s$ per visited pair
in one direction. Four such operations allow both descriptions
and their erasures. The remaining $400s$ covers prefix counts
and indices, including the vacant slots. $L$ already counts
both run boundaries, and hits occur only at region inputs.

For strip conversion use
$$
 100000s(LK+H_2+LK/2)+10000sRK(1+\operatorname{bitlength}K).
$$
Retain the original $LK$ and $H_2$ terms for traversal, deletion
and placements. The two vertex toggle lists are sorted. Merge
them with the [odd-even network](adjacent-launch-cost.md) at
padded side length $a<4K$, requiring $1+a\log_2 a$ comparisons.
A comparison with record swap costs at most $39(d+2)$ plus
constant role bits. Keep the original 16 forward word operations
at $100s$ for each of the at most $4K$ raw live or padded toggle
positions in the two original lists, for parity, neighbors,
transposition and prefix lengths. Extra network padding can
be discarded at the end of the merge by the public list sizes,
since all live records sort before padding. These operations,
their reversal, and both boundaries fit the last term.
A strip of public length $h$ has at most $2\min(h,K)$ endpoints.
Use the old eight-operation scans over at most $4K$ records
per endpoint to find the sites and at most $4K$ overlaps per
interval to find its row. The two boundaries and reversals take
at most $384$ forward-price units of $100s$ per $hK$. Summing over
$h$ fits the $100000s LK/2$ allowance.

## 4. Precision and reproducibility

Keep the [prior allocation](shared-table-cost.md#2-assembly-and-precision)
for the children, using the projected wave error on the promised
subspaces. At $\xi=\epsilon/(8C)$ choose the larger of the two
walk precisions, including the complete pair of wedges. Increase
$b$ as needed for
$$
 2^{-b}[4L+3(A+U+J)]\le\epsilon/8
$$
with the previous signed branch, digit and generator counts.
These widths need no multiple-of-four rounding. Clocks remain
functions of immutable shapes, and a cell spanning several ticks
still has at most $K$ live walks. With the shared certified gradient
the previous clean error bound $7\epsilon/16$ remains sufficient.
The inverse uses physical adjoints on the ideal images. Switching
to public axial angles evaluates the identical rounded words.

Search $2\le m\le\min(32,n)$, block sizes from one through
$\min(K,40,2\lfloor\sqrt{\lceil n/m\rceil}\rfloor)$ and
$B\in\{2,4,6,8,12,16\}$. These limits define a finite search.
Run the following from the repository root. The CSV mode prices
all four settings. Certified gradient words may vary by a few gates.

~~~sh
python -m experiments.seed_walk_cost --details 9999
python -m experiments.seed_walk_cost --tables --relative --details 22500
python -m experiments.seed_walk_cost --csv 1000 2500 4000 5000 5500 6000 6500 7000 7500 8000 8191 8192 8500 9000 9500 9999 10000 12500 15000 20000 22500 25000 30000 > data/seed_walk_cost.csv
~~~

The [composition tests](../../../tests/test_seed_walk_cost.py)
check the precision inequalities, fixed-layout changes, both
competitors, the recorded sums and the sampled separations.
Independent review of the large control networks, full workspace
accounting and end-to-end synthesis remain open.
