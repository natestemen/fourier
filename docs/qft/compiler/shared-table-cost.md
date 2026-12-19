# A finite Clifford+T comparison for one grid

The later [packed comparison](packed-table-cost.md) replaces the
static frontier, changes the mass computation and gives both
compilers cheaper rotations. The estimates below preserve the
earlier circuits for comparison.

18 December 2026. **Research estimate with explicit gate templates.**
For the specified circuits at channel error $10^{-6}$, the first
sample with a separated advantage for the grid is $n=1{,}250{,}000$.
At $n=250{,}000$ the comparison goes the other way. The earlier
[angle comparison](../routing/slab-free.md#7-finite-sizes) by itself
predicted a saving there. The difference comes from charging the
work of making and reading the tables and from a cheaper direct
rotation circuit.

The [counter](../../../experiments/shared_table_cost.py) combines
literal gate counts with constructive ceilings. Several control
budgets below are deliberately loose and require review. No complete
large circuit has been emitted. This is a comparison of a **single
static grid with direct children** against one implementation of the
direct $5/2$ algorithm. The finite table builder is quadratic in the
mode capacity. The static frontier, fixed scans and direct children
also have different asymptotics from the recursive
[three-halves schedule](../routing/slab-free.md). The comparison
cannot locate a crossover for that full recursion.

## 1. What separates the two circuits

Use the same one-line input and two row words plus partition output,
unrestricted connectivity and one gate per elementary Clifford or
$T^{\pm1}$. Fix the compiler before the comparison. In the standard
column every Toffoli costs 15 gates. In the second column use the
[nine-gate word](direct-clifford-cost.md#one-shared-phase-gradient)
only for read-only CORDIC calculations on **both** algorithms and
the [shared residue tables](normalized-masses.md) on the grid.
The actual adjoints cancel the basis-dependent phases. The kickback
adder, other arithmetic and all remaining ceilings stay at full
price. Both compilers fold the constant numerator one in every
Young generator. Neither cancels gates across kernel boundaries.

For each $n$ search $2\le m\le\min(n,64)$. Write $G_+$ for the
smallest grid upper bound, $D_-$ for the literal generator rotation
subtotal of the direct circuit, and $D_+$ for its full ceiling.
$G_-$ is the smallest literal grid subtotal over the same layouts.
It includes all direct-child generator rotations, action generator
rotations, all mass tables with erasure, signed-branch rotations and
the computed rank and flag rotations. It omits other positive costs.
A ratio $G_+/D_-<1$ separates the circuits in favor of the grid.
Conversely $G_-/D_+>1$ rules out a win for **any tested split** in
that compiler. Otherwise the intervals overlap. Neither subtotal is
an algorithm-independent lower bound.

| $n$ | Best $m$, standard | $G_+/D_-$ | $G_-/D_+$ | Best $m$, phase cancellation | $G_+/D_-$ | $G_-/D_+$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 2 | 174.957 | 80.402 | 2 | 198.133 | 74.776 |
| 1,000 | 2 | 41.581 | 24.452 | 2 | 45.549 | 23.020 |
| 10,000 | 3 | 11.633 | 7.576 | 3 | 12.493 | 7.148 |
| 100,000 | 7 | 3.170 | 2.242 | 7 | 3.299 | 2.082 |
| 250,000 | 8 | 1.935 | 1.401 | 8 | 1.992 | 1.295 |
| 500,000 | 9 | 1.405 | 1.063 | 9 | 1.423 | 0.978 |
| 750,000 | 12 | 1.243 | 0.926 | 12 | 1.252 | 0.841 |
| 1,000,000 | 11 | 1.062 | 0.809 | 11 | 1.066 | 0.737 |
| 1,250,000 | 12 | **0.969** | 0.740 | 13 | **0.964** | 0.669 |
| 1,500,000 | 12 | **0.883** | 0.685 | 12 | **0.879** | 0.623 |
| 3,000,000 | 12 | **0.708** | 0.555 | 14 | **0.699** | 0.503 |

The best $m$ minimizes the upper bound. Width rounding, power-of-two
padding and the discrete split make interpolation unreliable. In
particular the table gives no smallest winning $n$.

### Example with exact Toffolis

At $n=1{,}250{,}000$, $m=12$ gives 674,724,816 cells and
49,616,279,424 padded one-particle walks. The exterior uses
$K=1581,d=22,b=80$, and each direct child uses $p=84$.
Here are the grid charges, rounded for display.

| Contribution | Elementary gates |
| --- | ---: |
| Shared masses, moments and adjoints | $1.111\times10^{21}$ |
| Direct children | $8.020\times10^{20}$ |
| Walk rotations, including public descriptors | $5.094\times10^{20}$ |
| Walk logic including coherent reads and reflections | $2.688\times10^{20}$ |
| Signed deletion tables and trees | $7.450\times10^{19}$ |
| Boundary conversions | $4.955\times10^{19}$ |
| Action generators and transfer wiring | $7.318\times10^{18}$ |
| Open-cell geometry and wedges | $6.425\times10^{17}$ |
| Auxiliary and placement digit rotations with controls | $1.312\times10^{13}$ |
| One gradient preparation and its adjoint | 35,774 |

The sum before rounding in one run was **2,823,105,828,741,475,391,518**.
The [direct generator rotations](direct-clifford-cost.md) alone use
**2,914,022,362,248,169,887,952**. The direct upper bound is
$3.256\times10^{21}$. With phase cancellation the grid takes
at most $2.101\times10^{21}$ against a direct rotation subtotal of
$2.179\times10^{21}$. Different certified gradient words can change
the last few gates between runs. The displayed ratios use only
the precision justified by these comparisons. The margins are
sensitive to changes of
compiler. Even the direct constant-numerator simplification matters.

This example is **not hardware practical**. The static representation
keeps 3,749,881 vertices per region of $2K(d+1)$ bits each, or
272,713,845,606 logical qubits. The [literal table](normalized-masses.md)
alone adds 47,741,666,429 output and scratch wires during a cell.
Other scratch, including sorting histories, costs more. There is no
full peak workspace estimate here. Reusing the table from cell to
cell is already assumed.

## 2. Assembly and precision

Let $w=\lceil n/m\rceil$ and use the two ragged regions and ranks
$a_j$ of the [finite schedule](../routing/slab-free.md#7-finite-sizes).
Each rank includes an empty default. Define the multiset
$V=(w,w,a_1,\ldots)$ with multiplicity $4m$ on each entry.
There are $4m$ width-$w$ Young actions, $4m$ actions per rank, and
two width-$n$ unsorts, each with $\binom v2$ generators.
The initial regular actions only relabel. Use the following components.

* [Direct children and phase gradient](direct-clifford-cost.md).
  Charge a direct core at each entry of $V$. The extracted group
  element is already in rank digits. The counter even reserves the
  one-line conversion allowance. The [extraction wiring](extraction-cost.md)
  includes separate rank conversions for group actions. Price each
  action generator with the same unit-numerator rotation, coordinate
  logic and sign as a direct generator.
* [Open-cell coordinates and wedges](open-cell-cost.md). Keep one
  toggle list for every vertex, a separate wire for every admissible
  pending bit and all blank slots. Each crossing uses three vertices
  at public positions. Use the [cell histogram](../../../experiments/shared_lookup_cost.py)
  for its particle capacity. Supply $K$ first-list slots and $K-1$
  finite second-list slots. The star uses the next active rank.
  A missing last coordinate has a zero default and a prefix read
  beyond the end repeats the terminal sum.
* [Adjacent launch](adjacent-boxes.md) and
  [Boolean launch cost](adjacent-launch-cost.md). Build one star
  table per padded cell. Keep the geometry and table fixed across
  the walk, then erase. Charge all computed rotations on distinct
  $2b+6$ bit argument wires, including $4(2b+6)$ CNOTs per argument
  **pair** for copies and their erasure, and all public descriptor
  kickbacks. The launch charge includes every read and reversal.
  Wedge, descriptor and auxiliary digit trees can use a public
  partial split angle at each depth. All complete prefixes at that
  depth use the balanced angle.
* Apply the signed and placement conversions in §3. For each public
  digit of range $j$ charge $\lceil\log_2 j\rceil$ kicks. Each gets
  $500s+4(b+1)$ extra gates for comparisons, enable, word selection
  and reversal at $s=\operatorname{bitlength}(n)+2$. At most two
  prefix comparisons to public constants and a constant number
  of additional flags are needed. The same charge covers digit
  preparation in every extraction and its inverse.

For channel error $\epsilon$ assign each exterior call clean error
$\xi=\epsilon/(8C)$ where $C$ is the public cell count. Take its
[sufficient precision](adjacent-boxes.md#4-a-common-precision-budget).
Let $L,A,U,J$ count signed deletion steps, signed internal tree nodes,
uniform digit splits outside cells, and external action generators.
Increase the exterior precision $b$ to at least
$$
 \left\lceil\log_2\!\big(8[4L+3(A+U+J)]/\epsilon\big)\right\rceil
$$
and round up to a multiple of four. The extra costs are at most
$4\cdot 2^{-b}$ per signed state from mass errors, and at most
$3\cdot 2^{-b}$ per rotation, including argument shortening. These
terms sum to at most $\epsilon/8$. Use the public angle approximation
and rounding of the direct counter for known splits.

Use the direct precision rule at $\max(2,w)$ with column tolerance
$$
  \eta=\frac{\epsilon}{8\sum_{v\in V}v(4\lceil\sqrt v\rceil+1)} .
$$
Round the child rotation precision $p$ up to a multiple of four,
fractional weight bits up to a multiple of eight and the resulting
mass width up to a multiple of sixteen. Monotonicity covers all
smaller capacities. The total amplified child error is at most
$\epsilon/8$. The same clean error holds for the actual adjoint
on the ideal image by unitarity. Telescope on the ideal successive
cuts, allowing arbitrary reference systems.

Share a single certified gradient of $\max(b,p)+2$ bits, using the
**most significant** subregister for a shorter addition. The ideal
gradient factors as a product and is returned exactly. Preparation
and its physical adjoint together cost at most $\epsilon/16$ in
clean norm. This replaces the per-rotation synthesis budget of the
exterior note. Total clean error is at most $7\epsilon/16$, hence
channel error is at most $7\epsilon/8$. No finite precision is
inferred from the numerical launch tests.

## 3. Two boundary conversions per region

The [signed-placement identity](../routing/slab-free.md#2-one-switch-in-the-full-grid)
allows one compression and expansion for each region. The following
is a generous fixed network allowance to make those charges explicit.

### Ordinary positions and pending hits

Aggregate over both axes and both regions. For a band starting at
$r=2^j$ include one H run for each $r\le i<2r$ up to $w$ with
cap $\lfloor w/i\rfloor$ and one V run per possible column $l$
with cap $\min(r,\lfloor w/l\rfloor-r+1)$ when positive. Let
$R$ be the number of runs, $H$ the sum of caps and $H_2$ the sum
of their squares, including all copies. The two orientations have
equal total capacity by counting the same boxes. In the notation
of §2, $L=2H$. Use the next power of two $M\ge C+2H+4n$ and
$\ell=\log_2 M$. Reserve
$$
 512\left(1600s\,M\ell(\ell+1)/4+4000sM\right)
$$
gates for the position maps. A pass permits a bitonic sort and its
reversal on records up to $16s$ bits plus one scan. A comparator
can retain its decision, using at most 22 gates per key bit and
17 per swapped bit as in the [read counter](adjacent-launch-cost.md).
Both directions fit $1600s$. The scan permits twenty forward
word operations per record at $100s$ each, including copies and
conditional prefix propagation, and their reversal. Keep histories
only through Boolean use. A routing pass can sort copies carrying
payloads, propagate one field, undo the record permutation on the
answers and reverse. Charge two passes if undoing the permutation
separately. Keys can use axis, chunk, band, run and offset, or a
pair of run IDs, plus a type and tie breaker. Across one axis there
are at most $3mw\le6n$ run slots. A run name fits $2s$ bits.
Use a tuple of public run names for cell IDs, so no multiplication
to flatten their addresses is needed.

Here is one allocation of the passes. For each of four boundaries
allow a forward description and its inverse. Each computes a fresh
description, copies and reverses work. A basis change uses the
inverse description to clear the old representation. Each direction
has 64 passes. The following eight groups can each use eight, i.e.
up to four sorted joins or sorts with segmented scans.

1. Derive run lengths from seed rows or column heights by grouping
   seed boxes by band, sign and row or column. Scan lengths to get
   each slot's live bit and physical position in grouped order.
2. Join physical position to padded run slot in each direction.
   Carry partner and box fields. For matches, join the partner's
   position to its run and slot as well.
3. Split off the exterior matching by the two band indices.
   Mark both sets of holes. Compact nonholes and compute old counts
   by segmented sums within each run.
4. Join the remaining matches to the allowed run-pair slots on
   their two IDs. Each occupied slot has exactly one match.
   Prefix sums in partner consumption order on each axis give the
   local hit ordinal. For decoding, route the two selected endpoint
   positions back to each occupied pair by the same orders.
5. For each available position record either its increasing old
   rank or its hit ordinal offset by the old count. Gather the old
   absolute boxes in order. The inverse scatters these boxes and
   the matched endpoints from their canonical ranks.
6. Align those ranks with compacted physical positions. Convert
   the injection to insertion digits and remove the sign by local
   scans as described below. The inverse uses the same ranks to
   restore sign, positions and partner names.
7. Reinsert the holes, copy the free positions of the exterior
   matching and assemble reciprocal partner fields. Use the
   immutable exterior assignment to erase the hole maps.
8. Scatter in grouped physical order or to the canonical block
   slots, with unused records zero. Uncompute all auxiliary joins
   before changing any of their inputs.

On an incoming edge, the ordinary basis description first becomes
exterior matching, hit bits, old words and placement digits. The
first $a$ canonical positions (the old ones) have digits $1,\ldots,a$.
The others are independent uniform ranks up to their public index,
enabled through the live nonhole length. Unprepare that suffix.
The values $a$ are recovered from nonhole counts and incident hit
bits. No copy of $a$, a placement or a matching-dependent permutation
survives the first crossing. Outgoing nonhole positions are all old,
so the inverse mapping there has no nontrivial placement. At the cut
the matching is again in the ordinary representation before reseeding.

### Signed paths and vertices

Use the [toggle representation](open-cell-cost.md#1-fixed-layout-and-coordinates)
and the [strip reference](../../../experiments/strip_frontier.py).
A box at row $i$, column $j$ toggles occupancy at $q-1,q$ where
$q=n+j-i$. Thus only change sites $q-2,q$ toggle, dropping a
negative site. This rule works for adding and deleting. Starting at
the empty endpoint, walk the ordinary old words in frontier order,
using their reverse for descending strips, to write the vertices.
Copy only the endpoints of runs and reverse the intermediate
history. At expansion the recovered words erase the vertices the
same way.

To form a signed interval list from two vertices, use conjugate
shapes for a vertical strip. Transposition complements and reflects
the $2n$ occupancy bits, since the boundary path exchanges steps
and reverses order. Reflect the internal toggles about $2n-2$
and recompute the high toggle by the complement of the original
low occupancy. In horizontal coordinates each moved bead goes from
$a$ to $b>a$. Interlacing makes the move intervals disjoint with
strictly separated endpoints. The symmetric difference of the
two occupations therefore gives exactly their endpoints. Merge
the toggle lists by parity, expanding consecutive site ranges to
at most $2\min(h,K)$ occupied differences for run cap $h$. Pair
consecutive increasing sites. The bead's row is one plus the
number of lower-shape beads strictly above $a$, computed by
summing overlaps with the lower shape's occupied ranges. The
selected last column is $b-n+\mathrm{row}$. Undo transposition for
the physical output.

For each of $h$ deletion steps use one complete square table of
capacity $c=\min(h,K)$ on the current endpoint pairs. Write disabled
outputs as zero. The [signed deletion rule](../induction/local-circuits.md#elementary-signed-run-conversion)
uses the first list of residues. Their normalized square-root
amplitudes incur at most $4\cdot2^{-b}$ error from the relative
table bound. Use $2^{\lceil\log_2 c\rceil}-1$ controlled branch
angles at all internal nodes, subtracting prefix totals. For first
prefix width $u=b+4d+\operatorname{bitlength}(K)+1$ each node
gets its computed rotation plus $500u(1+\operatorname{bitlength}u)$
gates. This covers two subtractions, prefix and live tests,
[common argument shortening](adjacent-launch-cost.md#1-arithmetic-templates),
copies and erasure. Reverse all mass and angle arithmetic before
updating the interval list. Use the original physical contents to
compute the deletion sign. Keep each interval's row as it shortens.
Inserting the selected box at its row reconstructs the prior list,
including a removed singleton. The exhausted working list is zero.
Run this preparation backwards to erase the old words at compression.

Reserve another
$$
  100000s\left(RK^2+LK+H_2\right)
$$
for these exact changes of description. For clarity, all three
terms can be implemented with pair scans. Budget 500 forward
single-word operations at $100s$ and their inverses per charged
pair. In the $K^2$ term, each endpoint has at most $2K$ toggles.
Here is a more detailed allowance per run per boundary, in units
of $100s$ forward gates.

| Task | Pairs or records | Units per pair or record |
| --- | ---: | ---: |
| Rank the two toggle lists together, breaking ties by public index | $16K^2$ | 3 |
| Scatter by rank, including the live bit | $16K^2$ | 2 |
| Neighbor comparisons, group parity, prefix lengths, transposition | $4K$ | 16 |
| Locate a requested endpoint rank and compute its site | $8K^2$ | 8 |
| Accumulate overlaps with lower-shape bead ranges for the row | $4K^2$ | 8 |

The total is at most $240K^2$ units per boundary. For ranking,
a comparison on site and live bit, a tie test and an increment
suffice. The scatter uses one equality and a conditional XOR.
In sorted order accumulate parity after grouping equal sites.
At each record the interval down to the next record contributes
its length or zero according to that parity. Duplicates therefore
need no compaction. For each output rank, scan all intervals to
find the two enclosing prefix sums, subtract to get the site offset
and conditionally copy the resulting site. A separate scan sums
clipped lengths above that site. Use a terminal sentinel at $-1$. These steps fit the two eight-unit allowances by two
comparisons, two differences, a sum and up to three selects each.
The per-run budget covers both boundaries, output copying and
reversal. In the $LK$ term, each box needs two toggle insertions
or deletions by linear scans, plus selection, sign, removal and
inverse insertion on at most $K$ strip intervals. Keep row and
both endpoints. Each update uses flag comparisons, prefix counts
and a single-position shift, with at most twenty word operations
per visited record per scan. In the $H_2$ term, rank each slot
against the earlier canonical slots, accumulating inversion parity
for negative runs. The inverse inserts one slot at a time by
comparison and increments. These are the same quadratic scans
as [rank conversion](extraction-cost.md#fixed-point-padding-and-rank-conversion).
The allowance covers computing and clearing both directions.

## 4. Reproduction and limits

The [recorded sweep](../../../data/shared_table_cost.csv) includes
the per-component counts and precision for the winning upper bound
in each row. Its last column minimizes the grid subtotal separately.
Run the two sweeps from the repository root. The details flag shows
individual contributions.

~~~sh
python -m experiments.shared_table_cost 100 1000 10000 100000 250000 500000 750000 1000000 1250000 1500000 3000000
python -m experiments.shared_table_cost --relative --details 1000000 1250000 1500000 3000000
~~~

The [budget tests](../../../tests/test_shared_table_cost.py) check
the public capacities, direct-column tolerances, the earlier angle
ledger and independent optimization of the two bounds. The
[strip checks](../../../tests/test_strip_frontier.py) enumerate
horizontal and vertical strips through nine boxes. The
[staircase tests](../../../tests/test_staircase_compression.py)
check the signed placements against full singleton crossings in
small instances. These checks do not synthesize the global sort
schedule, all tableau logic or a complete grid. In particular the
control allowances in §3 are construction estimates, not formal
verification. The two finite variants and their counts are outside
the Lean proof. Reducing the live tape and validating the full
layout in a gate emitter remain open.
