# Clifford+T prices with a packed clock and smaller mass tables

The [later comparison](seed-walk-cost.md) retains this clock and
changes the child and walk circuits. It also gives the direct
competitor an optional table of precomputed Young angles.

18 December 2026. **Research estimate for one grid with direct
children.** At channel error $10^{-6}$ the first sampled separation
with standard gates is at $n=125{,}000$, down from $1{,}250{,}000$
in the [static comparison](shared-table-cost.md). The fast table
there takes an estimated 1.73 billion logical qubits. At
$n=250{,}000$ a streamed table taking 4.60 million qubits also
gives a separation, under both Toffoli conventions. The full
calculation is far beyond practical hardware. Even the latter
circuit has a proposed standard ceiling of $3.30\times10^{19}$
elementary gates.

The [counter](../../../experiments/packed_table_cost.py) combines
emitted gate templates and analytical budgets for uncompiled
controls. The results are conditional on those budgets. There is no
complete gate trace or full workspace bound for either large grid.
These finite scans and direct children differ from the
[recursive three-halves construction](../routing/slab-free.md).
The samples do not locate a crossover for that recursion.

## 1. Results and interpretation

Use the same one-line input, output, arbitrary connectivity and
elementary Clifford and $T^{\pm1}$ counts as in the static comparison.
All circuits now get [base-four root normalization](normalized-angles.md)
when cheaper, including the direct competitor. The standard compiler
charges 15 gates per Toffoli. The phase-cancellation variant uses
nine only for read-only angle arithmetic on **both** sides and
mass table computations followed by their physical adjoints. Other
work keeps its standard price. Reduced Toffoli cost helps direct
induction relatively more in these samples.

Each entry is a grid ceiling divided by the literal direct
generator rotation subtotal $G_+/D_-$. Below one the estimates
separate. Above one the comparison needs a second test. The three
columns per compiler use these table policies.

* **Fast** takes the cheaper of a [retained product](stream-masses.md)
  and [core convolution with sparse tails](fast-log-masses.md).
* **Compact** takes the cheaper of a streamed product and an
  [in-place convolution](compact-log-masses.md) with streamed
  final arithmetic.
* **Stream** always uses one [streamed product row](stream-masses.md)
  at a time. Its number of gap operations is still quadratic.

| $n$ | Standard fast | Compact | Stream | Phase cancellation fast | Compact | Stream |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 17.558 | 18.657 | 18.657 | 20.638 | 21.611 | 21.611 |
| 10,000 | 4.185 | 4.549 | 4.549 | 4.739 | 5.058 | 5.058 |
| 50,000 | 1.744 | 1.945 | 2.038 | 1.967 | 2.138 | 2.200 |
| 100,000 | 1.096 | 1.209 | 1.307 | 1.226 | 1.330 | 1.405 |
| 125,000 | **0.926** | 1.024 | 1.140 | 1.038 | 1.123 | 1.217 |
| 150,000 | 0.957 | 1.053 | 1.176 | 1.080 | 1.164 | 1.264 |
| 175,000 | 0.847 | **0.936** | 1.064 | **0.950** | 1.028 | 1.135 |
| 200,000 | 0.791 | 0.889 | 1.031 | 0.888 | **0.971** | 1.091 |
| 250,000 | 0.675 | 0.764 | **0.886** | 0.757 | 0.836 | **0.946** |
| 500,000 | 0.434 | 0.485 | 0.608 | 0.486 | 0.530 | 0.635 |
| 1,250,000 | 0.283 | 0.323 | 0.432 | 0.319 | 0.353 | 0.450 |

The [recorded sweep](../../../data/packed_table_cost.csv) minimizes
the ceiling separately per column over $2\le m\le\min(n,64)$,
$B\in\{4,8,16\}$ and the block sizes in the counter's choices function.
For $h=\lfloor\sqrt{\lceil n/m\rceil}\rfloor$ these include
$\lceil th/40\rceil$ for $3\le t\le24$, powers of two, powers
minus one and integer thirds of powers, clipped to the specified
range. Width and lookup padding cause jumps. No monotonicity or
minimum winning size is assumed.

For the reverse test minimize a grid subtotal $G_-$ independently.
Include only literal rotations from generators in direct children,
action generators, and computed walk rotations at the $q$ slots of
every tick. The fixed templates build the angles even on disabled
slots. There is no cancellation across kernels. Ignore all other
gates, including the entire cost of tables. The result is independent
of table policy. At $n=10{,}000$, $G_-/D_+$ is 1.290 standard
and 1.224 with phase cancellation, where $D_+$ is the full direct
ceiling. This excludes a saving among these layouts even with free
tables. At $100{,}000$ the intervals overlap. Neither subtotal bounds
other QFT implementations.

## 2. Where the saving comes from

At $n=125{,}000$, $m=12$, the static layout pads 53,864,784 cells
and 1,510,501,392 particles. The [packed clock](packed-pulses.md)
allows 8,991,759 cell entries and pays for 15,160,025 complete
ticks of $q=32$ particle slots with $B=8$ forward moves per tick.
This is 485,120,800 particle slots. Each tick rebuilds and erases
its table, including on rewind-only ticks. This distinction matters
when a single exterior degree spans several ticks.

| Standard fast template at $125{,}000$ | Elementary gates |
| --- | ---: |
| Direct children | $1.794\times10^{18}$ |
| Walk rotations | $1.261\times10^{18}$ |
| Walk reads, arithmetic and reflections | $1.217\times10^{18}$ |
| Star mass tables and adjoints | $6.631\times10^{17}$ |
| Boundary conversions | $4.615\times10^{17}$ |
| Clock decoding | $1.898\times10^{17}$ |
| Signed deletion tables and trees | $8.722\times10^{16}$ |
| Frontier routing | $8.439\times10^{16}$ |
| Actions, transfers, geometry, wedges and gradient | $6.378\times10^{16}$ |
| **Grid total** | **$5.822\times10^{18}$** |
| **Direct generator rotations alone** | **$6.289\times10^{18}$** |

Direct children and particle walks together account for 73% of
the ceiling. Even eliminating all star table gates would save only
11.4% here. The walks' coherent reads and arithmetic cost almost
as much as their rotations.

For a comparison at fixed table parameters, set $n=1{,}250{,}000$,
$K=1581,d=22,b=80$. The previous table took 1.646 trillion
gates and 47.74 billion wires. The fast convolution takes 293.24
billion gates and 10.51 billion wires. Compact convolution takes
552.93 billion gates and 172.81 million wires. Streaming products
takes 1.643 trillion gates and 11.49 million wires. The numerical
sweep recalculates the precision for each layout. It also chooses
the cheaper builder separately at each signed capacity.

The convolution works because almost all finite nodes lie in a
short content interval. A public integer logarithm kernel computes
all contributions within that interval at once. The two lists
outside the interval have at most $2n/R+2$ elements in total.
Handling them individually gives $\widetilde O(R+K+Kn/R)$ work,
or $\widetilde O(K^{3/2})$ for a **single full table** with
$K=\Theta(\sqrt n)$ and $R$ near $\sqrt{Kn}$. This exponent is
in the number of modes. It gives no new exponent for the QFT.

## 3. Workspace and control charges

Let $s=\operatorname{bitlength}(n)+2$, $d=\operatorname{bitlength}(2n)$.
Use $C$ for the sum of the two entry bounds, $I$ for the larger one
and $T$ for total ticks. Allocate $I$ pending bits and reuse them
at the cut. The [streaming frontier](stream-frontier.md) needs
$4nd+2K(d+1)$ persistent shape bits, which at $n=1{,}250{,}000$
is 110,072,726 instead of the former 272,713,845,606 in the
12-chunk example. The new schedule uses dynamic, full-axis
addresses. Table space below takes the maximum over all star and
signed uses. The workspace columns exclude the other components.

| Standard layout | $m,q,B$ | Shape bits | Hit bits | Frontier scratch | Table peak | Run directory allowance $16sn$ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 125,000 fast | 12,32,8 | 9,019,000 | 5,994,506 | 1,990,082 | 1,725,830,254 | 38,000,000 |
| 200,000 compact | 13,32,8 | 15,225,280 | 10,390,478 | 4,197,587 | 44,022,199 | 64,000,000 |
| 250,000 stream | 12,64,16 | 19,028,280 | 11,994,140 | 4,214,987 | 4,603,982 | 80,000,000 |

Even the last row reserves about 120 million wires across these
components. The sum is a partial allocation, not a simultaneous
peak estimate. In particular, it excludes boundary sort histories,
decoder work, scalar totals, conversion registers, the particle
launch, saved seeds and direct children. Sorting histories can
dominate. Each finite workspace claim concerns the named component.

For the dynamic prices of the frontier note, reserve
$$
 T[2\,\mathrm{cell}+(B+1)\,\mathrm{move}]
 +8n\,\mathrm{move}+2\,\mathrm{runs}\,\mathrm{boundary}+4(d+1).
$$
Here runs counts padded runs over both regions. Each is accessed
at both boundaries. The factor two on the cell permits separate
entry and exit gathers with no window left routed between ticks.
Use the [open-cell price](open-cell-cost.md) for $K$ particles on
every tick, plus two extra complete geometry computations and
erasures for separate entry, walk and exit ports. Allow $2000sK$
gates per tick to select actual or empty operands and the particle
window. Each neighbor, center or rank list fits $2Ks$ bits. Swapping
ten such lists in and back at 17 gates per bit costs $680sK$.
An offset test per block and swaps for all $K$ rank slots cost
under $100sK$ with their inverses. The balance covers empty codes,
degree clipping, bit selection and control copies. Inactive moves
use the identity rule of the frontier circuit.

The extra control allowance is
$$
 T[(3000+200B)sn+200I+10000s^2]+20000sn^2 .
$$
The following describes a construction budget. These terms have
not been independently verified as a full emitted circuit.

* Compute the [directory](packed-pulses.md#4-decode-a-tick-without-a-history-tape)
  from unchanged run lengths and starts in the padded boundary
  lists. Compact them during the boundary sorting passes. A V-H
  pair uses a band test, a comparison and select of block counts,
  masking and two accumulations. Even $1000s$ per pair covers both
  directions including the later erasure. Reuse arithmetic scratch
  per pair, adding into counters and reversing the temporary work.
  Per-run divisions by public $q,B$ can use restoring subtraction
  in $O(s^2)$ or compare against at most $n$ public multiples and
  count thresholds. The $20000sn^2$ budget also includes the two
  regions, prefix sums, computing the path ordering and the
  initial/final address fetches. For example $8n$ path moves
  scanning up to $2n$ records at $200s$ gates per record take
  $3200sn^2$. The boundary accesses use the already aligned padded
  run addresses.
* On each tick scan V. Two $2s$-bit clock tests and a conditional
  copy of at most $14s$ bits cost under $700s$ per record including
  reversal. Scan H, computing the interval mask and smaller block
  count, updating the prefix duration and selecting the enclosing
  row. Allow $1200s$ per record, including erasure. Forward work
  needs two range tests, a comparison and two selects, an addition,
  two elapsed-time comparisons and conditional XOR of at most
  $6s$ bits. Use the [launch arithmetic prices](adjacent-launch-cost.md).
  Predicates can be cleared locally before advancing a modular
  accumulator. The remaining $1100s$ per record covers live tests
  and ancillary selections.
* Each forward move fetches an additional H start and length by
  equality against its public row indices. An equality, enable and
  conditional XOR on $2s$ bits and their reversal fit $200s$ per
  record. The $10000s^2$ term covers the local offsets, rewind slice
  and hit address, including schoolbook products by $q,B$ and
  preparing the at most 16 rewind indices in the sweep. A binary
  controlled swap tree on fewer than $2I$ leaves routes one hit
  and restores the other locations. Swap out only on first entry.
  At 17 gates per controlled bit swap this fits $200I$.

Use the [original boundary budget](shared-table-cost.md#3-two-boundary-conversions-per-region)
with $C$ packed hit records. Each V line's hit prefix and H
interval are read-only. Join the line and H indices to a matching
pair to form its ordinal. Conversely, for each ordinal use the
preceding nonempty start in a sorted merge to recover its V line,
then compute its H index by offset. Pad after the terminal count.
This fits the two-axis joins for group 4 of the original budget.
Incidence order on each run is unchanged. Empty public runs
remain available for signed conversions. Neither reshuffling
nor decoding uses the hit values as schedule controls.

## 4. Error and reproduction

In a signed run of capacity $h$ and actual old length $a$, prepare
the old labels in the first $a$ slots. Visit $j=h,h-1,\ldots,1$,
masking $j>a$. Before a live deletion at most $\min(j,K)$ intervals
remain. Keep the live intervals in a compact prefix, reversing the
same circuit for compression. Round each $j$ upward to a multiple
of $2^{\max(0,\operatorname{bitlength}(j)-4)}$ and clip to $K$.
This leaves the next power-of-two tree padding unchanged relative
to $\min(j,K)$. A streamed signed table needs only the first list.
Keep the original sign convention for vertical strips after
transposition. Retain the larger static bound on branch counts
for the precision calculation.

Use the [same error allocation](shared-table-cost.md#2-assembly-and-precision)
with $C$ for the cell budget. Each crossing has a single pair of
wedges and at most $K$ enabled walks over all its ticks. Recompute
the same table from the same two neighbors at identical precision.
Reversal is exact for the Boolean table circuit. With an ideal
gradient each inactive slot acts identically, including disabled
reflections, and active rotations have the previous error limits.
Thus splitting a cell gives the same error on ideal inputs even
if a perturbed state has small leakage between ticks. Telescope
on the ideal cuts, taking a direct sum over immutable schedule
controls in each region. Restore the once-only preparation and
erasure error of the shared gradient at the end. The clean bound
is $7\epsilon/16$ and hence the channel bound is $7\epsilon/8$.

Run from the repository root. A certified gradient word may vary
by a few gates. The text output gives $n,m,q,B,G_+,D_-,G_+/D_-$
and $G_-/D_+$.

~~~sh
python -m experiments.packed_table_cost --policy stream --details 250000
python -m experiments.packed_table_cost --relative --policy compact 200000
python -m experiments.packed_table_cost --csv 1000 10000 50000 75000 100000 125000 150000 175000 200000 250000 300000 400000 500000 750000 1000000 1250000 > data/packed_table_cost.csv
~~~

The [price tests](../../../tests/test_packed_table_cost.py) check
deletion capacities, error allocation, literal rotation subtotals,
both compiler options, recorded sums and the 250,000 streamed
example. The [path tests](../../../tests/test_packed_pulses.py)
check timing, incidence order and endpoint layouts against the
original staircase. Full coherent compilation and Lean verification
of the new schedules remain open.
