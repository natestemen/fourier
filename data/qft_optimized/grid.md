# Charging the whole exchange grid

[grid.csv](grid.csv) and [fixed.csv](fixed.csv) use the same program,
[experiments/qft_grid.py](../../experiments/qft_grid.py). Both charge
one-line input, two row words and an endpoint partition. They include
construction allowances for operations without a gate list. A smaller
budget than the unrounded RRZ estimate is evidence about compiler
choices. It does not certify a separation between circuits.

## Price and error conventions

Use the [original finite schedule](../../docs/qft/compiler/seed-walk-cost.md)
with all-to-all logical gates. Set $E=2/875$ so $7E/16=10^{-3}$.
The four budgets are $E/8$ for all Fourier calls, $E/8$ for all
particle walks and wedges, $E/8$ for signed strip launches, uniform
digits and grid generators together, and $E/16$ for gradient preparation
and its inverse. Only ideal enabled calls contribute to telescoping.
Every public slot is charged. All local error claims concern the
clean isometry in operator norm with arbitrary references. Inverse
errors are on the ideal images. No controller measures a shape.

* Use the [signed updates and star tables](../../docs/qft/compiler/table-tradeoff.md)
  with the cheaper signed schedule per public run length. Price the
  entire [fused walk](../../docs/qft/compiler/walk-tradeoff.md) at
  every tick and the entire log table once per tick. The two wedges
  and geometric conversions remain in `geometry_clifford_t`.
* Use the old angle precision. The signed sampler needs at most
  $2^{-b}$ per deletion in place of $4\cdot2^{-b}$. Keep even the
  old tree's unused branch budget in the width selection. Check the
  new walk coefficient directly. For grid actions keep the old
  [normalized public axial words](../../experiments/axial_lookup.py),
  signed controls and kickback. Price a grouped read with measured
  AND erasure, counting even zero CNOT masks. Neither lookup model
  assumes QRAM.
* The remaining elementary gate allowances cover boundary sorts and
  scans, strip and vertex conversion, matching updates, routing,
  extraction and restoration, clock scalars, hit swaps, geometry,
  uniform transfers and generator controls. Their original convention
  charges **15 elementary gates per ordinary CCX**. A controlled
  swap includes such a CCX. For an allowance $A$ in that convention
  we reserve $\lfloor A/15\rfloor$ Toffoli-class gates at most.
  This is conditional on those construction allowances being sufficient.
  Apply this only to the unmodified ordinary-gate accounts. The new
  ANDs and controlled swaps are counted directly. No fit to a fraction
  of the old subtotal enters the estimate.
* `subtotal` sums the ten explicit class budgets through `child_control`.
  `total_class` adds `residual_class`. The certified shared gradient uses
  single-qubit gates and CNOTs. Its class contribution is zero. The
  $T$ and two-qubit budgets include that preparation and its reversal.
  Use the component counts for tables and walks, 7 T per remaining
  exact CCX or Fredkin, 4 per temporary AND, 2 per controlled H, and
  charge all $A$ for each of the two independent residual budgets.
  Controlled H is tracked separately from CCX. For wiring allow 32
  two-qubit gates per charged decoder, placement or adapter bit
  operation, 64 for child arithmetic and its controls, and add public
  read CNOTs and controlled H separately. These are loose engineering
  allowances. A fresh ripple bit uses at most ten CNOTs per direction
  and a temporary AND with up to four entanglers including correction.
  Large table reads have linear-in-table CNOT terms even when their
  AND count is sublinear. A class advantage alone says little about
  their two-qubit cost.

## Clock and boundary changes

See the [old charges](../../docs/qft/compiler/seed-walk-cost.md#3-revised-finite-control-allowances)
and [executable clock](../../experiments/packed_pulses.py).
Let $s=\operatorname{bitlength}(n)+2$, $B$ be the forward move limit,
$C$ the sum of the cell bounds, $L$ twice the sum of run capacities
and $H_2$ the sum of their squares.

**Tick decoder.** The immutable V and H lists allow a read-only
Boolean calculation. A fresh comparison or sum costs one AND per bit
by the carry identity. A select $x\oplus f(x\oplus y)$ or a masked XOR
costs one per output bit. The tape is erased in reverse dependency
order by X-basis measurements with conditional CZ on restored controls.
On a coherent input both corrected outcomes of each erasure have
identical data action, including on an entangled reference.

* For each V record pay $24s$ ANDs. Two endpoint tests use $4s$ and
  the transfer uses at most $14s$. The remainder covers flags.
* For H pay $24s$. Interval membership uses $2s$, minimum and mask
  $3s$, the fresh cursor sum $2s$, the two tick tests $4s$ and
  conditional copies $6s$. The remaining $7s$ covers indicators.
* Each extra rewind record uses $4s$ for an equality, enable and
  two-word transfer. Keep the old $70I+10000s^2$ per tick for the
  mutable hit tree and scalar work, and the full directory allowance.

Retaining this tape through the tick costs $(48+4B)sn$ ANDs.
In the streaming variant process groups of $\lceil\sqrt n\rceil$
records. XOR the selected fields into a packet and save one end
cursor per group so the next group can start. Erase each group's
private work immediately. After use, reconstruct the groups in
reverse order to clear packets and cursor copies, doubling the
charge. H erasure finishes before V erasure. `decoder_records`
gives the group capacity per scan. End cursors, packets and gate
temporaries are extra. `decoder_ands_per_tick` counts operations,
not peak space.

**Boundary transfers.** Keep the $512$ global sort/scan allowance
and the strip allowances except for placement. For the dense and
occupied arrays there are $n(L+C)$ visited pairs. Charge at most
four transfers across construction and erasure. One transfer uses
a read-only equality on at most $3s$ bits, a live test, a masked
XOR of at most $4s$ bits and measured erasure of the equality.
Use $32s$ per pair. Reserve another $256s$ per public slot for
prefix ranks, flags and identifiers independent of the visited
position. In particular hit ranks increment once per slot, and
the $2s$-bit ordinal is paired by rank or scattered by equality.
Rank histories are erased before changing the matching. These
budgets replace $1000sn(L+C)$ in the old elementary-gate account.

**Signed placements.** After compaction the canonical labels give
a permutation of the live positions. Fill its blank tail by fixed
points. For $j$ descending and $i<j$ compute $f=[x_i>x_j]$,
apply $Z$ on $f$ for a negative run, subtract $f$ from $x_i$, and
clear $f$ with $[x'_i\ge x_j]$. This both produces insertion digits
and counts the inversion parity. The first old labels were increasing
so their digits are deterministic. The tail remains fixed throughout
and is cleared. The [emitter](../../experiments/qft_placement.py)
uses at most $6s$ CCXs per pair for two majority comparisons and a
controlled borrow chain, plus $12s$ per word for both padding passes.
Even allowing eight calls per run for the two directions, copying
and reversal, this costs at most $120s H_2$ CCXs, replacing the
old $100000s H_2$ elementary gate allowance. The orientation is
public. Exhaustive basis tests check phase and every restored wire.

The two modified boundary prices, decoder and geometric control
prices are analytical budgets. Only the placement operation has a
full emitted gate list here.

## A capacity-controlled induction child

A child has public capacity $v$ and an unchanged size $a\le v$, which
may be quantum. Use the actual rank digits from extraction. Active
one-based digits are decremented to zero-based ones, and inactive
positions are blank. Fixed tails, when present, are erased against
the size. Output uses the two row words and partition of the
[common interface](induction.md#matching-the-grids-external-registers).
The right contents are stored explicitly. The end shape is cleared
from them before producing the partition. The $a=0,1$ sectors are
deterministic.

Run every level $2\le j\le v$ and enable it on $j\le a$. Use
$S_j=1+\lfloor(\sqrt{8(j-1)+1}-1)/2\rfloor$ addable slots.
Grow rotates the empty entry into the new contents with the branching
amplitudes and copies the added content for the right path. Move
applies the descending ladder of adjacent matrices, on digit $d$
using $\sigma_i$ if $d<i$. The internal digit width is
$p_j=\lceil\log_2 j\rceil$. Mix uses the **adjoint** of the following
preparation on that digit and a real rotation on a separate flag.

At each bit split the valid interval $[0,j)$ by prefix. A full
subtree uses H, a partial subtree with both sides nonempty uses
a real rotation with square-root split fractions, and a wholly
left subtree uses identity. At most one split per bit is partial.
The predicates depend on previous bits only. The first column is
uniform on exactly the $j$ valid digits. On other inputs use the
same reversible circuit, including the unused padded sector.

Let $c_j$ be the least odd integer at least $11\sqrt j/7$. Set
$\theta=\pi/(2c_j)$. The flag's zero amplitude is
$\sqrt j\sin\theta\le1$. Thus the success block (zero flag and
digit) is exactly $\sin\theta$ times unitary induction. Use
$(c_j-1)/2$ rounds of $-U R_{\rm in}U^\dagger R_{\rm out}$
after the first attempt $U$, with the two reflections negating the
indicated sectors. On input test the blank new entry, flag, added
copy and valid digit. Inverse Mix from the zero digit has no
padded support. The [promise argument](induction.md#why-the-promise-survives-amplification)
then applies. Amplification gives $\sin(c_j\theta)=1$ with positive
phase. Control the minus sign, both reflections, all rotations,
writes and the shape changes on the level enable. Read-only
predicate computations still run and reverse on disabled levels.
The construction therefore preserves relative phase between
different values of $a$. The [matrix tests](../../tests/test_qft_grid.py)
form the launch columns from the actual descending generators, apply
the binary mixer and both reflections and compare every column to
the independent permutation representation through $j=6$.

### Accuracy and price

Put $D(v)=v(4\lceil\sqrt v\rceil+1)$ and let $D_*$ sum it over
all Fourier calls, including adjoints. A call receives clean error
$\eta=E D(v)/(8D_*)$. Use the least $b\ge8$ satisfying
$$
 2^{-b}\sum_{j=2}^v c_j
 \left[4(j-1+1+p_j)+5\lceil\sqrt{S_j}\rceil\right]\le\eta .
$$
The first term covers every Young step, the flag and all digit
rotations at nearest $b$-bit fractions of a turn in the **matrix**
angle, using $\pi<4$. The other term uses the Grow product bound
and $2\pi\cdot0.67<5$. The gradient has two additional bits for
the surrounding grid. Work on its high wires with consistent
translation signs. The same controls apply to adjoints on ideal
outputs.

* Read $\arcsin(1/r)/(2\pi)$ pre-rounded on the public gap range,
  with $r=0$ mapped to zero. Charge all addresses up to
  $\min(v-1,2^{\operatorname{bitlength}(i)}-1)$ at $\sigma_i$.
  Use the complemented kick. Include $12w+4b+24$ class operations
  per step for digit comparison, sorting, gap, kick controls and
  cleanup with $w=\operatorname{bitlength}(2v)$. Two word swaps
  use $2w$, comparison and restoration two $w$-bit comparisons,
  fresh difference and digit tests another $2w$ with measured
  erasure. The gradient uses a masked addend and a ripple. The
  ordinary slot rotations in Grow have the same allowance for
  slot equality, conditional content XOR, blank test and rotation.
  Even the first generator is charged.
* Use [RRZ's arithmetic](https://github.com/joelrajakumar/QFT-for-S_n-resource-estimate/blob/v1.0.0/snqft/grow.py)
  at capacity $v$. With $W=F+1$ bits for weights, reserve
  $6(w+1)+w(3W+w)+W$ ANDs for the two absolute differences,
  schoolbook product, non-restoring division and mux. For the
  angle use the two restoring roots and vectoring iterations in
  `_growth`. With $f=f_s,z=f_z$, their allowances are
  $2(f+1)(2f+10)$ and $(z+2)(2(f+4)+z+3)$, plus $20(f+z+6)$
  for flags, shifts and rounding. Price four weight steps per ordered
  pair of distinct slots, two angle programs and $8W$ for tails
  and selection per slot per level. The programs' own clean ANDs
  are erased by measurement. The [optional audit](../../experiments/qft_growth_check.py)
  checks these three arithmetic prices against RRZ's compiled
  programs for 135 distinct $(v,b)$ settings in the saved fixed
  and optimized grids and the direct root. The largest observed
  fractions of the step, sum and angle allowances were 92.5%,
  99.0% and 65.9%. The audit does not certify every control.
* Per attempt reserve $40w+4b+80$ for level and reflection tests,
  content copy and flag rotation, and $6w+4b+16$ per digit bit
  for two prefix tests and an enabled kick. Charge one controlled
  H per bit too. Use the two explicit interface budgets for shape
  updates, row output, partition recovery and digit adjustments.
  These prices include known-seed calls at the full unrestricted
  price. No promise-dependent savings are assumed.

## Recursion and search

The saved one-grid layout search samples chunk counts
$2,3,4,5,6,7,8,9,10,12,16,20,24,32$, every particle block from
1 through the mode cap, and every move cap from 1 through 16.
The only layout-dependent prices within a split are tick count,
particle slots, route and decoder work. The original layout run
keeps the old chunk, block and move counts. Both runs reprice
every operation.

[hybrid.csv](hybrid.csv) applies the [finite recursion](../../experiments/qft_hybrid.py)
to this **full** budget. The stand-alone direct root uses the capacity
child at error $6E/16$ plus the certified shared gradient and input
conversion. It uses simple public tables. The separate RRZ-derived
[more compact base](induction.md) uses a different circuit and
fixed-angle convention, so it is compared separately.

For each split there are $8m$ calls at full chunk capacity and $4m$
at each nontrivial ranked band capacity. Each group can independently
use induction or a nested grid, in either direction. Use $16\eta/7$
as the nested grid's estimator parameter. Prices replace the entire
direct child including its controls. Use a single gradient with the
largest width requested anywhere in the selected tree. The root's
preparation error is paid only once. The unused nested gradient
reservations are slack.

When a child uses another grid, decode its digits into a one-line
permutation by the inverse placement circuit and charge
$sv(16v+1000)$ class operations for this and the size interface.
The public blocks have unchanged capacities. For a block starting
after $j$ positions use length $\min(w_j,\max(0,a-j))$, where $w_j$
is its balanced capacity. Suppress tail entries when building the
matching. Fill only fixed tails inside rank actions. The active runs
and all addresses still come from saved shapes. Each axis occupies
at most $v$ records and each chunk at most $\lceil v/m\rceil$ boxes.
All pulse and directory bounds use these capacities. The empty
branches have zero live runs. The size is read throughout and
those masks are cleared before returning. This extension to quantum
sizes is a construction estimate. The winning grid layouts only
use the capacity-controlled direct children.

The default search allows three grid levels and tests nested grids
at capacity at least 100,000. At the root add eligible splits
$2,3,4,5,6,8,10,12,16$ at the saved winning block and move counts.
Below the root try $2,4,6,8,10$ chunks, six moves and block 64 up
through 200,000 or 128 above it, clipped at the mode cap. A layout
is written as chunks × particle slots × moves. The recursive trial
columns show the cheapest tested tree that actually chose a nested
call, when one exists. The best retained recursive example used
40 further grids at capacity 200,000 and cost $4.06\times10^{18}$.
The best one-grid plan cost $2.45\times10^{18}$. There is no claim
of global optimality. Permutation actions stay at the adjacent
Young base case throughout. The paper's separate recursive
permutation and skew-exchange construction has no finite gate
breakdown here.
