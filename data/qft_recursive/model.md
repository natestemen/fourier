# How the recursive estimates are built

This is an executable resource model of the [paper's recursion](../../docs/qft/hexagon/recursion.tex).
The arithmetic ceilings and routing allowances are engineering estimates.
The [call planner](../../experiments/qft_recursive_plan.py) works with integer
capacities. It never averages over input shapes. The small witnesses execute
classical control and order changes. The project also has local numerical
references for [ribbons](../../experiments/strip_exchange.py) and
[exterior powers](../../experiments/exterior_resources.py). The sweep does
not construct a complete quantum netlist or certify all work registers.

## Calls and multiplicities

A policy has Fourier and exchange splits, independent direct cutoffs for
$F,P,G,B$, and an optional separate split for non-root Fourier calls.
The first argument of a call is its capacity $b$. Skew actions carry the
ambient area bound $N$. Two exchanges at the same width with different
left lengths are separate nodes. The planner adds multiplicities in
topological order. Only the classical price calculation reuses a node.
Every invocation, including each adjoint, gets its own charge.

* **Fourier $F$.** For $m$ balanced chunks of width at most
  $w=\lceil b/m\rceil$, pay $8m$ Fourier calls of width $w$ for saving
  and restoring indices on the two axes. Half need an action, the others
  relabel the input. At the cut pay $4m$ Fourier calls and $4m$ actions
  at each [ranked band capacity](../../experiments/slab_crossover.py).
  There are two additional actions of width $b$ to undo the sorts.
  The action area is $2b$. In an odd bisection use $b+2w=2b+1$
  for width $w$, so appending at most $w$ boxes still gives area
  at most $N-w$. Child Fourier calls have their own ambient bounds.
* **Permutation $P$.** Compute the two switch rows of a Beneš network
  by doubling the jumps and propagating minima. Pay $2\lfloor b/2\rfloor$
  controlled Young generators, two gathers including the inverse, and
  one action on each half. An odd unmatched wire is fixed by the switch
  rows. The endpoint and fixed-point padding work is included.
* **Gather $G$.** Put $a=2\lfloor(b+1)/4\rfloor$. Recurse on $a,b-a$.
  Exchange the trailing $a/2$ positions of the first gather with the
  leading $\lceil(b-a)/2\rceil$ of the second. Choosing the nearby even
  cut balances the exchanged lists even for $b=3\bmod 4$.
* **Stable exchange $B$.** Use adjacent gates when $b^8\le N^3$ or the
  chosen width or split forces a base case. Otherwise take
  $w=\lfloor b/m_B\rfloor$. Pad the two sides independently, giving
  $a,r$ blocks and $t=a+r$. Each ordinary pass uses $4t$ full-width
  extractions and two extractions per rank for each of $3t-4$ turns.
  Every extraction uses one $F$ and one $P$. Collecting and uncollecting
  visit $a(a+1)+r(r+1)-4$ blocks in all. Add $2t$ visits for the central
  passes. Each visit includes both directions of strip conversion.
  In the primary pass only the middle keys turn. Using an initial
  segment of the all-band rank bounds overestimates their capacities.

### Ordinary and exceptional crossings

A band beginning at row $j=1,2,4,\ldots$ has at most
$h=\min(j,w-j+1)$ horizontal ports and $v=\lfloor w/j\rfloor$
vertical ports, with lengths bounded by $v,h$ respectively. The
order is public. For $i<j$ there are $t(t-1)h_i v_j$ mixed crossings
including both directions of collection. Equal ordinary keys contribute
$ar h_i v_i$. `merge_word` gives the adjacent order on individual bands.
A ribbon can use the sum of the two record capacities. Each is bounded
by its length and the applicable corner count. Fixed ports let the
gates address both strips directly. An empty port still pays for its
scheduled kernel. Per visit pad each band by the larger directional
slot count and reserve the larger of the two directional deletion fees
for each resource. Scatter and restoration use eight sorted joins on
twice the slot count, or a dense $128d$ per ordered slot pair in
the finite model, with $d$ the public coordinate word width.

Compute $Z=\lceil(N^3 b^2)^{1/10}\rceil$ and
$L=\lceil(N b^4)^{1/10}\rceil$ by integer comparisons. Group bands with
$v\ge Z$ into the low key and bands with $j\ge Z$ into the high key.
Subdividing a group with $p$ runs creates at most
$\min(w,p+\lfloor(w-1)/Z\rfloor)$ pieces per block, each of length
at most $Z$. Omit both exceptional equalities from the ordinary count.

For each present extreme with $p'$ padded pieces across all blocks,
pay $2Lp'$ open cells for the inverse and forward virtual rectangles.
Charge both conversions outside and both at the cut on the real
pieces. Keep the incidence columns through the active exchange. In
each negative row the sign exponent is the product of its left and
right hit counts. `virtual_cut` checks the lengths, parity and order.
Each extreme spawns **one ordinary active exchange** using the original
public side and block capacities and at most
$\min(C_N,4Z+1)$ corners including the addable slot. This uses the
three terms in the paper's plateau bound. Active calls can spawn
smaller $F,P$ again. Their own equal keys are all ordinary.

Two independent finite choices are useful.

* If $C_N=\lfloor(1+\sqrt{8N+1})/2\rfloor\le 2Z$, the global corner
  bound already fits the ordinary construction. `plain_factor=2`
  then skips both virtual ties. The literal schedule sets this to zero.
* `adjacent_merges` keeps all index changes and their descendants.
  Leave an ordinary merge in expanded words. For a left letter $i$
  and a right letter $j$, in zero-based order, their crossing always
  acts at $i+j$ because exactly $i+j$ letters precede that pair at
  the crossing. Traverse $j$ upward and $i$ downward. In the first
  layer use the strict inversions. In the second layer use the remaining
  pairs except for the exceptional equalities already exchanged at the
  cut. Reverse collections by reversing their words. The resulting
  allowance is $t(t-1)w^2$ adjacent slots per pass. Their gates appear
  under `young`. Reserve $16d$ per pair for comparing immutable keys
  and flags and $32bd^2$ per merge for addressing the interval, e.g.
  rotating a padded array in powers of two and restoring it.
  Exceptional rectangles, signs, lengths and real conversions remain.
  This quadratic local alternative is intended for finite widths.

The [order tests](../../tests/test_qft_recursive_plan.py) check all
permutations through seven letters, gather inversions, weighted counts
against explicit unfolding, ribbon sizes and virtual signs. The
[cost tests](../../tests/test_qft_recursive_cost.py) check the expanded
merge on repeated and exceptional keys, error accounting and pruning.

## Precision and cost units

The [aggregator](../../experiments/qft_recursive_cost.py) uses
$\epsilon=10^{-3}$ in clean operator norm. Reserve $\epsilon/7$ for
the one shared gradient and its inverse, $4\epsilon/7$ for local work
at the root, and $2\epsilon/7$ for everything else. For the packed
grid at tolerance $\tau$ use the
[old schedule](../qft_optimized/grid.md) at $E=4\tau$. The two
local $E/8$ accounts sum to $\tau$. The old precision selection still
reserves room for generators. All actual permutation calls are charged
separately. No old child charge is added.

Divide the tail by the sum of the following units over **all invocations**.

* One non-root Fourier invocation gets
  $b(4\lceil\sqrt b\rceil+1)$ units for its own grid or capacity-controlled
  induction. The grid children are separate calls.
* Each adjacent generator, padded ribbon, virtual cell, signed deletion
  and extraction digit rotation outside those grids gets one unit.
  Exact controls and signs consume gates only.

A single telescoping sum applies on the clean ideal inputs, including
the ideal images at inverse calls. Sizes and shape labels stay coherent.
The packed mode uses the [finite walk coefficient](../../docs/qft/compiler/walk-tradeoff.md)
including the two wedges. The square version interlaces $y,x$ instead
of $x,y$ and has no star. Use the strict rank comparison for its sign.
It needs the same unit column norm and gap bounds. The square table
charges all unordered pairs of $2k$ nodes at the full coordinate bound,
including a signed accumulation at both endpoints and measured erasure.
The signed sampler keeps five guard bits. Public generator angles use an
extra output bit and fractional width at least $\lceil\log_2(4/\eta)\rceil$
at tolerance $\eta$. The certified gradient preparation and reversal use
the maximum required width plus two, once per schedule. Synthesis
can return different certified words between runs. We budget 256 T
per gradient qubit including reversal, check the synthesized T count
fits that allowance and charge the actual CNOT count.

Counts follow the [finite comparison](../qft_optimized/README.md).
A temporary AND, exact Toffoli or Fredkin is one class gate.
Use four T gates for a measured AND and seven for an ordinary CCX.
For generic Boolean allowances reserve seven T and 32 two-qubit gates
per unit, and 64 two-qubit gates in the induction allowance plus
public lookup CNOTs and controlled Hadamards. Explicit table and
walk budgets use their own decompositions. Where a previous ordinary
Clifford+T construction allowance $A$ remains, use $\lfloor A/15\rfloor$
class gates and up to $A$ for each of the other two budgets. This
relies on the original 15-gate convention. It is conditional on the
elementary construction allowance. All-to-all logical interactions and
measurement with feedforward are assumed.

## How the local budgets change

The [packed Fourier backend](../../experiments/qft_recursive_grid.py)
keeps the [previous grid](../qft_optimized/grid.md) for packed pulses,
the decoder, star tables, signed deletions, particle walks, boundary
adapters, placements and moving frontiers. It uses the same residual
charge for geometry, per-tick scalar work, uniform launches and toggle
merging. Here $s=\operatorname{bitlength}(n)+2$. The following are
new class budgets. No previously counted action or Fourier child is
included in these numbers.

* Use the [occupied record bank](../../docs/qft/compiler/seed-walk-cost.md)
  of size $M=2^\ell\ge8n$, rounded up. Each of 512 passes has an
  odd-even merge sort with $M\ell(\ell-1)/4+M-1$ comparators and
  reversal. One saved comparison on a key at most $16s$ bits wide
  takes up to $16s$ temporary ANDs. Two swaps take up to $32s$
  Fredkins. Restore the comparison input before measured erasure.
  Budget $80s$ per record for twenty Boolean word operations including
  cleanup, using fresh carries or masked transfers. This choice can
  require a large history tape.
* For [strip traversal](../../docs/qft/compiler/shared-table-cost.md)
  take 500 word operations per charged pair. Allow $4s$ class gates
  each for comparisons, selections, additions and single-word shifts
  with restored controls. A fresh $s$-bit comparison or sum costs at
  most $s$ ANDs from a majority carry. A select costs one per bit.
  A swap and its inverse use two per bit. This gives
  $2000s(LK+\lfloor L/2\rfloor K)$ with $L$ the padded deletion count.
  Placements and toggle merges have their own accounts.
* For the directory use $256sn^2$. Allow $8s$ for each of $8n$ path
  moves scanning $2n$ addresses and $32s$ per H/V pair in each
  region for band, length, minimum, mask and two accumulations.
  Reserve the remaining $64sn^2$ for threshold counts, prefix offsets
  and ordering. Retain the [packed clock](../../docs/qft/compiler/packed-table-cost.md)
  charge after removing its old directory.
* For [supported-action wiring](../../docs/qft/compiler/extraction-cost.md)
  use $A(n,v)=s(64nv+96v^2)$. The global part covers two three-field
  gathers with comparisons, both opposite-axis substitutions, two
  seed reads, offset selection and clean controls. The local part
  reserves four rank conversions (at most $6s$ per pair in the
  [placement circuit](../../experiments/qft_placement.py)), four
  forward and inverse rank or partner transfers, two active
  gather/scatters and padding, prefix and digit logic. Use $12sn^2$
  for reciprocal input and row-word output. For each chunk allow
  $256sw^2$ for interval assignment, seed sorting, scatter, band
  ranks, lengths and erasure. Two sets of grouping maps use
  $32s(n^2+B^2)$ each with $B=m\operatorname{bitlength}(w)$.
  Pay four $A(n,n)$, $8mA(n,w)$ and $4mA(n,v)$ per rank.
  $B_N$ uses the full skew word for offsets but transfers only
  the requested rank. It has no exterior matching. Re-entry into
  an internal Fourier grid includes digit and mask conversion.
  Separate direct permutation control reserves $12sb^2$ for
  rank conversion and reversal, even where earlier wiring covers it.

These are reproducible design allowances. In particular the word
counts, simultaneous workspace, sorted joins, conditional scheduling
and square-walk adaptation still require a gate-level audit.

### Series sensitivity

The [kernel file](../../experiments/qft_recursive_kernels.py) gives a
second price using [integer moments](../../docs/qft/compiler/exterior-resources.md),
batched interval queries and sorted joins. This helps expose the
constants in a near-linear-in-mode-count local construction. It uses
the same finite call graph as `deep_fixed`. The order $p$, angle and
mass widths and number of rounds come from `exterior_resources.precision`.
Allow $12u^2$ per schoolbook product or division of width $u$.
At each of four offsets per level and moment use one sorted join and
24 arithmetic operations per padded node. Use eight operations per
term for the $16p$-term exponential. Both directions are charged.
The widths in `_moments` deliberately allow full common denominators.
Computed angle work includes two roots, CORDIC and a gradient add.
The gradient width also meets the per-slot synthesis tolerance.

Each sorted join on $s'$ records of width $w'$ uses
$(6C+32M)w'$ class gates with $M$ the next power of two and $C$
the bitonic comparison count. The moving-bank schedule groups
events by the largest power of two fitting their requests in the
bank. Each child is gathered from the whole parent prefix. Allow
eight joins per node, including expansion, duplicate removal and
return. The last group pays for padded routes. Unused public leaves
need no kernel. The Fourier grid charges $6mn$ cells, at most $8n$
deletions, and $3(6mn)+4n$ possible move or cell events. Both a move
and a cell budget are reserved on each such event. Only the enabled
cells contribute to the ideal error sum. This backend is a conservative
sensitivity calculation, with no claim that those constants are
necessary or tight.

## Checking the outer-grid minimum

The cheapest complete layout comes from a discrete policy search.
The outer-only diagnostic is stronger. For each sampled $n$,
`best_outer` covers **every** $m=2,\ldots,n$. The packed backend
considers all particle widths $1,\ldots,K$ and move limits
$1,\ldots,16$. It keeps the original root tolerance. Every candidate
has at least the sum of the two public cell bounds in ticks. Each
such tick includes at least a 16-bit star table, the one-move
decoder, a turn and two moves. The retained star price is
nondecreasing in precision. The table widths grow, each grouped
lookup candidate has nondecreasing cost and taking the minimum
preserves monotonicity. Add the initial $8n$ path moves. All omitted
costs are nonnegative. Skip a split only if this lower estimate
already meets the incumbent. `evaluated` gives the count of splits
priced in full. The [small exhaustive test](../../tests/test_qft_recursive_cost.py)
checks the pruning against all split prices. This diagnostic concerns
this particular accounting model and clock. A different compiler,
a different tolerance allocation or better construction allowances
can change it.
