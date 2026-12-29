# Finite Fourier recursion with direct Young actions

The [counter](../../../experiments/qft_recursion.py) tests two changes to
the [published comparison](../../../data/qft_comparison/README.md).
It searches the full range of particle block sizes, then considers replacing
the unrestricted and seeded Fourier calls of entire chunks by further grids.
The adjacent Young actions, including the final two unsorts, stay direct.
This is a hybrid of the [recursive construction](../hexagon/recursion.tex)
and the [packed grid](seed-walk-cost.md).

The one-million-box example crosses the RRZ line **only for a partial
Toffoli count**. The full construction allowance still exceeds that line,
and just its largest residue table allocation is 339 times RRZ's total
logical space. The table below divides by the rounded Toffoli-class totals
in [RRZ Table 2](https://arxiv.org/pdf/2612.17325v1#page=19).

| $n$ | Original partial | Free children and actions | One optimized grid, partial | Best hybrid, partial | Hybrid CCX budget |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 16.552 | 12.356 | 13.152 | 13.152 | 276.095 |
| 1,000 | 7.885 | 5.310 | 6.610 | 6.610 | 47.757 |
| 10,000 | 3.076 | 1.854 | 2.854 | 2.854 | 10.865 |
| 100,000 | 1.697 | 0.687 | 1.541 | 1.541 | 3.423 |
| 1,000,000 | 1.678 | 0.229 | 0.931 | 0.834 | 1.357 |

The free column is an optimistic screen for this compiler at unchanged
precision. Even at zero cost for every Fourier child, tableau action,
boundary and routing operation, the three surviving charges exceed RRZ
at the first three samples. At $n=10,000$ they sum to 50,603,689,697,424.
A child-only substitution therefore cannot close the gap at those samples
without also changing the top-level table, walk, schedule or precision rules.

## Reproduction

~~~sh
uv run python -m experiments.qft_recursion
uv run python -m experiments.qft_recursion 100000 1000000 --depth 3 --cutoff 10000
uv run python -m pytest -q tests/test_qft_recursion.py tests/test_compare_qft.py
~~~

The first command prints CSV with the five sizes, including separate
Clifford+$T$, CCX, $T$ and CX construction budgets. Keep all integers
at full precision. Synthesized gradient words can vary slightly.
A layout such as `10x128/7x32` gives chunks per axis and particle block
at successive grids. Each grid allows 16 forward moves per tick.

## What was optimized

The objective uses the five [comparison terms](../../../experiments/compare_qft.py)
summed over all selected grids and direct leaves. It includes table
construction and erasure, uniform walks, and the rotation parts of Young
actions and direct children. Use the public axial lookup on every Young
generator. It computes the same rounded angle, even when the additional
CNOTs make it more expensive in total gates than CORDIC. Count the grouped
lookup before eliminating blank CNOT masks. The omitted simplification
changes only the CNOT budget. For seeded direct calls freeze the
[projected or ordinary choice](packed-children.md) made with CORDIC and
replace its rotations. Keep the rest of the original child budget,
including any conservative arithmetic allowance.

For a fixed number $m$ of chunks the cell count and precision are
independent of the particle block $q$ and forward move cap $B$.
Increasing $B$ only reduces the rewinds in the partial objective.
Take $B=16$ and test every $q$ from 1 through the mode cap $K$.
The full gate budget subsequently charges all 16 moves on every tick.
The gate budgets themselves were not minimized.

The free screen covers **every** $2\le m\le n$ in the packed uniform-walk
model. Its pruning follows from three facts in [the clock](../../../experiments/packed_pulses.py)
and [the log table](../../../experiments/gap_logs.py).

1. The second region at dyadic height one reserves at least $nm$ cells.
   The first-box terms in the pulse bound cover all reserved cells.
2. In every tick each retained pair of the star histogram (gap bound
   at least two) incurs two log additions and their inverses, each at
   least 16 CCXs. The histogram depends only on $n$. With $H$ such pairs,
   $64Hnm$ bounds the objective from below for this and every larger split.
3. At a particular split the cell count times the exact star charge is
   also a lower bound. Only surviving splits need the full block search.

For the hybrid tree use a finite set of candidate splits
$2,3,4,5,6,7,8,10,12,13,16,20,25,32$, omitting $m>n$ and, when
$n>200,000$, $m<8$ to limit the time spent on projected calendars.
Only a public, exact division $m\mid n$ can invoke further grids.
The default permits two grid levels and a minimum recursive child size
of 20,000. At each split compare the cheapest child grid against each
direct implementation separately for the $4m$ unrestricted, $2m$
row-seeded and $2m$ band-seeded calls. Retain direct or projected
leaves at every ranked cut band. These choices are made at compile time.
Branching on a quantum shape or on a projected success flag would
invalidate this accounting.

At one million the one-grid choice uses 13 chunks and 128 particles.
The hybrid uses ten chunks and 128 particles, and replaces exactly 40
unrestricted calls by grids on 100,000 letters with seven chunks and
32 particles. The total falls from $5.9311\times10^{18}$ to
$5.3153\times10^{18}$ partial CCXs. Of that last count the root alone
spends $1.7291\times10^{18}$ on star tables and
$1.7491\times10^{18}$ on walks. The second command above gave the same
selected layouts and partial counts as the first at both larger samples.

## Coherence, precision and interfaces

The root takes a one-line permutation and returns a partition and both
tableau row words. For nested grids a whole chunk has public size
$v=n/m$. The parent's [extraction](extraction-cost.md) produces rank
digits. Allow $500s\binom v2$ gates per nested grid to decode them into
one-line form, or to encode on return in an adjoint call, where
$s=\operatorname{bitlength}(n)+2$ at the parent. Narrower words use
zero high bits at the interface. The shape and two tableau outputs
already have the direct child's convention. The recursive transform is
unrestricted, so it works on an entangled copy and also on the prescribed
right-index subspace. Keeping variable cut ranks direct avoids any extra
assumption about coherent subgrid sizes.

Write $e$ for the parent estimator input, $A(v)=v(4\lceil\sqrt v\rceil+1)$
and $S$ for the sum of $A(v)$ over **all** calls, including adjoints,
replaced calls and ranked bands. The [existing allocation](shared-table-cost.md#2-assembly-and-precision)
reserves $eA(v)/(8S)$ clean operator error for each call. Pass
$2eA(v)/(7S)$ to a nested grid. Its clean error, including its own
gradient, is at most $7/16$ of that input, exactly the reserved allowance.
The sum of the child budgets is still $e/8$. Telescope on ideal inputs,
using the adjoint on the ideal image for inverse calls. Induction from
the direct leaves gives root clean error at most $7e/16=10^{-3}$ with
$e=2/875$. All work uses coherent reversal.

## Interpreting the gate budgets

The complete Clifford+$T$ construction estimate $G$ retains the parent's
transfer, routing, geometry, controller, signed-tree, boundary, ancilla and
cleanup charges. Each nested occurrence pays its own complete estimate
and interface. The five-term partial CCX count is $P$. Star and signed
tables and generator rotations are elementary Boolean templates and
kickbacks with explicit CCX counts. In these terms every cost other than
the ordinary CCXs is Clifford. Treat **all** other gates as unclassified,
including even the walk budget left over after its explicit CCXs. Let
$U$ be that unclassified count. With the standard decomposition
(15 gates, seven $T$ or $T^\dagger$ and six CX per CCX), separate
conservative budgets within the model are

$$
 P+\lfloor U/15\rfloor\quad\text{CCX},\qquad
 7P+U\quad\text{T},\qquad
 G-9P\quad\text{CX}.
$$

These are loose analytical allowances conditional on the underlying
compiler estimates. They include no claim that the three maxima can
occur together. RRZ count temporary ANDs and controlled swaps as
one Toffoli-class gate each and permit measurement-based erasure.
Here the CCX budget counts ordinary CCXs, including those in controlled
swaps. Neither a partial subtotal below RRZ nor an upper allowance above
RRZ determines the actual winner. The reported table qubits are the
largest single star or signed allocation over the tree. Waiting parent
records, sibling-independent scratch and other registers still require
a full peak audit.
