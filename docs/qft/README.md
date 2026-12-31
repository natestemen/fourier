# A guide to the Young QFT argument

For a permutation $g\in S_n$, the convention throughout the main argument is
$$
\langle \lambda,P,Q|F_n|g\rangle
 = \sqrt{d_\lambda/n!}\,\rho_\lambda(g)_{P,Q}.
$$
Here $\rho_\lambda$ is the real Young orthogonal representation of dimension
$d_\lambda$. Both standard tableaux $P,Q$ are output. A clean error bound
includes the work registers on the promised subspace, even for inputs entangled
with a reference. Gate counts use bounded-arity operations and charge for
indexed access. Tildes suppress fixed powers of logarithms of size and inverse
error.

The [two-page note](research-note/young-qft-note.tex) sketches the move from
one-letter induction to batching. The [Hexagon preprint](https://hexagonmath.org/2612.10654v1)
records the first version of the proof. The
[build instructions](hexagon/submission.md) explain how to generate the PDF
and source archive from the [LaTeX manuscript](hexagon/main.tex).

For $T=2+\lceil\log_2(n+1)\rceil$ and
$\Lambda=T+\lceil\log_2(1/\epsilon)\rceil$, the [paper](../../output/pdf/young-qft-hexagon.pdf)
gives $O(n^{3/2}\Lambda^5)$ gates and $O(n\Lambda^5)$ live qubits
at diamond-norm error at most $\epsilon$. The revised
[exterior circuit](hexagon/circuits.tex) sorts before computing moments,
uses short divisors and reads one prefix depth at a time. The earlier
[finite-gate draft](routing/finite-resources.md) treats the
[recursive slab construction](routing/three-halves.md).

The [recent literature review](recent-transforms.md) leads to three
follow-ups. These are research notes and component experiments.

* [Three logarithms](compiler/three-logs.md) proposes
  $O(n^{3/2}\Lambda^3)$ gates and $O(n\Lambda+\Lambda^2)$ qubits.
  The [compressed tree](compiler/compressed-masses.md) computes all
  residues and the [prefix launch](compiler/prefix-launch.md) handles
  all box widths with one cumulative table per list.
* [Phase lookups and sorted corner edits](../../data/qft_phase/README.md)
  lower the finite logical Toffoli estimates at all five sampled sizes,
  including the option with the original Grow workspace schedule.
* [Wreath products](routing/wreath.md) apply the improved Young
  circuit to coherent products of smaller symmetric groups.

### What can we recover from the earlier algorithms?

The [research map](origins.md) compares the full circuit costs
and suggests two ways to restart.

* The [subgroup tower](routing/origins-tower.md) and
  [modern induction circuits](routing/origins-modern.md) separate
  the cost of moving a letter from that of erasing its address.
  [One phase of the cyclic digits](routing/origins-major.md)
  suffices on a hybrid register. Its [pair spectrum](routing/origins-pairs.md)
  has order $n^{1/3}$ rows on the uniform input.
* The [mixed Schur singlet](routing/origins-duality.md) provides
  an orthonormal physical encoding of permutation contractions.
  [Two copies and an alternating sign](routing/origins-square.md)
  realize both outcomes of a run of square exchanges with fixed
  fresh partners. The general exchange is open.

### How much of the transform must a circuit get right?

The [reference tableau criterion](routing/frame-anchor.md) starts
with a trial that displays one tableau and may leave arbitrary work.
Give the second index the maximally mixed state and test how much
of each coherence with row reading survives. If this matrix is
positive with least eigenvalue $\alpha$ on every shape, two polar
transformations give the unrestricted clean QFT for
$\widetilde O((A+n)/\alpha^2)$ gates, where $A$ is the trial cost.
The proof builds the controlled Young actions it needs from the
same trial. A fast trial with this property remains open.

Three perspectives help locate the missing step.

* The [entanglement test](routing/frame-resource.md) isolates the
  transfer of a hidden index between two physical permutations.
  Nonnegligible purity for each shape suffices for this exchange.
  It leaves the choice of tableau basis open.
  [Simultaneous row and column masks](routing/sign-grid.md)
  give a target with purity one for every shape.
* The [scattering identity](routing/frame-geometric.md) gives a
  candidate on permutations alone. Its first evolution couples
  $\sum_i i\,w(i)$ to the sum of swaps. A second changes the
  spacing of value labels. The [balanced scattering tree](routing/frame-tree.md)
  replaces both evolutions by one family of merges on ordinary
  permutation lists. Its swaps all have unit coefficients. The cost
  of a whole merge is open. [Small symmetric residual rotations](routing/frame-anchor.md#6-a-target-for-the-scattering-circuit)
  of the full tree are correctable.
  [Padding with four auxiliary positions](routing/frame-packets.md)
  restricts all large merges to children with first row and column
  at most three fifths of their size. The value prefixes inside a
  merge can still be arbitrary. See also
  [sampling exchanges on square packets](routing/merge-square-sample.md).
* [Partial matchings](routing/frame-algebraic.md) give an alternative
  recursion. At zero ordinary letters one operation extracts both
  first-row masks and leaves a smaller permutation. A large ordinary
  set makes the rank conversion cheaper but retains a full transform
  on the marked letters.

### Which scattering gates would suffice?

The [two-axis tree](routing/merge-fusion.md) balances the position
and value splits simultaneously. At each cell a single hit count
couples to the sum of all swaps. The sum of cell sizes is at most
$n\lceil\log_2 n\rceil^2$. A fast implementation on arbitrary
permutations would give both indices in rotated bases. The
[basis correction](routing/merge-gauge.md) needs only maximal-shape
embeddings for a public family of diagrams. It also gives a separate
sufficient condition using constant accuracy on one copy of a
two-list merge. Both routes have open steps.

The [cancellation identity](routing/merge-telescope.md) gives a second
choice of gates for the whole grid. Consistent rotations on internal
copy spaces cancel, even for varying masks. In particular the
signed classical arrows suffice in the compact network if the
corresponding physical operation can be implemented on permutations.
The physical operation still contains the ordinary inverse crossing
and the change into and out of coupled coordinates.

* [A single balanced cell](routing/merge-exchange.md) must implement
  hidden left-index exchange on equal-shape direct sums by conjugating
  a physical half swap. Even a weaker scalar test would give exchange.
  [Averaging the grid](routing/merge-average.md) gives separate
  sufficient tests for RSK and exchange with arbitrary arrow phases.
* [Comparing four physical grids](routing/merge-copy-transport.md)
  tests whether the copy bases can be made consistent at every size.
  A rotation at the first two-dimensional copy already evades the
  individual shape tests. A [speed bound](routing/merge-copy-transport.md#7-a-speed-limit-for-equivariant-transport-on-permutations)
  rules out direct normalized evolution with the specified symmetries.
* [A fixed parity test](routing/frame-bridge.md)
  with one standard index suffices for the unrestricted QFT even
  with error averaged on the other index. The [hit Hamiltonian](routing/ferrers-hits.md)
  implements its mathematical action using logarithmic-length paths
  of color changes. Four follow-ups address the cost of these paths.
  * [One collective row](routing/ferrers-star.md) uses a spin sweep
    and a symmetric list with at most two particles in one spatial mode.
  * [A coherent sweep](routing/ferrers-batch.md) combines all the
    rotations for one box through a triangular solve, then recovers
    the starting label by interval refinement.
  * [The whole cut](routing/ferrers-sum.md) gives proposed quasilinear
    circuits for the optimally normalized count, one edge lookup and
    the singleton phase in hybrid coordinates.
  * [Limits on repeated calls](routing/ferrers-norm.md) show why
    this still leaves balanced parity open. Almost half the boxes
    must move even from the trivial shape. A direct phase works in
    the sector where the display transforms by sign within each cut.
* [A two-channel obstruction](routing/merge-pulse-bound.md) costs
  $\Omega(\sqrt m)$ alternating rounds in a sector-preserving model.
  The same sector admits a proposed quasilinear physical circuit.
  [Long rows and columns](routing/merge-long-row.md) extend that
  circuit to a whole family with growing LR multiplicities.
* [A rectangular spectator](routing/merge-limit.md) allows an arbitrary
  marked permutation on the fully matched orbit. The sign case includes
  balanced cuts. Another regime uses only physical rewiring and a polar.
  A wide implicit rectangle brings back the unrestricted QFT.
* [Signed flow on partial matchings](routing/merge-flow.md)
  implements the replacement for **all hits** with a sign spectator
  of size $p$ and $k$ unrestricted marks. Its proposed physical
  cost is quasilinear when $p\ge k^2$. An
  [expansion in local moves](routing/merge-local-flow.md) improves
  this to $p\ge k^{5/3}$ by canceling disjoint supports.
  [Parallel source rotations](routing/merge-collective.md) with
  coherent collision repair improve it further to $p\ge k^{4/3}$.
* At **$p=k$**, [deleting a subset with a shared buffer](routing/merge-fixed.md)
  gives a proposed quasilinear physical circuit for any fixed
  number of input holes, with arbitrary marked types and output
  ranks. It combines the [first-row case](routing/merge-holes.md)
  and the [one-hole calculation](routing/merge-angular.md) using
  interpolation. A [separate truncation](routing/merge-completion.md)
  allows polylogarithmically many holes if one marked first row
  is at most $k(1-1/\operatorname{polylog} k)$ after the twist.
  See the larger ranges below for arbitrary ranks at balance.
* [Joint transport](routing/merge-joint-transport.md) gives a
  proposed **quasilinear signed replacement for every marked
  type and every rank at $p=k$**. The
  [reverse spin frame](routing/merge-spin-frame.md)
  implements row-dependent angles. A
  [permutation derivative](routing/merge-cocycle.md)
  aligns all the exchanges while a
  [filtered rotation](routing/merge-dressing.md)
  corrects the amplitudes. The construction also applies at
  $p\ge k$, with physical conversion costing $\widetilde O(p+k)$.
  The signed spectator is fixed. General ordinary margins and
  unrestricted Fourier synthesis remain open.
* With the same square on both ordinary margins, the
  [colored square model](routing/merge-square-frame.md) gives a
  proposed quasilinear replacement in compressed coordinates for
  every rank at side $q\ge Ck$. The [fully matched input](routing/merge-square-flow.md)
  allows $q\ge8k$. At side two the [square incidence formula](routing/merge-square-algebra.md)
  handles marked shapes with at most two rows.
* The [symmetric reservoir](routing/merge-reservoir.md)
  and a [short final interval](routing/merge-cone.md) give a
  proposed **quasilinear physical circuit** for the signed
  spectator at $p=k$ whenever
  $\max(h,k-\alpha_1,k-\beta_1)\ge\delta k$ for inverse
  polylogarithmic $\delta$. Here $h$ counts input holes and
  the marked shapes are taken after the parity twist.
  One circuit covers the span, including the equal rectangles
  with extensive brackets. At $p\ge(1+\delta)k$ it covers
  all marked types and ranks. The complementary balanced corner
  has few holes and two nearly full marked rows.
  [First-row extraction on both axes](routing/merge-peel-wide.md)
  reduces this corner to a smaller tail matching. A
  [collective correction of the output](routing/merge-exit.md)
  gives a proposed quasilinear circuit when all three counts
  are at most a small constant times $k^{4/5}$, and on
  additional unbalanced ranges. An
  [interval symmetry estimate](routing/merge-tableau.md)
  also handles small tails below several long rows.
* [Fusing the projections](routing/merge-determinant.md) gives
  an exact determinant for every signed replacement amplitude
  at specified marked types, including all ranks at balance.
  One entry can sum exponentially many intermediate shapes.
  [Interpolating the whole unitary](routing/merge-subsets.md)
  reaches quasilinear gates on physical permutations at $p=k$
  with polylogarithmically many input holes and arbitrary types.
* The [derivative of the determinant](routing/merge-product.md)
  and a [sweep through source batches](routing/merge-sweep.md)
  give a proposed quasilinear physical circuit at $p=k$ on
  **all ranks** when the post-twist target first row has length
  $\widetilde O(\sqrt k)$. This gives small normalized Frobenius
  error on the whole partial matching space. The
  [width and hole tradeoff](routing/merge-tradeoff.md) extends
  the physical bound to $(h+1)w=\widetilde O(k)$ on coherent
  inputs, where $h$ counts holes and $w$ is the marked width.
  [Two matrix logarithms](routing/merge-logarithm.md) isolate
  the large part of the generator through width $k/2$ on both
  axes. A [collision echo](routing/merge-echo.md) and
  [blank-source construction](routing/merge-vacuum.md) propose
  a physical cost of $\widetilde O(k\exp(O(\sqrt{\log k})))$
  by [tracking the order](routing/merge-auxiliary.md#7-keeping-track-of-the-order)
  when **either** marked row has an inverse
  polylogarithmic relative gap to full width. With **no marked
  restrictions**, [batching the swaps](routing/merge-batch-shift.md)
  in the [one-spectator shift](routing/merge-shift.md) and
  stopping the collective circuit short of balance give a
  proposed $\widetilde O(k^{2-\zeta})$ physical bound for some
  $\zeta>0$. The saving has not been optimized.
* An [auxiliary target](routing/merge-auxiliary.md) gives a
  proposed **quasilinear** physical circuit at $p=k$ for
  every fixed $\tau>0$ when the width and height of one
  specified marked diagram are both at most $k^{1-\tau}$.
  This includes all ranks and both carriers. The order estimates
  extend this to $k\exp(-c\log k/\log\log k)$ for fixed $c>0$.
  The
  [two nested sweeps](routing/merge-cascade.md) propose
  quasilinear cost at all ranks through width $\widetilde O(k^{3/5})$
  when height is $\widetilde O(k^2/w^2)$ on that axis.
  [Sparse Pieri induction](routing/merge-broad.md) gives a
  separate quasilinear route for at most $\widetilde O(k^{1/5})$
  occupied edges. [First-row extraction](routing/merge-peel.md)
  gives another range for almost all holes with narrow
  internal diagrams and little excess marked width.
  A separate [order doubling argument](routing/merge-brackets.md)
  improves the earlier commutator construction.
* [Rectangular margins](routing/merge-hahn.md) give an exterior
  power for the full scattering problem. The one-particle circuit
  uses an ordinary Hahn transform and a deformed transform with a
  bandwidth bound independent of the number of channels. The fast
  many-particle bound assumes compact subset coordinates.
* [The first repeated coupling](routing/merge-algebra.md) has
  ten channels for four copies of $(2,1)$. The endpoint spectrum
  rules out a single two-particle lift on five sites at generic
  coupling, even up to an arbitrary common change of basis.
  The [two-column test](routing/merge-probe.md) gives a constant
  large-coupling gap even with separate rotations in the degenerate
  incoming blocks at each end.
* [Six local changes of basis](routing/merge-six.md) factor the
  general scattering matrix into ordinary and Hecke crossed
  transforms and rotations on individual LR spaces. At large
  coupling a signed classical permutation replaces the Hecke
  transform. For four rectangles with one extra box each, the
  [two-mark rule](routing/merge-crystal.md) implements that
  permutation by scans. The [marked circuit](routing/merge-marked.md)
  gives a proposed $\widetilde O(p(p+r))$ bound on compact
  channels, including the ten-channel example.
* With [two arbitrary added diagrams](routing/merge-diagrams.md)
  and the other two margins rectangular, the classical part
  determines the total shape and routes the two copies independently.
  [Continuous height and skew transport](marks/mark-continuation.md)
  remove the factorial copy calculation for the ordinary crossing
  in a specified new basis. The
  [growing-diagram scattering circuit](routing/merge-marked-growth.md)
  proposes $\widetilde O(\operatorname{poly}(k+1)p(p+r+k))$
  gates for compact inputs, with $k$ boxes on each of the two
  modified margins. The [horizontal case](routing/merge-strip-quantum.md)
  also has an independent scalar phase calculation.
* [One box on a third margin](routing/merge-third.md) can split
  the total shape by incoming copy. A single subsequence calculation
  predicts the destination at all sizes, including an arbitrary
  strip coming from one row.
  This holds for unbounded multiplicities. The cost of their
  quantum basis changes remains open.
* [The full horizontal third margin](routing/merge-strip.md)
  uses one insertion row in each direction even when the strip
  occupies arbitrarily many rows. The [edge proof](routing/merge-strip-edge.md)
  identifies both LR copies, and a [second proof](routing/merge-seam.md)
  checks the diagonal directly using the LR inequalities.
* [Four horizontal margins](routing/merge-four.md) admit
  $\widetilde O(p)$ gates on compressed row lengths. A shared
  correction handles the simultaneous changes on both axes,
  including unequal strip lengths.
* [Beyond the strip](routing/merge-stack.md), a symmetric
  Burge growth diagram predicts both copies in small tests.
  An explicit counterexample breaks the intermediate equality
  used in the horizontal proof.
* [The Cartan loading test](routing/merge-cartan.md) shows how
  exponentially many copies enter even a multiplicity-one final
  shape. A physical Bell state gives a rectangular reference.
  Recursion by padding each child to its enclosing rectangle
  has a separate obstruction.
* [One symmetric or alternating child](routing/merge-charge.md)
  gives an exact factorization on the original two-list tree.
  At large coupling only an ordinary signed strip transform remains
  to be accelerated when the first shape is unrestricted and
  already in Young coordinates.

### Quasilinear results on invariant inputs

The [character circuit](routing/word-roof.md) uses oscillator
shears to propose a quasilinear normalized character transform.
The [one-point extension](routing/word-mark.md) allows arbitrary
inputs invariant under conjugation by $S_{n-1}$, including
superpositions over all lengths of the distinguished cycle.
Two inward sweeps use sparse occupations. They take
$\widetilde O(\sqrt n)$ gates before amplification, which keeps
the whole bound quasilinear. Both circuits give the two standard
indices under the [paired tableau proposal](growth/sparse-tableau.md).
The [many-point reduction](routing/word-mark.md#6-a-sufficient-many-point-case-with-no-closed-cycles)
specifies a remaining case that would give the unrestricted result.

The [window decoder](routing/mark-erase.md) brings the one-point
matrix itself down to $\widetilde O(\sqrt n)$ including erasure.
The [many-point circuit](routing/mark-growth.md) then gives a
quasilinear bound with $O(\sqrt n)$ marks if the paths from all
but the first use $O(\sqrt n)$ ordinary points in total. The
successor permutation is arbitrary. With the
[ordinary labels first](routing/mark-order.md), a specific family
with linearly many marks and gaps of just zero and one suffices
for unrestricted $S_n$. The present merge schedule costs quadratic
gates at that scale. The [simultaneous currents](routing/mark-current.md)
give quasilinear evolutions on a larger space. Recovering the
constrained dynamics and both tableau indices remains open.

The current proof uses a [schedule without slabs](routing/slab-free.md).
It changes all grid bands at one staircase cut. The proof prices
the recursive calls by band size and gives reversible routing for
the resulting variable schedules. [Lean](../../lean/README.md#current-manuscript)
checks the recurrence, the compressed Fourier identity, and the
ideal exchange on the Young registers. The [circuit proofs](../../lean/README.md#compressed-fourier-and-exchange)
cover the exterior walk, signed crossings on independent diagram
lists and the cost of moving a cached diagram across a rectangle.
The [regional theorem](../../lean/Fourier/StaircaseEndRegion.lean)
combines streaming endpoint queries and crossings on one bank.
[Each saved file](../../lean/Fourier/StaircaseFourierScanFiles.lean)
has a gate bound given bounded joint conversions. The
[routing proof](../../lean/Fourier/StaircaseFourierDispatch.lean)
checks the action and cost of a common schedule when supplied.
Constructing that schedule, the remaining boundary operations and
the uniform generator [remains open](../../lean/README.md#what-is-still-conditional).
An optional [balanced exterior walk](compiler/balanced-boxes.md)
reduces amplification rounds. The [finite-size sweep](routing/slab-free.md#7-finite-sizes)
compares selected rotation counts. The
[adjacent-box launch](compiler/adjacent-boxes.md) replaces balancing
with two moment fields and a rank sampler. The
[resource guide](compiler/qft-resources.md) collects the
[small circuits](compiler/compact-qft-resources.md), [nine-bit prototype](compiler/prototype-resources.md),
[gate](compiler/direct-overhead.md) and [workspace](compiler/direct-workspace.md)
estimates, and the [Clifford+$T$ counter](compiler/direct-clifford-cost.md)
used for comparison.
The [updated RRZ comparison](../../data/qft_optimized/README.md)
prices an optimized induction base on two register layouts and
exchange grids with routing, boundary and cleanup allowances.
The [finite recursion screen](compiler/recursion-screen.md) tests additional
Fourier levels against RRZ. The [signed table updates](compiler/table-tradeoff.md)
and [particle walk estimates](compiler/walk-tradeoff.md) reprice the
most expensive local operations in the [saved layouts](../../data/qft_comparison/README.md).
The [original grid comparison](compiler/seed-walk-cost.md)
at channel error $10^{-6}$ first separates at $n=22{,}500$ with
axial lookups available to both algorithms. Keeping the normalized
CORDIC generators gives a first sampled advantage at $6{,}000$
with standard Toffolis and $7{,}500$ with phase cancellation.
The [earlier packed grid](compiler/packed-table-cost.md) introduced a
[fixed clock for occupied crossings](compiler/packed-pulses.md)
in place of the [static grid](compiler/shared-table-cost.md). These finite
compilers use direct children and substantial workspace. They charge
[bounded-width residue tables](compiler/normalized-masses.md),
[launch logic and reads](compiler/adjacent-launch-cost.md),
[open cells and wedges](compiler/open-cell-cost.md) and
[the extraction wiring](compiler/extraction-cost.md).

The [streaming frontier](compiler/stream-frontier.md) replaces all
but one vertex by edge differences addressed by the seed shapes.
For residue tables, [streaming the products](compiler/stream-masses.md)
reuses the scratch of a single row. A separate
[integer convolution](compiler/fast-log-masses.md) prices distant
contents using an area bound. Its [compact implementation](compiler/compact-log-masses.md)
retains just one extra bit per butterfly.
Both algorithms can use [base-four normalization](compiler/normalized-angles.md)
to reduce the cost of probability rotations.

Two finite particle circuits use [logarithms of squared residues](compiler/gap-logs.md).
The [uniform-rank walk](compiler/uniform-particle.md) samples one side
with dyadic weights and corrects the overlap by comparison coins.
The [common-interval walk](compiler/local-particle.md) uses fewer coin
wires and has a literal launch emitter.
For children with a prescribed right tableau the
[projected inverse](compiler/packed-children.md) uses a hook ratio
to set the amplification schedule. This gives a proposed
$\widetilde O(v^{9/4})$ bound at child capacity $v$ under that promise.

Read the [arbitrary-precision exterior circuit](compiler/exterior-resources.md),
[local coordinate and sign circuits](induction/local-circuits.md) and
[carrier and workspace analysis](routing/carrier-resources.md) to check the
interfaces. The [precision rule](routing/finite-resources.md#6-an-explicit-precision-rule)
counts recursive calls separately from local error sources.

The [Lean proof guide](../../lean/README.md) covers the
[exact singleton sweep](../../lean/Fourier/ColumnNetwork.lean), straight-cut
cancellation and the [two signed minor formulas](../../lean/README.md#from-ordered-words-to-a-determinant).
The [signed block proof](../../lean/Fourier/SweepStrip.lean) evaluates the
singleton sweep on signed assignments. The [cell proof](../../lean/Fourier/PhysicalCell.lean)
recovers the compressed matrix from actual Young entries. The
[open rectangle](../../lean/Fourier/OpenEndpoints.lean) implements the
physical suffix on its encoded inputs, with both endpoint registers.
The [singleton instance](../../lean/Fourier/SingletonFourier.lean)
acts on ordinary permutations and yields the full two-index QFT.
The [conditional circuit theorem](../../lean/Fourier/TraceChannel.lean)
includes both diamond-error bounds. Verifying the physical actions of
all compressed batches and producing a uniform circuit with the required
costs remain open in Lean.

## The proof in five steps

1. **Keep both indices at a cut.** Split insertion time into signed runs.
   A horizontal run uses the trivial character and a vertical run uses the
   sign character. The [cut identity](routing/band-grid.md#action-of-a-whole-band-at-a-cut)
   specifies the active word, the exterior permutation and the carrier that
   must be restored. A partial grid can have two nonempty incoming chains.
2. **Cross opposite signs.** The [exterior identity](induction/exterior-lemma.md)
   gives the matrix of one mixed crossing, including the possible extra
   column for a pending hit. The [open cell](routing/band-grid.md#3-crossing-a-rectangle-with-an-open-boundary)
   also needs the matching bit, boundary encodings and phases. Its proposed
   cost is $\widetilde O(\sqrt N)$ in area $N$. For
   [mixed ribbon exchange](induction/routing.md#local-cost-of-a-mixed-exchange)
   the charge depends on the two boundary record counts instead.
3. **Make a short panel cheaper.** For $b$ consecutive letters in area cap
   $N$, paying $\sqrt N$ per letter leaves no slack for repeated recursive
   calls. [Cancel a common prefix](routing/skew-uniform.md#91-canceling-a-prefix-of-the-color-induction)
   of an auxiliary induction and [round its endpoint](routing/skew-uniform.md#92-a-rounded-endpoint-and-all-possible-active-subshapes).
   The new budget $N^{3/10}b^{6/5}$ is $(b/N)^{1/5}$ times the old
   budget $\sqrt N\,b$.
4. **Count every child.** [Carrier transfer](routing/band-routing.md#1-interfaces-and-reseeding)
   calls smaller controlled actions and transforms in both directions.
   [Equations (6) and (7)](routing/three-halves.md#4-closing-the-recursive-cost-without-an-exponent-loss)
   count chunk transfers separately from slab transfers. With a fixed split
   $M$, logarithmic scale $t$ and $J=t^{30}$ slabs, the child fraction is
   bounded by a constant times $M^{-1/5}+M^{4/5}/t$. Choose $M$ first,
   then a fixed base threshold. The proof uses one precision budget at the
   root and keeps recursive extractions outside local amplification.
   The [finite-gate variant](routing/finite-resources.md#4-a-public-schedule-with-fixed-constants)
   takes $J=2^{820}t^{25}$ and gives explicit contraction constants.
   The [newer recurrence](routing/slab-free.md#6-an-explicit-contraction-and-error-budget)
   replaces slabs with ranked widths and charges both whole-word output actions.
5. **Separate the improvement for short intervals.** The preceding steps
   suffice for the proposed $\widetilde O(n^{3/2})$ count. [Binary refinement](routing/skew-uniform.md#10-binary-refinement-of-the-rounded-endpoint)
   gives the stronger $\widetilde O(N^{1/4}b^{5/4})$ interval estimate by
   charging for the changing number of corners. Both estimates give
   exponent $3/2$ when $b$ is proportional to $N$.

## What is still missing

**Compilation.** The [exterior compiler](compiler/exterior-compiler.md) covers
a local interlacing transform, including arithmetic, synthesized rotations,
amplification and cleanup. The executable uses binary64 public angles and
accepts up to 48 angle bits. The [resource records](../../data/exterior_compile_audit.json)
include a five-mode example with 652,542,904,114 gates at requested error
$10^{-3}$. The proof uses a separate integer-moment calculation for
arbitrary precision. The executable has yet to integrate that calculation,
the tableau encodings, boundary phases and recursive schedule.

**A smaller exponent.** The current balanced grid pays about $\sqrt n$
per mixed cell across order $n$ padded cells, up to logarithms. The
[rounded target](routing/rounded-target.md) asks for a clean
$\widetilde O(K^{3-\Delta})$ circuit for some fixed $\Delta>0$ on
$O(K)$ runs per axis in area $O(K^2)$. The two exterior shapes obey the
rounding promises there. Intermediate shapes can have many corners.
Both incoming chains and hit data must remain coherent. This is a sufficient
target under the other [elongated-band assumptions](routing/skinny-bands.md).
The [local access calculation](routing/skinny-bands.md#1-scales) uses
per-block hit counts. Rescanning the entire matching table at each crossing
would exceed the claimed access budget.

[Collective highest-weight resets](routing/collective-reset.md) give a
subcubic way to read the terminal shape on a closed grid. Four closed
transforms suffice for an open rectangle. A
[two-pass preparation](routing/seed-split.md) saves a power on the last
strip and leaves a coherent change of the old boundary state open.
The [subset register lower bound](routing/seed-cell-obstruction.md)
explains a limitation of the direct inverse sweep. A separate
[physical Bell state construction](routing/physical-bell.md) addresses
reversing a representation leg.
The [rounded seed reduction](routing/rounded-seed.md) uses this
construction to round both endpoints of a short path. It gives a
conditional saving for paths made of localized segments.
For a rectangle, a [Bell pair on the missing boxes](routing/rectangle-residual.md)
also gives a [bound in terms of added area](routing/rectangle-mass.md).
The [joint recursion](routing/joint-seed.md) treats arbitrary paths
with a growing number of endpoint plateaus, using just one recursive
call per level. The [determinant reduction](routing/determinant-seed.md)
gives endpoints differing by a full rectangle. The two
[path-dependent phases cancel](routing/joint-seed.md#6-a-sufficient-fast-circuit-on-the-paths-alone),
leaving a sufficient transform on the paths alone. A
[split into occupied and empty sites](routing/joint-seed.md#8-full-plateau-count-with-nearly-full-and-nearly-empty-columns)
saves a power at the full plateau count when the carrier columns
are close enough to full or empty. The general case remains open.

[Joining two passes](routing/pass-fusion.md) removes a block of
rows and combines the remaining H strips before converting them.
[Closure near a reference shape](routing/mixed-closure.md) handles
the mixed path, including a family with balanced columns and
unequal plateau heights. A [sparse pass](routing/sparse-pass.md)
saves a power when the horizontal carrier is thin enough.
For the equal-height staircase, [hit counts](routing/hit-expectation.md)
limit how quickly a fixed reference can reduce the area.
The [multiplicity rank](routing/balanced-rank.md) also limits
adaptive splitting into separately priced path segments.

The [colored matching kernel](routing/color-kernel.md) uses both
tail actions to reduce the entire descent to one normalized map on
copies. [Content operators](routing/colored-jm.md) give an alternative
formula for a prescribed set of hits. [Reading a cut](routing/color-spectral.md)
and reflecting about the valid image are possible under the Bell
and reset hypotheses. The [color multiplicities](routing/color-rank.md)
remain large and [projecting independent squares](routing/color-overlap.md)
has exponentially small overlap on the balanced family.

For the paired LR version, [two polar factors](routing/color-polar.md)
give the whole isometry directly. The equal-count block has
[full rank](routing/color-tree.md) but condition number
$\exp(\Theta(m\log k))$ even on the balanced carrier. A
[collective rotation](routing/color-pulse.md) instead extracts one
color with its exact normalization. For [two matched rectangular
carriers](routing/color-hahn.md) an exterior Hahn transform gives
a fast circuit from compact labels. A fast circuit on the general
input copies is open.

The [rectangle pair filters](routing/color-tiles.md) apply to
arbitrary determinant endpoints, including overlapping tiles.
[Two independent squares](routing/color-pair.md) admit a reduction
for every V type to a scalar spherical function, with a continuous
coordinate change still open. A [four-site probability test](routing/color-braid.md)
excludes one natural way of chaining local unitary completions.
The [rotating-frame construction](routing/color-flag.md#4-a-fixed-gate-at-each-band-by-rotating-the-tail)
keeps a quantum memory. Its fixed normalized gate (13) is a
synthesis target. For one fresh letter and distinct row lengths,
[erasing its position](routing/color-flag.md#erasing-one-marked-position)
implements the final count transfer in $\widetilde O(q^{7/4})$
gates.

For growing $t$ and a growing number of destinations, the
[many-destination spin formula](routing/color-spherical.md)
solves the last transfer (15) with one old plateau.
The [harmonic construction](routing/color-harmonic.md) gives
$\widetilde O(qt)$ gates in physical words, including an arbitrary
slot index, and a [direct signed seed](routing/color-harmonic.md#5-consuming-the-actual-column-reading-path)
in quasilinear cost including the old array. For many different
old row lengths, [symmetric powers and their duals](routing/color-symmetric.md)
also admit a quasilinear last count transfer. Both constructions
leave general multiplicity mixing open. [Two old plateaus](routing/color-mixing.md)
already give orthogonal inputs whose separately normalized raw
outputs have overlap tending to one.

For unrestricted $S_n$ a [different reduction](routing/color-quasilinear.md)
preserves the exponent down to one. It carries signed words up a
balanced tree and reads the tableau only at the root. A signed
word reset and the embedding for one shape with logarithmically
many bands remain open.

The [pure reset reduction](routing/word-super.md) confines mixed
signs to the root under two one-sign gate bounds. A different
[collective transfer](routing/word-bath.md) pads two rectangular
arms and gives a logarithmic number of mixed evolutions under a
single explicit Hamiltonian. Its gate cost remains open. The
[two involutions](routing/word-roof.md#6-a-different-pair-of-targets-for-the-full-transform)
give a route using a permutation-register exchange and one fixed
matching. A [volume lower bound](routing/word-alternate.md)
excludes quasilinear schedules for a restricted class of normalized
permutation Hamiltonians, leaving unrestricted circuits open.

Using the [complement](routing/open-window.md) and [open rounding](routing/open-round.md),
the [compressed virtual sweep](routing/grid-fuse.md) gives a proposed
$\widetilde O(K^2+KD(D/K^2)^{1/6})$ cost when $D$ caps the
active length per axis in the chosen encoding. At $D=O(K^{3/2})$ this is
$\widetilde O(K^{29/12})$. A half-filled grid can still have
$D=\Theta(K^2)$ in either encoding, leaving a cubic cost.
When the terminal diagram fits in an $O(K)$-side square,
[bounded-side rounding](routing/boxed.md) improves the power to
$1/4$, giving $\widetilde O(K^{19/8})$ at $D=K^{3/2}$.

## Progress toward quasilinear cost

The [equal-frequency word reduction](routing/uniform-words.md)
uses at most nine calls per binary merge to a single one-sided
signed word transform or its adjoint. An explicit input with a
known tableau lets the circuit use any coherent multiplicity
basis. [Reusing partly filled letters](routing/word-refill.md)
gives length $2m+O(\sqrt m)$ with $\lfloor\sqrt m\rfloor+2$
names per sign at a merge of size $m$. The full two-index QFT
inherits the exponent of this word circuit. The
[binary mask version](routing/uniform-words.md#6-a-bounded-height-first-factor-and-two-kinds-of-binary-mask)
uses two-row and balanced-hook couplings. By [choosing both cuts
together](routing/uniform-words.md#7-the-smallest-alphabet-by-choosing-both-cuts-together)
the first factor needs at most $\lfloor\sqrt m\rfloor$ rows.
Quasilinear synthesis remains open.

[Sorting the hidden tableau](routing/tableau-reset.md) cleans up
a copied Young index without choosing a basis for any repeated
representation. The construction uses $O(N\log^2(2N))$ block
exchanges on $N$ positions. A square needs at least order
$\sqrt N$ parallel rounds with constant direct overlaps, so a
new full-word scan per round still costs too much.

The [exchange schedule](routing/content-pulses.md) implements
both label readout and cleanup in polylogarithmic integrated
time **if many pair exchanges can run simultaneously at unit
strength per pair**. Its control list has quasilinear length.
After readout, [two scalar phases per crossing](routing/cut-phase-pair.md)
suffice. All correction angles together cost quasilinear gates.
The cost of compiling the collective evolutions into elementary
gates remains open.

In a binary induction tree, the [physical multiplicity code](routing/tree-intertwiner.md)
keeps the new copy records at a size-$s$ node in $O(s)$ qubits,
including the padding to fixed carriers of area $\Theta(s\log(2s))$.
The tree retains $O(n\log(2n))$ qubits of copy data in total.
This excludes temporary work inside the word transforms.

Within the three-halves algorithm, [signed strip preparation](induction/strip-fast.md)
now has a proposed $\widetilde O(H)$ circuit for any $H$ boxes,
including the inverse on the signed subspace. The deletion schedule
uses a martingale to allocate attempts and conditionally erases the
random registers. With harmonic length capacities this reduces all
conversions in an ordinary grid or panel frame to $\widetilde O(b)$.
The interior mixed cells still pay for the corner list at each crossing.

[Routing by a conserved count](routing/defect-routing.md) skips entire
regions of a signed grid while preserving superpositions of hit locations.
For an open grid the count is the remaining hits plus the overlap of
the two chains in each row, counted with multiplicity. A bounded count
gives $K^{2+o(1)}$ gates at inverse-polynomial error, even for $K$
long strips on each side. The initial full grid has count $n$.

For a closed $K$-by-$K$ grid with **every margin $K/2$**, the
[change of split on pairs](routing/pair-polar.md) converts each
pair of V runs to one long and one short run on suitable
representation sectors. If the paired types are
$(2^{e_i},1^{K-2e_i})$ with $\sum_i e_i\le E$, the proposed
clean cost is $\widetilde O(K^2+KE)$, including coherent
identification of the sectors. It uses a [frontier indexed from
both ends](routing/two-ends.md). At $E=O(K)$ this is quasilinear
in area. Some terminal shapes force quadratic charge even with
arbitrary run lengths, so this does not improve the unrestricted
QFT exponent.

For a rectangle of even area $m$ and height $p$ no larger than
its width, the [compact mixed-spin carry](spin/shifted-readout.md)
gives a gate bound of $m\,\operatorname{poly}(p,\log((m+2)/\epsilon))$.
The [joint raising circuit](spin/row-inverse.md) costs
$\widetilde O(mp^3)$ on explicit colors. Its use at the endpoint
can also [stay in compact coordinates](spin/shifted-readout.md#an-endpoint-using-only-compact-registers)
at cost polynomial in $p$ and the logarithms. At even height the
[full physical Clifford swap](spin/triangular-gauge.md) takes one
forward and one inverse conversion plus $\widetilde O(m)$ gates.
This gives quasilinear cost for polylogarithmic heights. At
$p=\Theta(\sqrt m)$ the explicit raising circuit's estimate is
$\widetilde O(m^{5/2})$. The unrestricted QFT exponent remains
unchanged. The [prime cyclic clock](spin/one-sided-clock.md)
is an independent unrestricted reduction to one fixed involution
in Young coordinates. A fast implementation remains open.

The [Hecke construction](reductions/hecke-uniform.md) acts on
**all permutations** in quasilinear gates for a relative change
of parameter from zero to $|t|\le c/n$, for an absolute small $c$.
It uses a [time-dependent simulation](reductions/shared-partition.md)
with polylogarithmic interaction size. To get the ordinary transform
from this result one still needs an absolute transform somewhere
in reach of the circuit. The [rectangle construction](reductions/hecke-carrier.md)
would convert $4(\lfloor\log_2 n\rfloor+1)+1$ relative calls at
sizes $n,2n$ and $t=-\Theta(\log(n/\epsilon))$ into a full QFT.
It handles the [signed RSK endpoint](reductions/hecke-crystal.md)
using those same calls. A [precision variant](reductions/hecke-accuracy.md)
needs only constant error at size $2n$, with more repetitions,
and permits an arbitrary basis on the second index. Quasilinear
transport to this parameter remains open.

There is also a [direct QR formula](reductions/endpoint-fusion.md)
for the signed endpoint $F_n(0)^T C_n$ on permutation words.
It uses weighted transpositions on both sides. The
[short QR circuit](reductions/endpoint-window.md) takes quasilinear
gates through time $1/(96n^2)$. Reaching error $1/4$ requires
time at least $(\log 2)/2$, beyond the first Taylor series.
A different [fixed-pair reduction](reductions/endpoint-pair.md)
needs only two column readings of the same public shape per scale
and allows arbitrary bases of the multiplicities. The missing
step is an efficient word-to-word intertwiner on that subspace.
The unrestricted gate bound remains $\widetilde O(n^{3/2})$.

A [three-letter test](reductions/hecke-sign.md)
shows that continuing by the same interaction bounds on either or
both ends requires a budget growing as $nT$ through parameter $T$
at fixed arity. A [finite motion test](reductions/hecke-motion.md#5-all-the-way-to-the-crystal-endpoint)
also rules out any permutation-preserving evolution with the same
polylogarithmic arity and integrated budget at the endpoint, even
after [changing the prefix basis](reductions/hecke-digits.md).
These are limits of the simulation model. On [fat hooks](reductions/hecke-hooks.md) of
polylogarithmic Durfee size, an absolute quasilinear circuit
works over the entire real parameter range.

## Which inputs get a faster transform?

| Promise | Proposed gate count | What is controlled |
| --- | --- | --- |
| [Small displacement](growth/bandwidth.md) | $\widetilde O(n(b+1)^4)$ | Every input permutation moves each point by at most $b$. Crossings of block boundaries are allowed. |
| [Small residual diagram](growth/core.md) | $\widetilde O(n\sqrt{R+1})$ | Delete a fixed number of top rows and left columns. At most $R$ boxes remain. The inverse works on all such labels, the forward transform on their preimage. |
| [Row and column cover](routing/cover.md) | $nd\,n^{o(1)}$ at inverse-polynomial error | The diagram can be covered by $d$ rows and columns combined. Includes both indices and a separate skew action guarantee. |
| [Prefix extension](growth/fourier-extension.md) | $\widetilde O(n)$ | Start in the Fourier basis on $m$ letters. The added points are fixed in the permutation basis. |

The first two bounds are quasilinear for polylogarithmic $b$ or $R$,
respectively. Neither promise covers all inputs. The
[alternative reductions](alternatives.md) explain the scope of the crossed
transform, spin, matching and lower-bound results.

## Checks

From the repository root, the commands below check the recurrence and cuts,
the local compiler, and the new finite-precision and workspace arguments,
respectively.

```sh
uv run --no-sync python -m experiments.slab_sensitivity
uv run --no-sync pytest -q tests/test_slab_*.py tests/test_packed_frontier.py tests/test_staircase_*.py tests/test_balanced_box_launch.py
uv run pytest -q tests/test_color_cut.py tests/test_band_grid.py tests/test_skew_uniform.py \
  tests/test_three_halves.py tests/test_open_round.py tests/test_rounded_target.py
uv run pytest -q tests/test_exterior_*.py tests/test_audit_*.py
uv run pytest -q tests/test_three_halves_resources.py tests/test_carrier_resources.py \
  tests/test_exterior_resources.py tests/test_local_circuits.py
uv run --no-sync pytest -q tests/test_gap_logs.py tests/test_axial_lookup.py \
  tests/test_local_particle.py tests/test_uniform_particle.py \
  tests/test_packed_children.py tests/test_seed_walk_cost.py
```

The checks compare small representation matrices, track leakage and test
integer capacity and recurrence inequalities. The [compiler reproduction
instructions](compiler/exterior-compiler.md#reproduction) explain how to
replay saved gate costs. These checks leave the general proof and full
circuit integration open to review.

## Index by question

### How does induction become a grid?

- **Batch insertions.** [Time cuts](induction/time-cuts.md),
  [signed Pieri induction](induction/batched-induction.md),
  [rectangular windows](induction/rectangle-batch.md).
- **Implement exchanges.** [Exterior lemma](induction/exterior-lemma.md),
  [two-dimensional batching](induction/two-dimensional.md),
  [panel routing](induction/routing.md).
- **Prepare signed chains.** [Chain oracle](induction/chain-oracle.md),
  [skew batching](induction/skew-batching.md),
  [calendar](induction/skew-calendar.md),
  [short chains](induction/skew-short-chains.md),
  [quasilinear conversion for all strips](induction/strip-fast.md).
- **Compile the exterior transform.** [Circuit](compiler/exterior-compiler.md),
  [angles](compiler/exterior-angle-compiler.md),
  [mass arithmetic](compiler/exterior-mass-compiler.md),
  [antisymmetry](compiler/exterior-wedge-compiler.md).

### Where does the exponent come from?

- **Earlier bounds.** [Band grid](routing/band-grid.md),
  [band routing](routing/band-routing.md),
  [five-thirds audit](routing/five-thirds-audit.md),
  [growing bands](routing/growing-bands.md),
  [skew action](routing/skew-action.md).
- **Limits of local changes.** [Grid obstruction](routing/grid-obstruction.md),
  [mixing](routing/mixing-grid.md), [stripe barrier](routing/stripe-barrier.md),
  [thin tiles](routing/thin-tiles.md), [batching costs](routing/below-three-halves.md),
  [elongated bands](routing/skinny-bands.md).
- **Short intervals and the recurrence.** [Collective spin](routing/square-batch.md),
  [uniform interval action](routing/skew-uniform.md),
  [bounded-side action and open grid](routing/boxed.md),
  [three-halves recurrence](routing/three-halves.md).
- **Route panels.** [Near rectangles, holes and saturated row cuts](routing/ribbon-fuse.md),
  [dense list against any word](routing/single-hole.md).
- **Open rectangles.** [Complement](routing/open-window.md),
  [rounding](routing/open-round.md), [compressed virtual sweep](routing/grid-fuse.md),
  [positive cut slacks and batched moment queries](routing/dense-flow.md),
  [exact factorization at tight cuts](routing/partial-dual.md),
  [tracking particles and holes in separate runs](routing/two-ends.md),
  [all pair multiplicities and output spin transport](routing/paired-compression.md),
  [paired square output frame](routing/dense-carrier.md),
  [sufficient target](routing/rounded-target.md).

### What can be done with a promise on the input?

- **Grow tableaux.** [Square sampler](growth/square-sampler.md),
  [characteristics](growth/tableau-characteristics.md),
  [sparse tableaux](growth/sparse-tableau.md),
  [Plancherel paths](growth/plancherel-path.md),
  [prefix extension](growth/fourier-extension.md).
- **Restrict permutations.** [Skew matrix units](growth/skew-unit.md),
  [Young subgroups](growth/young-subgroup-extension.md),
  [tilted blocks](growth/tilted-blocks.md), [bandwidth](growth/bandwidth.md).
- **Restrict diagrams.** [Hook recursion](growth/hook-recursion.md),
  [residual boxes](growth/core.md), [cover-sensitive recursion](routing/cover.md).

### Can a whole square be factored?

- **Represent the square.** [Duality](recoupling/square-duality.md),
  [Gaussian tests](recoupling/square-gaussian.md),
  [panels](recoupling/square-panel.md),
  [recoupling](recoupling/square-recoupling.md),
  [shared hits and two independent multiplicity maps](routing/recursive-frames.md),
  [trees](recoupling/recoupling-tree.md),
  [generator limits](recoupling/generator-barrier.md).
- **Solve special crossed transforms.** [Pieri](recoupling/crossed-pieri.md),
  [spectral description](recoupling/crossed-spectral.md),
  [Hahn factors](recoupling/crossed-hahn.md),
  [Hahn circuit](recoupling/hahn-circuit.md).
- **Add a box.** [Channels](marks/box-channels.md),
  [closure](marks/box-closure.md), [conditioning](marks/box-conditioning.md),
  [decoder](marks/box-decoder.md), [input](marks/box-input.md),
  [output](marks/box-output.md), [hooks](marks/box-hook.md),
  [walk](marks/box-walk.md), [balanced rectangles](marks/box-balanced.md).
- **Track copies.** [Mark transport](marks/mark-transport.md),
  [continuous height](marks/mark-continuation.md),
  [companion](marks/mark-companion.md), [strip Gram matrix](marks/strip-gram.md).

### Which other operations would suffice?

- **Kronecker and phase reductions.** [One-sided coupling](reductions/one-sided.md),
  [rectangles](reductions/rectangular-kronecker.md), [spin](reductions/kronecker-spin.md),
  [square mask](reductions/square-mask.md), [mask phase](reductions/mask-phase.md),
  [exchanges](reductions/exchange-phase.md), [branches](reductions/phase-branches.md),
  [point hooks](reductions/point-hook.md).
- **Spin exchanges.** [Phase](spin/spin-phase.md), [padding](spin/spin-padding.md),
  [windows](spin/spin-window.md), [mixed spin](spin/mixed-spin.md),
  [square spin transfer](spin/square-spin.md), [sparse shifted frame](spin/square-frame.md),
  [rectangular spin transfer](spin/rectangle-spin.md),
  [terminal exchange](spin/terminal-exchange.md), [hook batching](spin/hook-batch.md).
- **Fixed Clifford swap.** [Odd degrees and cycles](spin/swap-degrees.md),
  [prefix displacement and insertion weight](spin/swap-words.md),
  [two-row copy transfer](spin/two-row-swap.md),
  [two-row carry](spin/two-row-converter.md),
  [higher-row carry](spin/higher-carry.md),
  [cost of the dense carry](spin/carry-cost.md),
  [triangular copy axes and ordered raising product](spin/triangular-gauge.md),
  [two-color success limit](spin/pair-filter.md),
  [collective exterior row walk](spin/row-walk.md),
  [clean joint rows by graph reflection](spin/row-inverse.md),
  [exact loss from omitting colors](spin/row-incidence.md),
  [gap and precision tradeoff on the row input](spin/row-gap.md),
  [polynomial-height carry and terminal cleanup](spin/shifted-readout.md),
  [thin spin couplings and exact shape support](spin/thin-coupling.md),
  [cost of materializing intermediate carries](spin/stream-bound.md),
  [full two-row swap](spin/two-row-full-swap.md),
  [terminal corner circuit](spin/corner-swap.md),
  [full swap and copy gauge](spin/swap-gauge.md),
  [traced corner products](spin/corner-blades.md),
  [faster alignment and restricted query bounds](spin/fast-alignment.md).
- **Clifford products.** [Blade group](spin/blade-group.md),
  [weak readout](spin/blade-weak.md), [joint product](spin/blade-joint.md),
  [correction](spin/blade-correction.md), [binary phase criterion](spin/binary-clock.md),
  [prime cyclic clock](spin/one-sided-clock.md).
- **Vacuum tests.** [Coherence](spin/vacuum-coherence.md),
  [radial symmetry](spin/vacuum-radial.md), [response](spin/vacuum-response.md),
  [synthesis](spin/vacuum-synthesis.md).
- **Central threshold.** [Geometry](matching/threshold-geometry.md),
  [coherence](matching/threshold-coherence.md), [dominoes](matching/threshold-domino.md),
  [frontier](matching/threshold-frontier.md), [walk](matching/threshold-walk.md),
  [marked matchings](matching/matching-marks.md).
- **Deformation.** [Hecke interpolation](reductions/hecke-barrier.md),
  [short dense evolution](reductions/mean-field.md),
  [shared partitions](reductions/shared-partition.md),
  [coherent repair](reductions/sparse-repair.md),
  [local logarithm](reductions/hecke-packets.md),
  [uniform transport and Taylor radius](reductions/hecke-uniform.md),
  [signed Hecke induction and fat hooks](reductions/hecke-hooks.md),
  [simultaneous prefix circuit](reductions/hecke-digits.md).
- **Crystal endpoint.** [Operator error and signs](reductions/hecke-crystal.md),
  [reversible RSK in three halves](reductions/hecke-rsk.md),
  [full QFT from the endpoint](reductions/hecke-carrier.md),
  [constant-error rectangle calls](reductions/hecke-accuracy.md),
  [direct polar and QR factorizations](reductions/endpoint-fusion.md),
  [short QR circuit and prefix constraints](reductions/endpoint-window.md),
  [transpose and signed shuffles](reductions/endpoint-word.md),
  [singular recording factors and frame bounds](reductions/endpoint-gauge.md),
  [one fixed pair of column readings](reductions/endpoint-pair.md).
- **Continuation tests.** [Prefix fluctuations](reductions/hecke-arity.md),
  [last-letter ranks](reductions/hecke-rank.md),
  [terminal dependence](reductions/hecke-tail.md),
  [two-sided sign test](reductions/hecke-sign.md),
  [arbitrary bases within each shape](reductions/hecke-shapes.md),
  [finite motion bound](reductions/hecke-motion.md).
- **Limits and error models.** [Young light cones and depth](reductions/young-cones.md),
  [all-size constant-error lower bound and lookup reduction](reductions/young-lookup.md),
  [compression by sparse parities](reductions/young-hash.md),
  [all-size lower bound for the exact transform](reductions/young-batch.md),
  [signed matching tensors](reductions/young-matching.md),
  [simultaneous reads of fixed tables](reductions/young-static.md),
  [constant-error translation reduction](reductions/young-translate.md),
  [two-qubit gate counts](reductions/young-flow.md),
  [bounds on size intervals](reductions/young-predictor.md),
  [T and Hadamard counts](reductions/young-parities.md),
  [routing lower bounds](reductions/routing-lower.md),
  [robust routing](reductions/robust-routing.md),
  [averaged error](reductions/average-upgrade.md).
