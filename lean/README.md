# Lean verification of the Young QFT

## Current manuscript

The goal for [Theorem 1.1](../docs/qft/hexagon/main.tex) is
[`Staircase.MainTheorem`](Fourier/StaircaseTheorem.lean).
**The proof is conditional.** The current reduction is
[`Staircase.Physical.main`](Fourier/StaircaseFourierCompiler.lean).
Given one finite [program](Fourier/StaircaseMachine.lean), a common
resource bound and the prescribed local witnesses for its calls,
Lean derives the theorem for every size and precision. This specializes
[the earlier reduction](Fourier/StaircaseReduction.lean) by deriving the
recursive expansions from permutation, Fourier and exchange circuits.
The [remaining hypotheses](#what-is-still-conditional) include substantive
parts of the construction.

For $n\ge 1$, $0<\epsilon\le 1/2$, write $p=\lceil\log_2(1/\epsilon)\rceil$
and $D=2+\lceil\log_2(n+1)\rceil+p$. The conclusion gives one emitted
Clifford+$T$ circuit with $O(n^{3/2}D^7)$ gates and $O(nD^6)$ qubits,
generated in $n^{3/2}\operatorname{poly}(D)$ time. The program receives
only $n,p$. [Fixed registers](Fourier/StaircaseFixed.lean) encode a
one-line permutation and the two tableaux. For both directions the
operator error on clean inputs is at most $\epsilon/2$ and the diamond
error after discarding scratch is at most $\epsilon$.

The following parts of the proof are checked.

* [Public child lists](Fourier/StaircaseWeightSchedule.lean) determine
  the induction order. [Resource accounting](Fourier/StaircaseCharges.lean)
  uses the $39/40$ contraction, charges each inverse occurrence and
  takes the maximum over sibling reservations. The [precision bound](Fourier/StaircasePrecision.lean)
  allows $16000 n^{3/2}$ calls. [Substitution](Fourier/StaircaseBody.lean)
  preserves the order of the actual emitted gates.
* The [staircase cut](Fourier/StaircaseWeightRegions.lean) has a signed
  promise on each side of the pivot. The [local pivot](Fourier/StaircaseWeightLocal.lean)
  and [run signs](Fourier/StaircaseWeightRuns.lean) identify the actions
  on physical intervals. [Routing](Fourier/StaircaseRoutingBody.lean)
  accepts a certified schedule and a bound for each event on its input.
* The [permutation circuit](Fourier/StaircaseBisectProgram.lean)
  computes and erases the control bits for the whole Beneš network.
  The [source bound](Fourier/StaircaseBisectCore.lean) is
  $2+14Cb\,\mathrm{sizeBits}(n)^5$ Boolean instructions for width $b$,
  given [array lookup and comparison](Fourier/StaircaseBisectDoubling.lean)
  at rate $C$. The [switch count](Fourier/StaircaseBisectLength.lean)
  includes inverse operations and the small exchanges expanded in place.
  The [controlled tableau switches](Fourier/StaircaseSwitchTableau.lean)
  take a one-qubit synthesis routine as a parameter.
* The [direct exchange](Fourier/StaircaseDirectLeaf.lean) handles two
  public lengths $x,y$ and a coherent enable wire in either direction.
  Its $xy$ switches share a single scratch allocation. The [gate and
  qubit estimates](Fourier/StaircaseDirectCost.lean) cover both leaf
  tests, $b^8\le N^3$ and $b<2^{70}$, for $b=x+y$. This step still
  requires the classical run, its time bound and the endpoint encodings.

### Compressed Fourier and exchange

* [`Sweep.band_fourier`](Fourier/StaircaseSweepBandFourier.lean) proves
  the ideal Fourier identity for $n\le b$ and $2^{70}\le b$, with one
  operation per band pair and a blank saved file at the end. The
  [count](Fourier/StaircaseSweepCount.lean) and [padded schedule](Fourier/StaircaseSweepRate.lean)
  bound the number of cells and the charge for each packet. The
  [physical region theorem](Fourier/StaircaseSweepRegionCircuit.lean)
  sums errors and lengths over the actual list of meetings, given
  shared implementations and the final permutation of addresses.
* [Strip expansion](Fourier/StaircaseStripTableau.lean) writes signed
  contents in tableau order. The [box circuit](Fourier/StaircaseStripBoxBridge.lean)
  converts them to one-based coordinates and clears the content tape.
  Its inverse compresses the tableau superposition. Both use a supplied
  table of upper-shape corners. The [bounds](Fourier/StaircaseStripBoxRates.lean)
  include the table, arithmetic and scratch. [Recursive slots](Fourier/StaircaseStripBoxSlot.lean)
  require the endpoint images and the generator trace.
* The [exterior circuit](Fourier/StaircaseCauchyDynamic.lean) takes a
  retained coordinate and rank record. Its fixed gate list includes
  mass-table construction, both particle launches, amplification and
  reversal of temporary computations. The [square case](Fourier/StaircaseCauchySquare.lean)
  adds an unoccupied mode and bounds the leakage after translation.
  [Both kinds](Fourier/StaircaseCauchyMixed.lean) may occur in one
  superposition. These circuit results take a one-qubit synthesis
  routine as a parameter.
* [`Port.Lists.action`](Fourier/StaircasePortListAction.lean)
  starts from an occupation mask, one orientation bit and two
  independent lists of column heights and multiplicities. The
  [common refinement](Fourier/StaircaseCauchyRunJob.lean),
  [corner coordinates](Fourier/StaircaseCauchyGeometry.lean),
  [phase tables](Fourier/StaircaseCauchyParity.lean) and
  [seed conversion](Fourier/StaircasePortPlace.lean) are computed
  and erased inside one public word. The error includes every
  temporary register. With capacity $K$ and local precision $D$,
  the [crossing](Fourier/StaircasePortListCost.lean) takes
  $O(KD^7)$ gates and $O(KD^5)$ wires for a fixed synthesis routine.
* A [moving sweep](Fourier/StaircaseSweepMobile.lean) keeps one
  diagram in the processor bank. It makes exactly $2rq$ edge moves
  for $rq$ crossings, including the return to the public vertex.
  [The error proof](Fourier/StaircaseSweepMobileError.lean) works
  on arbitrary superpositions. The [cache update](Fourier/StaircaseCauchyMoveStrip.lean)
  uses signed row intervals in both directions. Both
  [horizontal](Fourier/StaircaseCauchyMoveHorizontal.lean) and
  [vertical](Fourier/StaircaseCauchyMoveVertical.lean) strips admit
  short interval lists. On a [single tape](Fourier/StaircasePortCache.lean)
  with both signed edge descriptions present, writing the next
  diagram and clearing the previous one together cost at most
  $40000KD^3$ gates and $700KD^3$ qubits. The two diagram banks
  exchange roles and both edge descriptions remain unchanged. A
  [canonical encoding](Fourier/StaircasePortCanonical.lean) works
  for every bounded diagram at both the edge and the crossing.
* [Endpoint scans](Fourier/StaircaseEndFinal.lean) compute the strip
  queries from a moving diagram and clear the temporary data. The
  [shared circuit](Fourier/StaircaseEndTogether.lean) uses one list of
  sampling, lookup and movement instructions across all exterior labels,
  given joint controls for six deterministic conversions. The
  [outside encoding](Fourier/StaircaseMeetingRequested.lean) reduces
  the changes of singleton addresses to three box conversions, an
  exterior address list and generic array operations. The final
  [relisting](Fourier/StaircaseMeetingRelist.lean) costs zero gates.
* The [signed region](Fourier/StaircaseEndRegion.lean) uses one bank
  for all meetings. The [per-file construction](Fourier/StaircaseFourierScanFiles.lean)
  checks the actual lists and bounds their lengths. At local width $b$,
  each cell costs $O(\sqrt b D^7)$ and each [occurrence of a letter](Fourier/StaircaseEndPrice.lean)
  costs $O(\sqrt b D^6)$. The latter saves the factor of $D$ needed
  when a letter recurs at several ranks. With [the stated bounds](Fourier/StaircaseFourierScanPrice.lean)
  on scratch and joint controls, [summing over the rectangles](Fourier/StaircaseFourierPrice.lean)
  gives $O(b^{3/2}D^7)$ gates and the shared bank uses $O(bD^6)$
  qubits. This is a bound on each file's list before public routing.
* The [routing circuit](Fourier/StaircaseFourierResidentRun.lean)
  moves records while the processor stays in place and may be
  entangled with them. The [schedule bound](Fourier/StaircaseFourierTimer.lean)
  includes padding, both gathers and cleanup. [Instruction matching](Fourier/StaircaseFourierStream.lean)
  reduces the comparison with a file's list to the action of one gate
  or an idle block on encoded basis states. Given such a schedule,
  [`Dispatch.correct`](Fourier/StaircaseFourierDispatch.lean) gives
  one word on the superposition of all files. Its error bound has no
  factor counting the files.
* The [index-change circuit](Fourier/StaircaseFourierIndexPair.lean)
  prepares and unprepares factorial digits around the child calls
  and a reversible change of labels. For a [single band save](Fourier/StaircaseFourierSaveBand.lean),
  Lean verifies the isometry at each partial file, proves the next
  destination is blank on the supported branches and identifies the
  result of swapping in the extracted tableau index. The physical
  layout of the whole sequence remains open.
  The [rank budget](Fourier/StaircaseFourierIndexBudget.lean)
  counts both preparations and every child. The [output identity](Fourier/StaircaseFourierOutput.lean)
  restores the blank file after both tableau actions.
  [Forward and inverse requests](Fourier/StaircaseFourierRequest.lean)
  combine two scheduled regions, three sequences of index changes
  and the two final permutations, given the matching layouts and
  machine traces.
* The [large exchange](Fourier/StaircaseActiveExpansion.lean) uses
  an inverse rectangular walk, a secondary stage, pending signs and
  swaps, and a forward walk. The [active-cell compiler](Fourier/StaircaseActiveCompiler.lean)
  reduces each conversion to bounded array primitives. The
  [reduced-length controls](Fourier/StaircaseActiveControlCost.lean)
  count the active entries before the secondary stage and erase the
  results afterward. Their [placement](Fourier/StaircaseActiveInset.lean)
  and [incremental budget](Fourier/StaircaseFourierCount.lean) include
  the extra wires and avoid charging retained parent data twice.

### What is still conditional

The generic contracts include rotation synthesis, unsigned word
arithmetic, sorting and batched lookup. They are explicit parameters.
The following work remains even when these primitives are granted.

1. Supply the three local box conversions and the address computation
   in [`Outside.Requested`](Fourier/StaircaseMeetingRequested.lean).
   Construct the profile formats and the six jointly controlled words
   in [`Region.Data`](Fourier/StaircaseEndShared.lean). Separate
   existence proofs for individual labels give no cost bound for a
   single circuit on all of them. The auxiliary tableaux in
   [`Tile.roots`](Fourier/StaircaseSweepCompressed.lean) and
   [`Packet.reference`](Fourier/OpenProduct.lean) still use arbitrary
   choices. A generator needs explicit choices.
2. Build the public tree, event lists and limits in
   [`Dispatch`](Fourier/StaircaseFourierDispatch.lean) and show that
   its processor words implement the file lists. Instantiate the
   [Fourier device](Fourier/StaircaseFourierDevice.lean) with compatible
   save, pivot, restore and permutation layouts. Each recursive call
   must have the required physical input and output images.
3. Finish the ordinary primary and secondary exchange fragments and
   their boundary encodings. The [exchange request](Fourier/StaircaseFourierExchange.lean)
   needs the chronological execution of the resulting region.
4. Supply bounded-width leaves and one finite emitter for all calls,
   including the gate emission traces, termination and generation
   time. The [axiom audit](Audit.lean) verifies the dependencies of the
   implications. It does not establish existence of these inputs.

## Exact transform and earlier grid construction

**The exact mathematical transform is verified for every size.**
[`Fourier.Young.fourier`](Fourier/Canonical.lean) constructs the full
two-index Fourier equivalence over $S_n$, with inversion and Parseval.
Lean supplies the orthogonal representations and proves the dimension
identity, including at $n=0$. [`Grid.Column.run_eq`](Fourier/ColumnNetwork.lean)
factors the transform into a network of individual box crossings, using
only box contents for its local coefficients. The network uses ideal
matrices and makes no claim about the gate cost of a crossing.

**A full signed rectangle has a verified representation formula.**
[OpenEndpoints](Fourier/OpenEndpoints.lean) proves the forward and
inverse sweep identities on the encoded subspaces, even when both
exterior tableaux and the cut are in joint superposition.
[SingletonFourier](Fourier/SingletonFourier.lean) identifies the
unit-capacity case with the full Fourier transform on ordinary
permutations. This specialization uses a quadratic number of cells.

For a single mixed window,
[`pieri_minor`](Fourier/PieriWindow.lean) and
[`vertical_minor`](Fourier/VerticalPieri.lean) compute the sum over
input orders from the two diagrams at each crossing. The determinant
keeps every forced coordinate in its original position. The vertical
case also has an endpoint sign. Both proofs allow a star and arbitrary
window length. [PhysicalCell](Fourier/PhysicalCell.lean) recovers this
matrix from signed vectors in the actual Young representations.
[SweepStrip](Fourier/SweepStrip.lean) computes the signed block action
of the singleton network on arbitrary left inputs and both output
tableaux. [FrontierEnds](Fourier/FrontierEnds.lean) constructs a unitary
between binary tables and pairs of strip chains for opposite signs.

**The ideal grouped grid computes every Fourier amplitude.**
[`grouped_fourier`](Fourier/GridFourier.lean) holds for every legal
public layout, every input size up to its cap, and arbitrary complex
input amplitudes. Every nonblank value of the saved memory has zero
output amplitude. The proof uses the actual row and column characters,
including when exterior matches make holes in the active intervals.
[GridParallel](Fourier/GridParallel.lean) proves that the same public
rounds work on a superposition of sizes and saved files.

**The batched circuit theorem remains conditional.**
[`Tape.Passes.compiled` and `diamond_bounds`](Fourier/GridCompiled.lean)
derive the [finite-resource bounds](../docs/qft/routing/finite-resources.md)
and both diamond-error estimates given local words and their bill.
[GridBits](Fourier/GridBits.lean) encodes the intermediate cuts on at
most $(18b+1)\,\mathrm{sizeBits}(n)+r+a$ wires for $r$ reference bits
and $a$ work bits. The blank terminal bank lets
[GridReadout](Fourier/GridReadout.lean) use an empty final gate list.
Preparing and connecting the intermediate cuts within budget is open.

## Build and inspect

Use [Elan](https://github.com/leanprover/elan) from the repository root.
The project pins Lean and Mathlib to v4.29.0. The first build needs access
to the repositories and Mathlib cache.

```sh
cd lean
lake exe cache get
lake build
```

The default build includes [Audit.lean](Audit.lean). It traverses axiom
dependencies of the declarations in the imported Fourier modules, including
private helpers. It rejects anything beyond `propext`, `Classical.choice` and
`Quot.sound`. It also checks the precision example from §6, the first
non-base width and two bisections. Use `lake env lean Audit.lean` to repeat
the audit. The audit detects unfinished proofs. It does not validate that
the mathematical definitions model the intended circuit.

## The earlier slab theorem

Set $p=\lceil\log_2(1/\epsilon)\rceil$, $T=2+\lceil\log_2(n+1)\rceil$
and $\Lambda=T+p$ for $0<\epsilon\le1/2$. Fix a finite reference register.
The [target](Fourier/Batched.lean) acts on the size, permutation and
reference basis by
$$
 |d,g,r\rangle\longmapsto
 \sum_{\lambda\vdash d}\sum_{P,Q}
 \sqrt{\frac{f^\lambda}{d!}}\,
 \rho_\lambda(g)_{P,Q}\,|d,\lambda,P,Q,r\rangle .
$$
Here $f^\lambda$ counts standard tableaux. The input and output embeddings
specify the clean states in a common ambient space. [Unitary](Fourier/Unitary.lean)
proves that this direct sum is a linear isometric equivalence for any finite
reference. It identifies its columns with the specification used by the
circuit proof. The strongest circuit theorem takes the following
inputs for the same chronological list of operations.

| Required input | What a concrete proof must supply |
| --- | --- |
| [`Billed`](Fourier/Rates.lean) | A nested schedule with a [legal list of children](Fourier/Frames.lean) per frame, correct gate prices, suspended allocations, width and ambient bounds, a polynomial slot cap and [local error allowances](Fourier/Precision.lean). Every physical [step](Fourier/Hybrid.lean) must be a global reversible isometry fixing zero and meet its tolerance on the entire promised subspace. |
| [`Cut.Sectors`](Fourier/SweepCircuit.lean) | For each size and reference label, split the ideal computation into batches. For a batch of width $k$, every matching uses the same prefix circuit. The batch must implement the remaining $k$ sweeps on the encoded basis, including all prefix promises and cleanup. |
| [`LinearOnPromise`](Fourier/Superposition.lean) and [`PhysicalLinear`](Fourier/TraceChannel.lean) | Ideal steps are complex linear on promised subspaces. Each physical step agrees globally with a complex linear isometric equivalence. |

[`Cut.basis_of_slices`](Fourier/SweepCircuit.lean) derives the full
basis computation from these batch tests and ideal linearity. A batch
can span the whole width, so the tests still require a substantive
proof of the action on all of its legal inputs.

The [conclusion](Fourier/Execution.lean) bounds the clean forward error
on every clean input $x$ by $\epsilon\|x\|/2$. On every clean output $y$
the physical inverse has error at most $\epsilon\|y\|/2$. Lean also
bounds frame count, total gate price and peak allocated space. Only ideal
prefix states must satisfy each promise. The physical circuit can carry
leakage into the next operation.

[`DiamondLE`](Fourier/TraceChannel.lean) compares the channels of
the physical and ideal embeddings after discarding work, in both
directions. It quantifies over every finite untouched reference and
every operator $X$ on the enlarged input, including nonpositive
operators. The trace norm is defined by operator duality,
$\|X\|_1=\sup_{\|O\|\le 1}|\operatorname{tr}(OX)|$.
The proof bounds the output difference by $\epsilon\|X\|_1$.
The partial trace sums the diagonal work blocks. When the ideal
embedding appends a clean work state, `discard_clean_map` identifies
its reduced channel with the intended retained output.

## From local costs to total costs

For width $b$, ambient cap $N\le 2n$, and $r\le b^{10}$ padded local
error slots, put $D=T+p+22+\lceil(6/5)\log_2 n\rceil+
\lceil\log_2\max(1,r)\rceil$. The [local hypotheses](Fourier/Rates.lean)
bound gates and suspended qubits by
$$
 A b^{6/5}N^{3/10}t^4J^2D^7,\qquad
 B b^{2/5}N^{3/5}t^4J^2D^6 .
$$
Take $N=b$ for a full grid. The constants $A,B$ must be uniform over
size and precision to obtain asymptotic bounds. With
$I_k=2^{1640}32^k$, Lean derives
$$
 \#\mathrm{frames}\le2^{21}n^{6/5},\qquad
 G\le32(2^{17}A I_7)n^{3/2}T^{54}\Lambda^7,\qquad
 S\le30(2B I_6)nT^{54}\Lambda^6 .
$$
These are loose bounds. The direct cutoff is $2^{4096}$.
They refer to the original recursive slab schedule. The later
[staircase schedule](../docs/qft/routing/slab-free.md) changes the
child list, weights and routing. Its [separate proof](#current-manuscript)
uses the improved logarithmic bound.

* [Layout](Fourier/Layout.lean) proves the floor, ceiling and packing
  inequalities for every width above the cutoff. [Contraction](Fourier/Contraction.lean)
  and [Frames](Fourier/Frames.lean) bound the sum of child weights by
  $31/32$ of the parent. [Resources](Fourier/Resources.lean) charges a
  single counting potential with the root ambient bound. This suffices
  for the gate exponent without a separate work potential.
* The call order in [Rates](Fourier/Rates.lean) requires a child to
  return before its sibling runs. The parent remains live throughout.
  The peak uses a maximum across siblings. Same-width calls spend one
  unit of a decreasing rank. Adjoint and masked occurrences pay separately.
  [FrameOrder](Fourier/FrameOrder.lean) checks the order of recursive
  calls, including the inverse gather after both action calls and the
  save, slab and restore passes. Reversing a billed execution preserves
  its peak and its price under the stated adjoint assumptions.
* [Overhead](Fourier/Overhead.lean) and [Accuracy](Fourier/Accuracy.lean)
  bound the logarithmic factors and prove that $p$ is the least sufficient
  nonnegative precision index. Exact operations contribute to price even
  if they use no error allowance.
* [Observable](Fourier/Observable.lean) bounds the change in a bounded
  observable by $\epsilon\|O\|$, including after ignoring finite workspace,
  for supported sums of dyads of total norm product at most one. This
  requires the hypotheses on the enlarged space for each reference.

## How the exact transform is proved

1. **Construct the generators.** [Contents](Fourier/Contents.lean) models
   standard tableaux as linear extensions of Mathlib Young diagrams.
   [Axial](Fourier/Axial.lean) proves that entries at most two positions
   apart have different contents. [WordAction](Fourier/WordAction.lean)
   checks the square, far commutation and three-letter braid relations
   on content words under the corresponding local gap bounds.
   [OrthogonalForm](Fourier/OrthogonalForm.lean) restricts to tableaux.
   Illegal adjacent exchanges have zero amplitude, and a legal exchange
   uses the nonnegative square root.
2. **Extend to permutations.** [PermLift](Fourier/PermLift.lean) proves
   that every adjacent-descent sorting choice gives the same product,
   using the two- and three-step relations. [Representation](Fourier/Representation.lean)
   constructs the homomorphisms and proves inverse by transpose.
   [Murphy](Fourier/Murphy.lean), [Connectivity](Fourier/Connectivity.lean)
   and [Young](Fourier/Young.lean) supply the spectral criterion for
   [Schur orthogonality](Fourier/Schur.lean).
3. **Count the labels.** [ShapeCount](Fourier/ShapeCount.lean) gives a
   finite type of shapes. [BranchCount](Fourier/BranchCount.lean) removes
   the last entry bijectively. [Corners](Fourier/Corners.lean) proves
   $DU=UD+I$ on positive levels of the Young lattice, with $U$ the
   [one-box incidence operator](Fourier/Incidence.lean) and $D$ its
   transpose. [Dimension](Fourier/Dimension.lean) handles the empty
   level and deduces both
   $\sum_{\nu\succ\mu}f^\nu=(n+1)f^\mu$ and
   $\sum_{\mu\vdash n}(f^\mu)^2=n!$.
4. **Invert.** [Transform](Fourier/Transform.lean) proves orthonormal
   rows from the coefficient identities. The dimension theorem turns
   this into a square unitary with an explicit adjoint.
   [Covariance](Fourier/Covariance.lean) checks that routing
   $g\mapsto a g b^{-1}$ acts on the two tableau indices by
   $\rho(a)$ and $\rho(b)$, respectively.

## Induction and bands

[Restriction](Fourier/Restriction.lean) proves the branching rule for
the stabilizer of the last letter. [Prefix](Fourier/Prefix.lean) iterates
it to arbitrary prefix cuts and proves that each suffix path labels an
independent copy. [Transversal](Fourier/Transversal.lean) uses the
same cycles as the [paper](../paper.tex). The [branch weights](Fourier/BranchWeights.lean)
are normalized and turn the smaller Fourier coefficient into the larger one.

[Induction](Fourier/Induction.lean) derives the one-box recurrence for
arbitrary complex amplitudes. [OneBox](Fourier/OneBox.lean) proves both
matrix identities for each fixed predecessor, including orthogonality
between distinct tags. [TagErasure](Fourier/TagErasure.lean) retains
the tag, proves the full block overlap $1/\sqrt{n+1}$, and attenuates it
to the exact amplification angle. [Amplification](Fourier/Amplification.lean)
then gives exact ideal erasure in $r=\lceil\sqrt{n+1}\rceil$ rounds
and error at most $(4r+1)\eta$ per unit input for launch error $\eta$.

For the batched construction, [BandFilling](Fourier/BandFilling.lean)
identifies **all** fillings of a consecutive translated straight shape
with the exterior fixed. [BandAction](Fourier/BandAction.lean) proves
that permutations supported on that interval act by the smaller Young
matrices. [BandExtraction](Fourier/BandExtraction.lean) computes the
actual subgroup Fourier amplitudes, including zero amplitudes off that
copy. [Carrier](Fourier/Carrier.lean) handles coherent reseeding and
restoration through linear maps on multiplicities.

## Chunk saves and signed bands

[CarrierCircuit](Fourier/CarrierCircuit.lean) includes the uniform
group amplitudes, the controlled action, the two-index QFT, a
permutation on the memory and last index, and the inverse transform
and action. [CarrierOrbit](Fourier/CarrierOrbit.lean) decomposes an
arbitrary input by Fourier transforming its orbit and evaluating the
inverse at the identity. [CarrierRelease](Fourier/CarrierRelease.lean)
then proves that every input of a group action returns the group
register to the uniform state, independent of the other registers.
[CarrierNatural](Fourier/CarrierNatural.lean) proves cancellation
through an intertwining map.

[ReadingLayout](Fourier/ReadingLayout.lean) partitions an actual
chunk shape into dyadic bands and greedily packs whole lines into
$2J+1$ public slab slots per band. Each has size at most $u$.
[ReadingAssembly](Fourier/ReadingAssembly.lean) realizes all the
slab fillings simultaneously in one chunk tableau.
[ReadingProgram](Fourier/ReadingProgram.lean) changes their reading
orders and proves the sign on every run, including empty slots.
[ReadingBank](Fourier/ReadingBank.lean) saves the original shape and
index of each chunk. [ReadingPrepared](Fourier/ReadingPrepared.lean)
proves that all those chunks retain their seeds simultaneously.
[ReadingEncounter](Fourier/ReadingEncounter.lean) reduces a meeting
to its signed restriction and cancels its changes at the destination.
[GridRoute](Fourier/GridRoute.lean) constructs the whole itinerary
from those saved shapes. It visits every cell exactly once. The
addresses of the bands have a fixed order across branches even when
their intervals are empty. [GridCalls](Fourier/GridCalls.lean) checks
the child list against the recursion in both directions.

[SliceOutputs](Fourier/SliceOutputs.lean) fixes the exterior matching
bits and both outer paths. It proves that the restriction of the full
operator equals a local rectangle whose capacities are zero or one.
[SingletonSigns](Fourier/SingletonSigns.lean) transports the two sets
of signs to the output and identifies the swaps on the surviving
positions. [OutputSpan](Fourier/OutputSpan.lean) proves completeness
on both indices. [OpenEncoder](Fourier/OpenEncoder.lean) then shows
that reading the initial placement columns loses no amplitude and
that the inverse recovers the signed input.

[SliceBridge](Fourier/SliceBridge.lean) compares the two descriptions
through their common physical mask space. It synthesizes the singleton
input, reads the grouped input, applies the grouped rectangle, and
reverses the two output coordinate changes. The singleton crossing
network is used to prove this equality. [GridFourier](Fourier/GridFourier.lean)
runs the grouped operation at every encounter, restores each chunk and
proves the Fourier formula for the whole grid.

The ideal input basis change still requires an efficient implementation.
A zero- or one-box **output** word has a single tableau coordinate by
[SliceDelta](Fourier/SliceDelta.lean). For an open **input**, even a
one-box step can have several possible deletion masks. Pricing that
basis change as a wire permutation would skip the cost of these
amplitudes.

[GridChunks](Fourier/GridChunks.lean) instantiates the two axes and
proves independence at every cut in the ordinary column traversal.
[SingletonCarrier](Fourier/SingletonCarrier.lean) transports both
group actions through every segment of that traversal.
[SingletonCarrierRows](Fourier/SingletonCarrierRows.lean),
[SingletonCarrierColumns](Fourier/SingletonCarrierColumns.lean)
and [SingletonWaiting](Fourier/SingletonWaiting.lean) identify the
local rank actions and the permutations of pending endpoints.

## From the synchronized grid to physical gates

[GridRounds](Fourier/GridRounds.lean) puts all sizes and saved files
on one list of public addresses. [GridParallel](Fourier/GridParallel.lean)
proves the action on their joint superposition, including the promises
at every visit and the final blank bank. [GridHilbert](Fourier/GridHilbert.lean)
proves that the intermediate maps preserve inner products. This
includes the state immediately before and after a signed crossing.

[GridTape](Fourier/GridTape.lean) specifies basis injections into qubits
and local words for saving, launching, processing, restoring, clearing
and reading out. Launch and restore act on the whole encoded register.
Processing needs its promised action only on the exact incoming image.
[CircuitSegment](Fourier/CircuitSegment.lean) composes the local
estimates, carrying physical leakage forward. Given these words,
[GridCompiled](Fourier/GridCompiled.lean) proves the ideal basis action
and physical linearity for the resulting trace. Its `Charged` hypothesis
bills that very trace and covers its wire count. Together these give
the gate, workspace and diamond-error bounds for a word and its reverse.

[PrimaryNetwork](Fourier/PrimaryNetwork.lean) implements the ideal
Young action of a controlled permutation by routing through adjacent
steps and panels. [PrimaryCompact](Fourier/PrimaryCompact.lean)
specializes the terminal panel to the two signed rectangles.
[GridVolume](Fourier/GridVolume.lean) and [GridRates](Fourier/GridRates.lean)
bound the volume and number of exterior visits at public grid addresses.
[PrimaryRates](Fourier/PrimaryRates.lean) does the same for panels.
The price per visit still has to be justified by the emitted gates.

The open input conversion has a cancellation that occurs only in
the composite map. [OpenCancellation](Fourier/OpenCancellation.lean)
eliminates the common prefix and [OpenMultiplicity](Fourier/OpenMultiplicity.lean)
counts the remaining old-column permutations. Their signs cancel
in pairs of factors. [OpenLookup](Fourier/OpenLookup.lean) evaluates
the resulting coefficient at two old word indices and one matching
mask, subject to the valley equality. [OpenShuffle](Fourier/OpenShuffle.lean)
identifies the surviving normalization. A single reverse shuffle can
itself produce several masks.

[OpenRadixClean](Fourier/OpenRadixClean.lean) factors the two families
of independent permutations into the matching and the unmatched names.
It proves that undoing the old permutations leaves the normalized
matching, with the correct sign. [OpenNameCircuit](Fourier/OpenNameCircuit.lean)
implements the column-name extraction and its inverse on a bit tape.
[PrimaryRectangle](Fourier/PrimaryRectangle.lean) contracts the two open
rectangles around a signed table permutation and a single active row
operation. [RibbonRun](Fourier/RibbonRun.lean) supplies the ideal mixed
exchange used by [primary](Fourier/PrimaryExterior.lean) and
[secondary](Fourier/SecondaryPhysical.lean) routing.

[GridSectors](Fourier/GridSectors.lean) instantiates a finite Cauchy plan
at every occupied split from bounds on its actual two diagrams.
[ForcedGrid](Fourier/ForcedGrid.lean) removes the occupied identity
wires and intertwines the full block with the smaller exterior power.
Writing $b$ for the area cap and $K=1+\lfloor\sqrt{2b}\rfloor$,
each of the two signs uses row prefix counts with at most $5K$
[interval endpoints](Fourier/ForcedCounts.lean). If the window has
degree $h$ with $f$ forced coordinates, the particle error $\eta$
contributes $(h-f)\eta$ in [ForcedError](Fourier/ForcedError.lean).
Here $h-f\le K$ on every occupied input. Both preparation errors
are additional, and the comparison includes leaked amplitude.

## From individual crossings to batches

* [GridTransfer](Fourier/GridTransfer.lean) and [GridBlock](Fourier/GridBlock.lean)
  derive the one-box crossing, including the star column and the positive
  detour sign. [GridSweep](Fourier/GridSweep.lean) iterates it.
  [GridResidue](Fourier/GridResidue.lean) determines the squared weights
  by interpolation, giving the [content-only sweep](Fourier/ContentSweep.lean).
  [CellCoordinates](Fourier/CellCoordinates.lean)
  identifies the resulting matrix with the normalized one-particle
  window on equal boundaries. Its row and column bijections are built
  from the strict drops of the actual diagram.
* [ColumnFront](Fourier/ColumnFront.lean) applies the smaller columns
  in a direct sum and passes a new match through unchanged.
  [ColumnTurn](Fourier/ColumnTurn.lean) proves that one final unitary
  crossing completes this induction block. A change of side shape is a
  [reversible relabeling](Fourier/ColumnDetour.lean) by join and meet.
  [SweepBlocks](Fourier/SweepBlocks.lean) assembles all shapes and
  spectator tableaux at once. [ColumnNetwork](Fourier/ColumnNetwork.lean)
  iterates these factors, reverses them by adjoints and proves that
  the batch tests can use this network at any straight cut.
* [Matching](Fourier/Matching.lean) and [VirtualCut](Fourier/VirtualCut.lean)
  prove the active-rank rule and cancellation of the common prefix on
  a straight, uncompressed cut. [PanelPhase](Fourier/PanelPhase.lean)
  proves vanishing for two opposite-sign hits and the pending sign under
  a stable exchange. [StripCharacter](Fourier/StripCharacter.lean)
  transports strip characters in the ambient tableau space.
* [DiagramWindow](Fourier/DiagramWindow.lean) derives interlacing from
  geometric strips. [Boundary](Fourier/Boundary.lean) identifies forced
  and blocked coordinates. [WindowUnitary](Fourier/WindowUnitary.lean)
  proves unitarity of the normalized matrix in every exterior degree and
  identifies the explicit residue stream with the signed output. This
  includes the star, coincident coordinates and mandatory occupations.
  [MovingStream](Fourier/MovingStream.lean) supplies the isometry and
  the ordered entries needed by its `horizontal` and `vertical` theorems.

## From ordered words to a determinant

Fix an input subset $P$, an output subset $Q$ and a legal output order
$\tau$. For horizontal insertion, [PieriWindow](Fourier/PieriWindow.lean)
proves
$$
 \sum_{\sigma\text{ legal}} K(Q,\tau;P,\sigma)\,
     \mathrm{source}(P,\sigma)
 = V(Q,\tau)\det U[Q,P].
$$
Here $K$ is the product of the filtered crossings on the changing
diagrams, with value zero when a cut fails. $U$ is the one-particle
matrix at the original boundary. [VerticalPieri](Fourier/VerticalPieri.lean)
gives the formula for vertical insertion with nonnegative input and
output weights and one sign computed from the endpoints.

* [CausalSweep](Fourier/CausalSweep.lean) proves isometry on the full
  word register when each step reads only earlier outputs and later
  inputs. [WeakParticle](Fourier/WeakParticle.lean) handles temporary
  coincidences by keeping matched wires and proving positivity only
  for free residues. [StepChronology](Fourier/StepChronology.lean)
  and [StepPrefix](Fourier/StepPrefix.lean) show that a failed path
  already has a zero entry in a valid local matrix. The extension
  chosen for malformed controls cannot affect the formula.
* [StepResidues](Fourier/StepResidues.lean) and
  [MovingStream](Fourier/MovingStream.lean) recover the ordered entries
  from those matrices. The signed subspace is mapped onto the required
  output subspace, including zero leakage. [MovingBoundary](Fourier/MovingBoundary.lean)
  identifies the chronological tests with horizontal strips at every cut.
  [DiagramStep](Fourier/DiagramStep.lean), [WireDeletion](Fourier/WireDeletion.lean)
  and [FilteredStep](Fourier/FilteredStep.lean) read the current diagrams,
  drop blocked pairs and return $+1$ on a detour.
* [PhaseSweep](Fourier/PhaseSweep.lean) factors the vertical signs into
  row and column operations. [VerticalCoordinates](Fourier/VerticalCoordinates.lean)
  computes their counts from actual transposed diagrams and proves
  that a detour has trivial phase.
* On the representation side, [PieriMove](Fourier/PieriMove.lean)
  proves the Jucys–Murphy commutator for the cycle moving one letter.
  [StripOverlap](Fourier/StripOverlap.lean) evaluates the overlap of
  the displaced strip vectors given a common decreasing filling.
  [PieriCoefficients](Fourier/PieriCoefficients.lean) includes the
  binomial and dimension ratios for both old letters and stars.
  [PieriDetour](Fourier/PieriDetour.lean) proves the unique missing-cell
  move and cancellation of its normalization.
* [PieriResidues](Fourier/PieriResidues.lean) proves the residue identities
  for unequal boundaries. [PieriElement](Fourier/PieriElement.lean)
  supplies the fillings and identifies the physical matrix element
  for every prefix tableau. [StripUniqueness](Fourier/StripUniqueness.lean)
  proves that a fixed prefix supports a unique signed line on a valid
  strip and only zero otherwise. [SignedStream](Fourier/SignedStream.lean)
  uses this to multiply all the local factors into a single group column
  without intermediate projections.
* [InputChain](Fourier/InputChain.lean) and [OutputStrip](Fourier/OutputStrip.lean)
  identify both physical tableaux at every chronological cut.
  [RawPrefix](Fourier/RawPrefix.lean) proves the converse from the actual
  prefix shapes. [PhysicalStream](Fourier/PhysicalStream.lean) proves
  the ordered identity, including zero entries. In
  [PhysicalCell](Fourier/PhysicalCell.lean), `cell` sums over placements
  and all old tableaux. The theorem `recover` contracts both signed
  lines and recovers the compressed entry times the positive incoming
  normalization. This avoids dividing by an individual tableau amplitude.
* [SuffixKernel](Fourier/SuffixKernel.lean) evaluates the exact cut on
  every right path. [SignedOrbit](Fourier/SignedOrbit.lean) evaluates
  the character sum over all assignments. [SignedSuffix](Fourier/SignedSuffix.lean)
  proves that these inputs are normalized and computes the output of
  the actual singleton network. [SweepStrip](Fourier/SweepStrip.lean)
  handles arbitrary superpositions of mask choices and every right
  output tableau, including mismatched prefixes.
* [RectangleSchedule](Fourier/RectangleSchedule.lean) visits each
  vertex once with adjacent slots. The total distance including the
  return is $2rq$ for an $r\times q$ rectangle in either direction.
  [SignedTile](Fourier/SignedTile.lean) and
  [SignedRectangle](Fourier/SignedRectangle.lean) compose the signed
  identities on superpositions. The inverse uses adjoints in reverse
  order. [FrontierSplit](Fourier/FrontierSplit.lean) constructs the
  decompositions from the two endpoints, fixed margins, current shapes
  and pending bits. [FrontierEnds](Fourier/FrontierEnds.lean) proves
  that closing both endpoints at the empty diagram gives a unitary
  from binary tables to two strip chains meeting at a single diagram.
* [ColumnTrace](Fourier/ColumnTrace.lean) reads the chronological
  sequence of faces from a physical tableau. [ColumnSupport](Fourier/ColumnSupport.lean)
  proves there is no leakage by summing the mass of the disjoint
  output sectors. [SeamSweep](Fourier/SeamSweep.lean) joins the columns
  with all remaining masks in superposition.
  [RectangleProjection](Fourier/RectangleProjection.lean) proves the
  resulting closed transform is the restriction of the full two-index
  QFT between two explicit orthonormal families. It identifies both
  projections and both adjoints.
* [MaskPositions](Fourier/MaskPositions.lean) identifies assignment orbits.
  [StripReverse](Fourier/StripReverse.lean) pulls a signed strip back to
  its actual prefix and masks. [OpenPair](Fourier/OpenPair.lean) uses
  this construction for a general open column. [OpenRectangle](Fourier/OpenRectangle.lean)
  proves the physical suffix identity at every straight seam with
  arbitrary roots. [OpenInner](Fourier/OpenInner.lean) and
  [OpenEndpoints](Fourier/OpenEndpoints.lean) prove inner-product
  preservation and cancellation with the cut action.
* [SingletonSeam](Fourier/SingletonSeam.lean) identifies each straight
  singleton seam with a mask and two-index tableau label, with amplitude
  $+1$. [SingletonAction](Fourier/SingletonAction.lean) identifies
  the action on these coordinates with the permutation of active ranks
  and the relabeling of the remaining matching.
* [RibbonFormula](Fourier/RibbonFormula.lean) and [RibbonInverse](Fourier/RibbonInverse.lean)
  prove that a mixed exchange is one exterior power in each direction.
  [RibbonCuts](Fourier/RibbonCuts.lean) bounds a common list of phase
  sweep endpoints by $8\min(h+k,\lfloor\sqrt{2n}\rfloor)$.
  [PanelOrbits](Fourier/PanelOrbits.lean) proves isometric compression
  on the prescribed horizontal and alternating sector.
  [PanelTableAction](Fourier/PanelTableAction.lean) computes the stable
  exchange at that cut, including the active lengths and the phase
  from repeated negative colors. [PanelExpansion](Fourier/PanelExpansion.lean)
  proves completeness on the destination chains, and
  [PanelCircuit](Fourier/PanelCircuit.lean) identifies the unique
  compressed forward input for the horizontal panel. The output
  coefficients are Young overlaps with the virtual chain fixed.
  [PanelTwist](Fourier/PanelTwist.lean) proves the interval
  transposition rule and its block permutation sign.

## Finite precision for a window

* [WindowError](Fourier/WindowError.lean) bounds coherent error on the
  forced sector by $\epsilon_{\rm in}+k\eta+\epsilon_{\rm out}$
  given the two preparation bounds and a one-particle bound $\eta$.
  [Moments](Fourier/Moments.lean) bounds truncation and rounding given
  the box geometry, mass range and logarithm identity.
  [ExteriorAngles](Fourier/ExteriorAngles.lean) bounds coherent rotation
  error. [FiniteExterior](Fourier/FiniteExterior.lean) proves separate
  arithmetic and synthesis estimates, with template counts bounded by
  $O(KD^7)$ gates and $O(KD^5)$ scratch.
* [Plateau](Fourier/Plateau.lean) bounds the number of distinct rounded
  lengths after deletion. [ExteriorRates](Fourier/ExteriorRates.lean)
  and [ExteriorSteps](Fourier/ExteriorSteps.lean) derive local cost and
  error fields for exterior calls from their volumes, precision,
  encodings, template certificates and prices.

## Gates and arithmetic

[CliffordExecution](Fourier/CliffordExecution.lean) connects gate lists
and their inverses to the same chronological hybrid computation.
[CliffordToffoli](Fourier/CliffordToffoli.lean) proves the three-bit
gate exactly. [BooleanOracle](Fourier/BooleanOracle.lean) compiles
compute, copy and uncompute with clean scratch. The following counts
are for the compiled oracles at width $w$.

| Operation | Gate bound |
| --- | --- |
| [Strict or nonstrict comparison](Fourier/BooleanCompare.lean) | $42w+1$ |
| [Addition or subtraction with carry or borrow](Fourier/BooleanRipple.lean) | $47w+1$ |
| [Full product](Fourier/BooleanMultiply.lean) | $122w^2+2w$ |
| [Division with remainder](Fourier/BooleanDivide.lean) | $168w^2+7w$ |

[ComputedRotation](Fourier/ComputedRotation.lean) uses a Boolean
program of $k$ instructions and a library of single-wire words.
Its controlled rotations cancel a common synthesis phase and return
the tape to zero. [DyadicTargets](Fourier/DyadicTargets.lean) constructs
finite rational approximations using integer square roots.
[SynthesisRates](Fourier/SynthesisRates.lean) derives the price
$30k+C(t+1)^5$ at error $2^{-t}$, in both directions, given the
angle approximation and the published one-qubit routine's guarantees.
[SolovayKitaev](Fourier/SolovayKitaev.lean) records those guarantees as
an explicit parameter. The exterior synthesis bound also takes the
list of increments and its length bound as inputs.

[BooleanSquareRoot](Fourier/BooleanSquareRoot.lean) and
[ProbabilityProgram](Fourier/ProbabilityProgram.lean) compile an
integer ratio to a rotation index. [CordicAccuracy](Fourier/CordicAccuracy.lean)
bounds the actual signed, rounded iteration, and
[CordicConstants](Fourier/CordicConstants.lean) proves the rational
coefficient generator accurate. [ProbabilityRotation](Fourier/ProbabilityRotation.lean)
combines the resulting tape with the one-qubit routine. For an enabled
ratio $0\le A<B$ of two $2j$-bit words, it targets cosine $\sqrt{A/B}$
and sine $\sqrt{1-A/B}$. A disabled input or $B\le A$ gives the
identity exactly on clean input. At tolerance $2^{-t}$, including a
prior tape of $k$ instructions, the scratch tape has length at most
$S=k+2100(j+t+3)^2$. The gate count is at most
$30S+C(t+1)^5$. Both directions return the clean work register.

[BenesNetwork](Fourier/BenesNetwork.lean) constructs a routing
network whose gate locations are independent of the permutation.
[BenesYoung](Fourier/BenesYoung.lean) gives its action on an arbitrary
Young interval. [SecondaryAudit](Fourier/SecondaryAudit.lean) checks
the signs before each mixed ribbon operation and the order of recursive
calls. [SecondarySigned](Fourier/SecondarySigned.lean) includes both
gauge choices and restoration of the auxiliary bank.

[PermutationPreparation](Fourier/PermutationPreparation.lean)
prepares uniform factorial digits for each permitted size with a
shared Clifford+T circuit. [FmmWalk](Fourier/FmmWalk.lean) proves
the exact amplified Cauchy block including padded failure sectors.
[SignalWalk](Fourier/SignalWalk.lean) implements the two reflections,
iteration and inverse words. [FmmCircuit](Fourier/FmmCircuit.lean)
bounds the resulting error and price given the two launch circuits.
[FmmTransduction](Fourier/FmmTransduction.lean) compiles the signed
acceptance flag given a Boolean tape with the two rounded masses,
distance and control bits.

[FmmRawCircuit](Fourier/FmmRawCircuit.lean) compiles the shared
signed moments for every dyadic band and order, starting from padded
points in arbitrary order. It returns the answers in sorted order,
restores scratch and accounts for sorting, powers and arithmetic.
For plan parameters $K,D$ its bounds are $10^{14}KD^5$ gates and
$10^{13}KD^5$ wires. [FmmMassRates](Fourier/FmmMassRates.lean)
continues through the rounded mass table, including cleanup. Its
complete circuit uses at most $10^{24}KD^6$ gates and $10^{21}KD^5$
wires. [FmmTwinBank](Fourier/FmmTwinBank.lean) implements batched
queries for a parent prefix and its left child.

## Signed exterior circuits

[SeedCircuit](Fourier/SeedCircuit.lean) prepares the signed exterior
state using independent random keys, reversible sorting and parity.
On arbitrary superpositions the collision component has norm at most
$2^{-p}$ times the input norm for $N=2^h$ lanes and $w\ge 2h+2p$
key bits. The sorted keys stay on the tape through the particle
operation. [SeedSandwich](Fourier/SeedSandwich.lean) runs the inverse
and bounds the total error by the particle error plus $2\cdot2^{-p}$.

[PaddedMinor](Fourier/PaddedMinor.lean) fills unused lanes with
occupied identity modes. The same matrix works at every degree,
including degree zero. [PaddedCapacity](Fourier/PaddedCapacity.lean)
rounds $K$ up to a power of two and charges both transfers at most
$3{,}200{,}000KD^3$ gates and $17{,}600KD^3$ wires in the original plan.
[PaddedWindow](Fourier/PaddedWindow.lean) then gives the signed block
estimate in the full tape norm, given the error bound for the shared
particle word. The endpoint codes assume both prefix signs are in place.

## Shared particle operations

[BatchSampler](Fourier/BatchSampler.lean) proves the simultaneous
prefix sampler on the full lane alphabet, including states entangled
with the retained dictionary. Each digit makes one batched lookup,
rotates the lanes using the same arithmetic scratch, and reverses the
lookup. Under the public capacity bounds, [BatchRates](Fourier/BatchRates.lean)
charges the sampler at most $10^{11}(F+1)KD^6$ gates and $10^9KD^4$
additional wires, where $F$ is the single-qubit synthesis factor.
[BatchPrecision](Fourier/BatchPrecision.lean) pays for the $d+1$
sampled bits and the acceptance rotation using two internal guard
bits. This estimate covers repeated calls at the specified allowance.

[FmmSquareWalk](Fourier/FmmSquareWalk.lean) reduces the square ribbon
matrix to a larger star matrix, two probability filters and one round
of amplification. Its circuit and price assume implementations of
the star operation and filters. The [parallel reduction](Fourier/FmmSquareParallel.lean)
uses three star batches, six filter batches and two phase masks.
Implementing the filters and masks and fitting all eleven operations
within the local tolerance is still open.

[OpenLaneCircuit](Fourier/OpenLaneCircuit.lean) proves the coherent
matching split from its specified packet. Its input wire order depends
on the matching. The conversion from a fixed layout still needs a
priced implementation.

## What is still open in Lean

1. Implement the composite changes of basis in the grouped grid
   within their cost bounds. Construct the physical segments required
   by `Tape.Passes` for the initial encoding and each public round.
2. Connect [Lane.certify](Fourier/FmmLaneSite.lean) to both concrete
   Cauchy launch directions. Prove the complete launch on the unused
   labels and the private failure registers as well as the live labels.
   Compose the sampler, acceptance, sign, reflections and cleanup on
   one physical layout. The estimates for the sampler alone leave
   this step open.
3. Supply the allocations, slot counts and prices for the same schedule
   to `Billed`, with uniform constants. The local arithmetic circuits
   and the bounds on the recursion tree leave this connection open.
