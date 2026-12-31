# Other approaches to the Young transform

These reductions explore alternatives to the [three-halves argument](routing/three-halves.md).
Each section states its input promise and the operation still needed for
a faster unrestricted transform. The [research guide](README.md) covers
the main proof and the local compiler.

## Other targets for the unrestricted transform

1. For odd $N\in\{n,n+1\}$, let $E$ be the even positions.
   A single [fixed Fourier-side phase](reductions/mask-phase.md) multiplying
   $F_N|g\rangle$ by $(-1)^{|E\cap gE|}$ suffices in
   [$16\lceil\log_2 N\rceil$ calls](reductions/exchange-phase.md#2-fewer-calls-to-the-fixed-alternating-phase)
   with quasilinear additional gates, down from $72\lceil\log_2 N\rceil$.
   The [query bounds](reductions/mask-phase.md#7-linear-calls-even-for-arbitrarily-long-simultaneous-equality-tests)
   and their [block extension](growth/tilted-blocks.md#6-the-remaining-gap)
   rule out certain ways of synthesizing this phase by a few
   equality or subgroup reflections. They do not bound arbitrary
   circuits. The [Hecke generator](reductions/hecke-uniform.md)
   and [shared partition circuit](reductions/shared-partition.md)
   give quasilinear relative transport for $|t|\le c/n$ with
   sufficiently small absolute $c$. The Taylor radius of this
   generator is exactly $\pi/n$. The [rectangle construction](reductions/hecke-carrier.md)
   reduces the full QFT to $O(\log n)$ calls to relative transport
   at a [large negative parameter](reductions/hecke-crystal.md).
   It would also implement both directions of RSK. The gap between
   the two parameter scales remains open.
   A [binary phase criterion](spin/binary-clock.md) gives a direct
   search target on Young registers. For $N\equiv 5\pmod 8$, stabilizer
   symmetry, two product identities and a nontrivial action on the
   trivial shape determine the phase up to a scalar choice of basis
   per shape. Inverse-polynomial operator errors suffice. A fast
   reflection satisfying the identities remains open.
   The [prime cyclic clock](spin/one-sided-clock.md) instead needs
   one accessible Young index. At prime $p>n$ of order $O(n)$
   its minimal realization reduces the full transform to
   $16\lceil\log_2 p\rceil$ calls to one fixed matching involution
   of a second action, with a diagonal clock on the copies. The
   involution in the first action's Young basis remains open.
2. A [one-sided Kronecker coupling](reductions/one-sided.md) of
   [one fixed square with itself](reductions/square-mask.md) of area $O(n)$
   also suffices, even with arbitrary coherent copy encodings.
   An alternative uses a [tree of rectangles](reductions/rectangular-kronecker.md).
   The [exterior spin circuit](reductions/kronecker-spin.md) handles the
   span of all two-block invariant inputs, including unknown cuts
   and repeated copies. It reaches only part of the required
   carrier. This is diagonal coupling of the same symmetric group
   on two factors, distinct from the earlier crossed LR transform.

These are analytic circuit constructions with finite component
checks. The full circuits have not been compiled end to end.

## A central comparison on one tableau

The [matching reduction](matching/threshold-geometry.md) needs just
**one standard Young tableau with even row lengths**. Each shape
occurs once. On $2k$ vertices the desired circuit flags whether at
least $k/4$ edges of the hidden perfect matching have two odd
endpoints. It suffices to act on bipartite matchings with a short
prescribed suffix. A quasilinear comparison there would give the
full two-index transform with $O(\log^2 n)$ calls and quasilinear
additional gates.

* [Forward and backward domino rules](matching/threshold-domino.md)
  give candidate quasilinear circuits on arbitrary even-row shapes
  for appending known edges and preparing the matching stabilizer's
  invariant vector. This also gives a reflection about the invariant
  subspace on unrestricted ordinary Young registers.
* [The comparison circuit and its limit](matching/threshold-frontier.md)
  handle the first $t$ point-code bits in $\widetilde O(n4^t)$
  gates. After half the bits, all but exponentially small squared
  mass needs diagrams with a square of side $\Omega(\sqrt n)$.
  The large-square part of the comparison remains open.
* [Coherent boundary errors](matching/threshold-coherence.md) can mix
  nearby counts in a band of width $w$. If their sum over shifts
  commutes with the required relabelings, the reduction costs
  $\widetilde O(w(n+C))$ for comparison cost $C$.
* [The two-color walk](matching/threshold-walk.md) has a useful scalar
  signal at one time. Any implementation by short, separately
  accessible controlled segments of at most $D$ steps costs
  $\Omega(n^2/D)$ gates under the stated interface and precision
  assumptions. This leaves direct synthesis of the scalar open.

## How weak can the vacuum signal be?

The [parallel decoder](spin/vacuum-response.md) can use a binary
experiment whose signed response $a(j)$ depends only on the number
$j$ of all-odd image pairs. It needs the stated approximation on
padded Young registers. Let $D$ be the mean squared change in $a$
between adjacent counts in a central window. The full transform
then costs
$$
   \widetilde O\big((n+C(2n,\xi))/\sqrt D\big)
$$
for $1/(2n)\le D\le1$, where $C$ charges the physical experiment.
One biased product-state probe reads all the swap positions at once.
[Amplifying the informative trials](spin/vacuum-response.md#7-amplifying-only-informative-trials)
handles changes that are rare or small. Inverse-polylogarithmic
average advantage over chance suffices, and some responses with
**zero parity correlation** work too. A
[gapped central threshold](spin/vacuum-response.md#9-a-different-sufficient-primitive-with-just-one-jump)
also suffices with logarithmic search overhead.
[Calibration and random probe shifts](spin/vacuum-response.md#11-allowing-systematic-departures-from-symmetry)
let the scores deviate systematically from a symmetric response
with mean squared error at most $cD$ on padded inputs, for a
sufficiently small constant $c$. That version costs
$\widetilde O((n+C)/D)$.

* [Symmetry gives a quasilinear circuit](spin/vacuum-radial.md)
  on the $\lfloor k/2\rfloor+1$ double cosets at size $2k$.
  This subspace captures a negligible fraction of a typical hidden
  column. For one covariant subset probe, the optimal limiting
  correlation at second-row cutoff $k-u\sqrt k$ is $e^{-u^2}$.
* [Two degree bounds and an attaining walk](spin/vacuum-synthesis.md#5-sharp-point-degree-for-a-varying-response)
  give $\Theta(N\sqrt D)$ shape-transition cost for supplying some
  such response. The [transposition proof](spin/vacuum-response.md#8-a-lower-bound-that-survives-coherent-error-and-padding)
  handles noisy padded blocks directly. One simultaneous layer of
  binary color queries needs $k-\Theta(\sqrt k)$ slots at fixed
  error. These results leave the gate cost of a joint operation open.
* [The coherence analysis](spin/vacuum-coherence.md) bounds the
  effect of errors outside the padded subspace and gives a
  counterexample to relying on accurate individual columns. Padding
  before the Bell split also permits arbitrary coherent errors with
  sufficiently small mean squared column norm.

## Joint Clifford product

The [average-error reduction](spin/blade-correction.md) now needs
**one binary experiment**. For the alternating blade acting on
the spin vacuum, only its output weight modulo four matters.
The parity of that weight is already known. The predictor can
be wrong on a constant fraction of hidden permutations. Its
signed observable must be diagonal in the hidden permutation
basis, up to the stated operator error. A quasilinear
implementation of this experiment is still missing.

* [Random factorization](spin/blade-correction.md#1-a-random-factorization-without-a-fourier-call)
  splits a hidden $g$ as $xy^{-1}$ with both factors uniform,
  using one tableau Bell pair. It upgrades constant average error
  to arbitrarily small clean error. For a whole subset report,
  [accuracy above three quarters](spin/blade-correction.md#2-a-shorter-correction-for-an-unsigned-blade)
  suffices even up to complementation. The one-bit reduction
  uses a smaller constant error and quadratic interpolation.
* [The vacuum bit and two-row alternative](spin/blade-weak.md)
  give separate targets. The latter needs one fixed vector in
  $(2k-t,t)$ and $\widetilde O(k/t)$ samples. It can work even
  when any single report has exponentially small exact-hit probability.
* [The sharp point-degree bound](spin/blade-joint.md) gives optimal
  half-set success $\binom{2m}t/\binom{2m}m$ through $t=m-2$,
  with free transposition. At $m-1$ transitions exact recovery
  is possible, but its phases are constrained. This is a
  restricted shape-transition count.
* [Induction with one rectangle](spin/blade-group.md) gives a
  different route through a binary shuffle carrying two Young
  tableaux. Only one rectangle and a public shape with
  $O(\log n/\log\log n)$ corners are needed per merge type.
  The fast merge itself is open.

## Spin factorization and terminal exchanges

**The full fixed swap is quasilinear at polylogarithmic height.**
For even area $m=pq$, $p\le q$, the
[compact carry](spin/shifted-readout.md) implements the rectangular
converter in $m\,\operatorname{poly}(p,\log((m+2)/\epsilon))$ gates.
It replaces the [dense carry](spin/carry-cost.md) by paired ordinary
patterns and fermion occupations. The [triangular copy frame](spin/triangular-gauge.md)
gives the entire physical swap in two converter calls and
$\widetilde O(m)$ other gates for even height $p$.

The [joint row circuit](spin/row-inverse.md) handles all the
ordered raises in $\widetilde O(mp^3)$ gates on explicit colors.
The [compact endpoint](spin/shifted-readout.md#an-endpoint-using-only-compact-registers)
can omit the expansion into $m$ colors, with a different polynomial
dependence on $p$.
It uses the even and odd raises into the target color and a
coherent address for the source. The [odd row walk](spin/row-walk.md)
alone loses exponential probability over a row. The
[two-color filter](spin/pair-filter.md) loses a probability tending
to $1/3$ at the first row's last step on squares, and
[omitting even one earlier color](spin/row-incidence.md)
prevents exact transfer within that fixed active-color algebra.
For the implemented graph walk, the [physical input spectrum](spin/row-gap.md)
forces $\Omega(h)$ walk queries at step $h$ for clean error
$o(h^{-1/4})$ in the specified filtering model. Improving the
row price by a power calls for a different implementation.

The [two mixed couplings](spin/thin-coupling.md) both admit
quasilinear circuits at polylogarithmic height. At fixed size,
even unlimited successive spin pairs with shifted length capped
at $p$ only reach ordinary shapes with Durfee side at most $p$.
The [compact stream bound](spin/stream-bound.md) gives another
restriction. On a balanced rectangle of area $m$, exposing the
actual fermionic occupation bits at intervals of at most $B=o(m)$
letters costs $\Omega(m^2/B)$ gates, even for small constant error
at each boundary. This leaves circuits that skip those boundaries
or change the representation open.

At height two a [one-bit carry](spin/two-row-converter.md) implements the mixed
change of basis on arbitrary ordinary two-row shapes. On $(q,q)$
the uniform mode and the copy parity then give the
[whole Clifford swap](spin/two-row-full-swap.md), including the
insertion of an arbitrary spin. This part needs no shifted exchange
oracle. The extension to balanced rectangles is open.

The [balanced-sector reduction](spin/spin-window.md) combines the
two needed operations. If one-sided exterior coupling and controlled
permutation action on diagrams of side at most $D$ cost
$\widetilde O(D^2)$, so does the clean two-index Young transform
on that **entire** sector. The converse holds up to logarithms.
One common random relabeling keeps every intermediate shape
inside a constant-factor enlargement with exponentially small
leakage. This covers all individual permutation columns and
superpositions of up to $\exp(\widetilde O(\sqrt n))$ permutations
at conditional quasilinear cost. It leaves worst-case inputs open.

The [last coupling for arbitrary inputs](spin/spin-window.md#7-one-remaining-coupling-on-exceptional-staircase-channels)
can be confined to an exponentially small fraction of two
staircases. There is a sharp caveat. Even if the first row must
occupy $99\%$ of the total diagram, [a paired suffix](spin/spin-window.md#8-even-the-nearly-trivial-outputs-contain-a-full-coupling)
embeds a complete square coupling there. Under the tableau
preparation proposals this restricted problem alone is equivalent
to the full QFT up to logarithms.

* [Two homogeneous basis changes](spin/mixed-spin.md) suffice for the
  coupling. The ordinary rectangle and shifted staircase each
  involve only one shape on either side. They bypass the separate
  spin swap. Matching subgroups and short consecutive blocks have
  quasilinear constructions. Quasilinear cost at balanced height
  remains open for both basis changes.
* A [collective Clifford transfer](spin/square-spin.md) replaces
  the square basis change by two applications of one fixed spin
  swap. Its restriction to the square has modes of frequencies
  $1,3,\ldots,2p-1$ at side $p$. The [rectangular extension](spin/rectangle-spin.md)
  adds a parity term of weight $p(q-p)$ with the same call count.
  A [sparse frame](spin/square-frame.md)
  reduces the swap to shifted terminal exchanges. Fast exchanges
  at every length would also supply the controlled action. The
  staircase basis change and dense shifted exchanges remain open.
  The [odd degrees](spin/swap-degrees.md) persist on the full space
  as explicit alternating cycle sums. However, the [second insertion](spin/swap-words.md)
  puts only $2^{p-pq}$ of its probability on the sector of the first
  transfer. At bounded aspect ratio, any direct implementation by
  adjacent tableau exchanges alone needs quadratically many exchanges.
  For the first use, a [direct two-row circuit](spin/two-row-swap.md)
  uses the uniform axis and parity. A [square circuit](spin/corner-swap.md)
  takes $\widetilde O(p)$ controlled reflections about the rectangular
  isotype and $\widetilde O(p^2)$ other gates. The query exponent
  is optimal when access is restricted to those reflections and
  the terminal corner and spin axis.
* A [full swap from an arbitrary mixed basis change](spin/swap-gauge.md)
  requires aligning the $p$ Clifford directions on the copies.
  [Tracing a terminal product](spin/corner-blades.md) gives a wedge
  of the chosen corner directions with an explicit coefficient.
  [Prescribing the intermediate frames](spin/fast-alignment.md)
  reduces the basis-change count from $\widetilde O(p^{5/6})$
  to $\widetilde O(p^{2/3})$ for a square. The matching query
  lower bound applies only to the specified access to the copies.
* For unrestricted inputs,
  [two fixed mixed-spin couplings](spin/mixed-spin.md#7-two-fixed-spin-couplings-at-quasilinear-area-for-unrestricted-inputs)
  suffice at sizes $n\log n+O(n)$ and $\tfrac12 n\log n+O(n)$
  with natural logs. These areas are minimal for the respective
  fixed prefix pads. Each coupling can have many output shapes.
  Neither has a known quasilinear circuit.
* [An eight-exchange identity](spin/spin-window.md#1-fixed-terminal-exchanges-give-arbitrary-permutations)
  reduces the controlled action to fixed equal-half turns at the
  end of a staircase. A [circuit for separated cell groups](spin/terminal-exchange.md)
  costs $\widetilde O(bh)$ on $b$ labels in groups of size at most
  $h$ under a reciprocal-gap bound. The dense staircase violates it.
* [The regular spin realization](spin/spin-padding.md) avoids the
  quadratic area of a staircase for long hooks. Its complementary
  projective map uses three variable Clifford mask calls. For even
  $N$ the **unrestricted** transform needs just
  $8\lceil\log_2 N\rceil$ calls to the single fixed alternating
  product $C_E$ plus quasilinear work. Even
  [unsigned subset readout](spin/spin-padding.md#the-full-qft-can-forget-the-blade-phase)
  with reversible work suffices. If the candidate operation
  preserves the hidden label, [average subset error](spin/spin-padding.md#average-accuracy-can-suffice-if-the-hidden-label-is-preserved)
  $\bar p$ costs at most $8\sqrt{\bar p\lceil\log_2 N\rceil}$
  in clean error for arbitrary inputs. The logarithmic query count
  for reading the permutation is optimal up to constants under
  [restrictions on changes of shape](spin/spin-padding.md#how-many-blades-does-readout-need).
  A fast circuit for that product is missing. Fixed reusable
  spin registers of sublinear size cannot implement even the
  individual generators in the access model specified there.

## A direct factorization of the alternating phase

Let $N=2k$, $E=\{2,4,\ldots,N\}$ and $H=(k+1,1^{k-1})$.
The [exterior-power factorization](reductions/phase-branches.md) writes
$D|\widehat g\rangle=(-1)^{|E\cap gE|}|\widehat g\rangle$ as
a signed subset action, a product of one-mode phases and the
inverse action. It takes **eight one-sided couplings of arbitrary
$[\lambda]$ with the same $[H]$** and four tableau Bell operations.
Pairing reciprocal copies works even in independent complex gauges.
The [new tableau preparation](growth/sparse-tableau.md) proposes
quasilinear gates in the number of boxes for every shape.

For the full QFT the [signed orbit construction](reductions/phase-branches.md#5-one-signed-wedge-per-bit-with-no-tableau-sampler)
bypasses $D$ and the Bell states. With $N$ least even at least $n$,
it needs just **$4(\lceil\log_2 N\rceil-1)$ hook calls** plus
$\widetilde O(n)$ gates. The missing step is a quasilinear
implementation of the balanced-hook coupling itself.

* [Short hooks](reductions/point-hook.md) admit a candidate
  $\widetilde O(N(1+a))$ coupling on arbitrary shapes for shorter
  arm $a$. In the [hook transition model](reductions/point-hook.md#5-a-sharp-asymptotic-transition-count)
  the two-row support from the trivial shape is known exactly.
  Implementing $D$ takes $(1+o(1))N/a$ transitions for
  $1\ll a\ll N$. At high precision two transitions suffice
  only with both hooks balanced. These are counts of allowed
  shape changes, with no elementary gate lower bound implied.
* [Split coordinates](reductions/exchange-phase.md) give an exact
  conjugated sign and a Hahn exterior power on rectangular channels.
  A fixed contiguous split still incurs quadratic routing in the
  adjacent-action model.
* [Staircase Clifford operators](spin/spin-phase.md) give a two-call
  swap of an implicit spin factor. The natural uniform embedding
  can be exponentially ill-conditioned even on one balanced hook.

## Growing additions with repeated copies

For $A=(r^p)$ with $p=O(r)$, the [matrix construction](marks/mark-transport.md)
allows an arbitrary $k$-box diagram added to one rectangle in each
output pair. The [companion extension](marks/mark-companion.md) also
allows one box on the second rectangle in each pair. With $k$ total
extra boxes per pair the proposed gate count is
$\widetilde O(\operatorname{poly}(k+1)p(p+r+k)+\exp(O(k\log(k+1))))$.
It is quasilinear for $k=o(\log m/\log\log m)$ on $m=2pr+k$
letters. The [copy tests](../../tests/test_mark_transport.py) show why the
local unitary needs a basis correction. Separate tests cover
[ordered cleanup](../../tests/test_mark_cleanup.py) and the
[central boundary](../../tests/test_mark_companion.py).

For a [single growing horizontal strip](marks/strip-gram.md) on one
rectangle in each pair, explicit branching probabilities remove the
exponential term and allow polylogarithmic strip lengths. These
are analytic circuit bounds with component checks. The general
[crossed transform](recoupling/recoupling-tree.md) still needs other shapes.

## Balanced rectangles with one extra box

Take four margins $\rho=(r+1,r^{p-1})$ on $m=2(pr+1)$ letters.
The [asymmetric construction](marks/box-balanced.md) gives a
**candidate $\widetilde O(p(p+r))$ gate bound**, near-linear in
$m$ for $p=O(r)$. It exposes two letters on one side and resolves
their contents on the other. A [compact implementation](marks/box-walk.md)
represents the required sums of transpositions without expanding
the tensor word. A reciprocal-square estimate on the branching
probabilities keeps the spectral preparation cost within the bound.
The [signed tests](../../tests/test_box_balanced.py) check the complete
small matrices, the two projections and the final copy rotations.
The bound awaits independent review and finite-gate compilation.
The [full QFT](recoupling/recoupling-tree.md) still needs general margins.

The [exact channel count](marks/box-channels.md) gives only one or
two copies per output shape. Every double shape contributes four
independent amplitudes at each input. The [two-box decoder](marks/box-decoder.md)
uses one common rectangular predecessor for all of them. Its
projected paths have Gram eigenvalues in $[1/6,1]$.

The earlier Schur circuit costs $\widetilde O(mp^6+p^{11})$.
For $r=1$ the
[hook network](marks/box-hook.md) instead uses just one growing
Hahn transform and constant-size copy rotations at any height.

An alternative [auxiliary column construction](marks/box-closure.md)
gives a scalar Hahn factorization. For one marked pair there is
a [sharper conditioning bound and incoming circuit](marks/box-input.md)
and an [outgoing polynomial formula](marks/box-output.md).
The balanced circuit above bypasses the remaining cost question
for those outer isometries.

## A fast crossed transform for rectangular margins

For four rectangles of common height, and for two matched pairs
of different heights, the [crossed $9j$ matrix](recoupling/crossed-hahn.md)
is exactly an exterior power of a one-dimensional Hahn transform
in the stated LR convention. The [Jacobi determinant](recoupling/crossed-spectral.md)
fixes the multivariate basis even at repeated eigenvalues.
For four equal $d\times d$ squares the $\binom{2d}d$ channels
use $d$ particles on $2d$ sites.

The [spin circuit](recoupling/hahn-circuit.md) takes $\widetilde O(m)$
gates on $m$ letters. Using a recent quantum Hahn transform
improves this to $\widetilde O(\sqrt m)$ for equal squares with
compact labels. A [second determinant](recoupling/crossed-pieri.md)
handles individual amplitudes when two margins are single rows.
The [full QFT](recoupling/recoupling-tree.md) still requires a fast
unitary for unrestricted margins and LR copy indices.

## Factoring growing squares

The [whole open rectangle](recoupling/square-recoupling.md) factors into
two boundary changes of basis and a **crossed $9j$ transform**.
The latter couples four symmetric-group representations. Its
dimension factors and Littlewood–Richardson copy indices are
essential. The [two-tree QFT](recoupling/recoupling-tree.md) uses this
operation directly. A clean $\widetilde O(m^\rho)$ implementation
of the crossed operation would give $\widetilde O(n^\rho)$ in
balanced coupling bases. Its fast implementation and the cost
of converting those indices to ordinary Young tableaux are open.

The [determinant test and signed complement identity](recoupling/square-gaussian.md)
rule out one exterior transform in the natural hit encoding and
give a shortcut on a family of dense open squares. With $O(r)$
holes in a framed $r\times r$ core, the cost is
$\widetilde O(r^2)+F(O(r))$ up to the smaller conversion terms.
The improvement uses the forced old edges. It does not establish
a general exponent below three halves.

Two other descriptions remove the internal grid shapes. The
[stable-limit construction](recoupling/square-duality.md) uses one closed
matching transform and one lifted skew exchange. The
[panel determinant formula](recoupling/square-panel.md) gives the exchange
through two ordered orthogonalizations of a common Gram matrix.
The numerical references test identities on small instances.
None of the general factorizations is a compiled fast circuit.

## How much routing does the transform require?

For the exact transform with binary one-line inputs and separate
tableaux, [a reduction to data movement](reductions/young-batch.md)
gives an unconditional $\Omega(n(\log n)^{1+c})$ two-qubit bound
at arbitrary depth for **all sufficiently large sizes**. Here $c>0$
is an absolute constant. The proof uses [signed inverse checks](reductions/young-matching.md)
and a [bound for simultaneous reads](reductions/young-static.md).
It extends to clean error at most $2^{-K n\log n}$ for sufficiently
large absolute $K$, with a possible change of exponent.

At fixed clean error below $\sqrt{2-\sqrt2}$, [two inversions with
fixed wiring](reductions/young-lookup.md) give an unconditional
$\Omega(n\log n\,(\log\log n)^c)$ two-qubit lower bound at every
sufficiently large size, for an absolute $c>0$. Packing several
lists into each word and [compressing their labels](reductions/young-hash.md)
allows all the necessary predictor widths at the same $n$.
At error at most $1/4$, the [interval argument](reductions/young-predictor.md)
gives the stronger $\Omega(n(\log n)^{1+c'})$ for some $c'>0$
on infinitely many intervals.

For the manuscript's one-line inputs and two binary box-coordinate
lists, put $N=n\lceil\log_2(n+1)\rceil$. At clean isometry error
at most $1/4$, the [hook construction](reductions/young-cones.md)
forces nearly every input bit to reach nearly every bit of the
left tableau. At two-qubit depth $d\le\log_2 N+s$ this requires
at least $(1-o(1))N\log_2 N/2^s$ two-qubit gates. At **arbitrary
depth**, [counting how many distinct strings one qubit can
convey](reductions/young-flow.md) gives $(5-o(1))N$ two-qubit gates
with arbitrary connectivity and free one-qubit gates. The
[parity argument](reductions/young-parities.md) separately gives
$5N-O(n)$ T gates even with free Clifford gates. The
[tests](../../tests/test_young_lower_bounds.py) check the two regular
actions, tableau variations and a phase witness in an induced
representation of $S_9$.

The next results use a different input encoding, by transversal tags.
The [inversion and lower-bound note](reductions/routing-lower.md) gives a
conditional $\Omega(n\log^{3/2}n)$ two-qubit gate bound for **exact**
Young transforms under variable-count Weak #ETH. The reduction realizes
many block shifts with one circuit topology. Its error grows by at most
a factor of four, but the cited routing lower bound requires exact shifts.

The [robust routing argument](reductions/robust-routing.md) gives the same
bound for any fixed clean error below $1/4$ under **two hypotheses**.
The extra assumption is a special case, up to a constant factor, of
Bugár's open question on additivity after smoothing. Independently,
a shift-equivariant code turns arbitrary constant-error routes into
exponentially accurate tensor networks with linear overhead. It gives
exact routes under a [Pauli support condition](reductions/robust-routing.md#a-case-with-exact-extraction).

For **approximate** transforms at fixed clean error below $1/2$, every
circuit cut that balances the input bits has size $\Omega(n\log n)$
unconditionally. With $N=n\lceil\log_2(n+1)\rceil$
this forces $\Omega(N^2)$ gates on a line and $\Omega(N^{3/2})$ on a
square grid, even with arbitrary layouts. Beating $\Omega(N)$ for
unrestricted approximate circuits with transversal inputs remains open. The
[small-instance checks](../../tests/test_routing_lower.py) cover inversion,
the shifts, cleanup and the masked decoder.
