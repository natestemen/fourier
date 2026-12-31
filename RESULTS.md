# Results for the symmetric-group QFT

The [QFT guide](docs/qft/README.md) follows the two-index transform from
branching amplitudes to circuits. The [two-page note](docs/qft/research-note/young-qft-note.tex)
summarizes the three-halves construction. The [Hexagon preprint](https://hexagonmath.org/2612.10654v1)
accounts for routing, synthesis and workspace. The [PDF](output/pdf/young-qft-hexagon.pdf)
and [LaTeX source](docs/qft/hexagon/main.tex) are also in this repository.

## Gate bounds and verification

Write $T=2+\lceil\log_2(n+1)\rceil$ and
$\Lambda=T+\lceil\log_2(1/\epsilon)\rceil$.

| Construction | Result | Evidence and limits |
|---|---|---|
| [Three-logarithm follow-up](docs/qft/compiler/three-logs.md) | $O(n^{3/2}\Lambda^3)$ gates and $O(n\Lambda+\Lambda^2)$ live qubits | Proposed analysis with [mass](tests/test_compressed_masses.py) and [walk](tests/test_prefix_launch.py) checks. No formal verification of the new bounds. |
| [Working manuscript](docs/qft/hexagon/main.tex) | $O(n^{3/2}\Lambda^5)$ gates and $O(n\Lambda^5)$ live qubits | [Recurrence and error budget](lean/Fourier/StaircaseCharges.lean) checked. The [compiled bounds](lean/README.md#what-is-still-conditional) remain conditional. |
| [Schedule without slabs, public version 1](https://hexagonmath.org/2612.10654v1) | $O(n^{3/2}\Lambda^7)$ gates and $O(n\Lambda^6)$ live qubits | Earlier exterior circuit and [schedule](docs/qft/routing/slab-free.md). |
| [Earlier slab construction](docs/qft/routing/finite-resources.md) | $O(n^{3/2}T^{54}\Lambda^7)$ gates | [Recursive schedule](docs/qft/routing/three-halves.md) with explicit precision and workspace bounds in the draft. |
| [Formal verification](lean/README.md) | Exact two-index transform and grouped grid identities | The [compiled bounds](lean/Fourier/GridCompiled.lean) require local circuit segments and a proof of their total cost. |
| [Exact lower bound at all large sizes](docs/qft/reductions/young-batch.md) | $\Omega(n(\log n)^{1+c})$ two-qubit gates for some $c>0$ at arbitrary depth, for every sufficiently large $n$ | Unconditional proof for the exact transform and clean error $\le 2^{-K n\log n}$ for sufficiently large absolute $K$. Binary one-line inputs and separate tableaux. Uses [signed matching tensors](docs/qft/reductions/young-matching.md) and [fixed tables](docs/qft/reductions/young-static.md). New reduction not formally verified. |
| [Constant-error lower bound at all large sizes](docs/qft/reductions/young-lookup.md) | $\Omega(n\log n\,(\log\log n)^c)$ two-qubit gates for some $c>0$, at arbitrary depth and every sufficiently large $n$ | One-line inputs and separate tableaux. Any of three fixed error bounds suffices. Clean error below $\sqrt{2-\sqrt2}$, diamond norm error below $1$ after discarding workspace, or root-mean-square column error below $1/\sqrt8$. Uses [sparse parities](docs/qft/reductions/young-hash.md), fixed wiring and the quantum permutation predictor theorem. [Finite checks](tests/test_young_lookup.py). New reduction not formally verified. |
| [Stronger constant-error bound on intervals](docs/qft/reductions/young-predictor.md) | $\Omega(n(\log n)^{1+c})$ two-qubit gates for some $c>0$ on infinitely many intervals, at arbitrary depth | One-line inputs, separate tableau registers and clean error $\le1/4$. [Finite checks](tests/test_young_predictor.py). |
| [Two-qubit lower bound at all large sizes](docs/qft/reductions/young-flow.md) | $(5-o(1))n\log_2 n$ two-qubit gates at arbitrary depth | One-line inputs and both box-coordinate lists, clean error $\le1/4$. [Light cones](docs/qft/reductions/young-cones.md) give $\Omega(n\log^2 n)$ at depth $\log_2(n\log_2 n)+O(1)$. |
| [Clifford+T lower bounds](docs/qft/reductions/young-parities.md) | At least $2\lceil\log_2(n!)\rceil-\nu_2(n!)-1$ T gates for any binary encodings, even with free Cliffords | At error $\le1/4$ the manuscript encoding needs $5n\log_2 n-O(n)$ T gates, $4n\log_2 n-O(n)$ Hadamards and $(14-o(1))n\log_2 n$ gates total in the $H,S,\mathrm{CNOT},T$ library. [Finite checks](tests/test_young_lower_bounds.py). |
| [Other lower bounds](docs/qft/reductions/modular-lower.tex) | $\Omega(n\log n)$ gates for arbitrary bounded arity and encodings | The [routing bounds](docs/qft/reductions/routing-lower.md) use transversal tags and additional hypotheses or connectivity restrictions for higher growth rates. |

## What has been implemented

The [literature review](docs/qft/recent-transforms.md) connects the
new estimates to recent Fourier circuits. [Phase lookups and linear
corner edits](data/qft_phase/README.md) lower the best of three
previous estimates at $n=10{,}000$ from $8.795$ trillion to $4.959$
trillion Toffoli-class gates at operator error $10^{-3}$.
[Checkpointing](data/qft_phase/checkpoints.md) gives $4.406$ trillion
with 124,614 extra growth wires. Keeping all results with affine
work reused gives $4.116$ trillion with about 58.3 million extra
growth wires. The [five comparisons](data/qft_phase/comparison.csv)
are logical resource estimates.

The [local exterior compiler](docs/qft/compiler/exterior-compiler.md)
implements finite-word arithmetic. The [gate-level checks](data/exterior_compile_audit.json)
cover small instances.

The [finite resource comparisons](data/qft_comparison/README.md) use two
baselines. The grid's partial Toffoli count exceeds the whole-transform
count [reported by Rajakumar, Rathore and Zhou](data/qft_comparison/published.csv)
at all five sampled sizes through $n=10^6$. Against the
[repository's direct circuit](docs/qft/compiler/seed-walk-cost.md), the
[first sampled size](data/seed_walk_cost.csv) where the grid budget falls
below the direct generator rotations is $n=22{,}500$ at channel error
$10^{-6}$ with axial lookup on both sides.
Both comparisons use one grid. Compiling the entire recursive circuit
remains open.

## A sufficient condition for an unrestricted transform

**A parity calculation without explicit LR matrices.**
The [single-cut reduction](docs/qft/routing/frame-bridge.md) uses
one standard tableau and one physical column word. An error bound
averaged over the second index at each first-index vector suffices.
The [hit Hamiltonian](docs/qft/routing/ferrers-hits.md) gives that
phase on arbitrary shapes by deleting and restoring one box on
both sides. It uses $O(\log((n+2)/\epsilon))$ color changes per
factor at phase error $\epsilon$. On [two physical words](docs/qft/routing/sign-grid.md)
even integer corner moves with a boundary subtraction give the
correct compression. [Checks](tests/test_ferrers_hits.py) cover
both endpoint corrections and full parity including leakage.

**Quasilinear access to the sum, with a scale factor.**
A proposed [collective row circuit](docs/qft/routing/ferrers-star.md)
and [ordered product circuit](docs/qft/routing/ferrers-batch.md)
implement a whole one-box change of basis including erasure of
the original box. In hybrid coordinates the
[resulting circuit](docs/qft/routing/ferrers-sum.md) gives a
clean block of $H/\min(|I|,|J|)$ for nonempty sets, where
$H(g)=|I\cap gJ|$. It also gives an in-place address change
$u\mapsto g(u)$ and direct parity for a singleton.
These bounds are $\widetilde O(n)$ under the stated circuit
assumptions and need independent review.

**Balanced parity is harder in two restricted models.**
For $n=2m+1$ and two sets of size $m$, the
[shape displacement calculation](docs/qft/routing/ferrers-norm.md)
requires $m-O(\sqrt n)$ degree in the count or that many
address queries at fixed error below one. Repeating a standalone
exact count block in a polynomial therefore costs $\Omega(n^2)$
explicit word-slot touches. A direct change of basis gives a
quasilinear phase in the sector with sign on both display parts.
The unrestricted gate exponent remains unchanged.

[A separate consistency theorem](docs/qft/routing/merge-copy-transport.md)
checks the LR bases by comparing physical grids at different cuts.
On near-square shapes, equivariant generators of the specified
normalized subset form require $\Omega(\sqrt n)$ integrated budget
including squared arity, even at constant exchange score. This
restriction concerns the physical permutation evolution model.

The [reference tableau reduction](docs/qft/routing/frame-anchor.md)
starts from a noisy one-index trial of cost $A$. If its matrix of
coherences with row reading is Hermitian with least eigenvalue
$\alpha>0$ on every shape, the proposed cost for both standard indices
is $\widetilde O((A+n)/\alpha^2)$. An invertible matrix alone may
leave a rotated basis. [Small tests](tests/test_frame_anchor.py) cover
the calibration and complete cleanup through $S_4$. A separate
[purity criterion](docs/qft/routing/frame-resource.md) gives the
exchange of two hidden indices even without a display.

The [scattering formula](docs/qft/routing/frame-geometric.md) changes
the target to two evolutions on permutations. The [dense checks](tests/test_frame_geometric.py)
include all entries through $S_4$. The [balanced tree](docs/qft/routing/frame-tree.md)
absorbs the two evolutions into a single family of list merges with
unit swap weights. Changing the tree affects only the second index.
The [tree tests](tests/test_frame_tree.py) check the relative action
through $S_4$ and the stage generators through $S_5$.
A [partial matching identity](docs/qft/routing/frame-algebraic.md#6-zero-ordinary-letters-and-an-exact-first-row-recursion)
gives a separate first-row recursion. None of these reductions yet
lowers the unrestricted exponent.

The [two-axis refinement](docs/qft/routing/merge-fusion.md)
reduces the rotated transform to scattering a hit count against
the central sum of swaps. The [rectangular solution](docs/qft/routing/merge-hahn.md)
gives a proposed $\widetilde O(1+\min(p,h))$ circuit in compact
coordinates for the two stated margin families, with smaller height
$p$ and minimum width $h$. [Numerical checks](tests/test_merge_hahn.py)
compare against the time-dependent equation and test individual
deformed entries up to $m=10^{12}$. The general cell and
[standard basis correction](docs/qft/routing/merge-gauge.md)
remain open. The [ten-channel test](docs/qft/routing/merge-algebra.md)
rules out a direct two-particle exterior power at generic coupling
for four $(2,1)$ margins. A [separate factorization](docs/qft/routing/merge-charge.md)
handles a symmetric or alternating child in the two-list problem.

An [exact cancellation across the grid](docs/qft/routing/merge-telescope.md)
allows arbitrary consistent choices of basis on internal LR copies,
including identity. It preserves the subword action used to extract
RSK. The replacement gate still has to be implemented on physical
permutations. A single inconsistent phase can already spoil the
subword identity on five letters. [Averaged overlap tests](docs/qft/routing/merge-average.md)
still suffice for RSK with independent arrow phases. On direct sums a
[single balanced cell](docs/qft/routing/merge-exchange.md) and its
adjoint must give hidden left-index exchange on equal shapes.

**Square auxiliaries.** With one square $(q^q)$ on **both** ordinary
margins, the [colored permutation model](docs/qft/routing/merge-square-frame.md)
gives an exact exchange formula for every rank. In compressed coordinates
it gives a proposed quasilinear replacement on $k$ marks, including
repeated copies, for $q\ge Ck$ with a sufficiently large absolute $C$.
Counting [trees of overlapping exchanges](docs/qft/routing/merge-square-frame.md#counting-by-trees-instead-of-chronological-histories)
keeps this ratio independent of the requested precision.
The [fully matched input](docs/qft/routing/merge-square-flow.md)
allows $q\ge8k$ with a permutation as receiver. Both cost estimates use
the proposed shared-partition simulation. At $q=2$ the separate
[determinant formula](docs/qft/routing/merge-square-algebra.md)
has order at most ten for marked shapes of height at most two.
[Exchange and path tests](tests/test_merge_square_frame.py),
[flow tests](tests/test_merge_square_flow.py) and
[determinant tests](tests/test_merge_square_algebra.py) cover finite cases.

The [physical packet problem](docs/qft/routing/frame-packets.md) instead
fixes one right index per four auxiliary positions. On this promise
[square-preserving transfers](docs/qft/routing/merge-square-sample.md)
retain a two-dimensional state after the first deletion. A single
final pulse of the full exchange, after operations preserving which
child holds the largest value, has worst-case overlap at most
$1/\sqrt2$ with the ideal endpoint. [Finite checks](tests/test_merge_square_sample.py)
cover the transfers and exchange bounds. A quasilinear packet merge
and the unrestricted quasilinear QFT remain open.

**Proposed full result for the sign spectator.**
[Joint transport on physical matchings](docs/qft/routing/merge-joint-transport.md)
gives $k\,\operatorname{polylog}((k+2)/\epsilon)$ gates at
$p=k$ with **all marked shapes, ranks and carrier indices**.
It extends to $p\ge k$ at $\widetilde O(p+k)$ physical cost.
This combines the reservoir and first-row reductions below with
a [reverse spin representation](docs/qft/routing/merge-spin-frame.md),
[transport of every exchange](docs/qft/routing/merge-cocycle.md)
and a [filtered amplitude correction](docs/qft/routing/merge-dressing.md).
The proof uses the proposed shared-partition simulation.
The [finite tests](tests/test_merge_joint_transport.py) check
the coupled equations and their signs. A full gate compilation
and the extension to arbitrary ordinary margins remain open.

Several proposed quasilinear circuits implement the physical replacement
under different promises. [Long rows or columns](docs/qft/routing/merge-long-row.md)
allow all hits and growing LR multiplicities when each axis has one
child within polylogarithmically many boxes of a row or column and
all margins have polylogarithmic Durfee size. This includes a
[balanced witness](docs/qft/routing/merge-pulse-bound.md) requiring
$\Omega(\sqrt m)$ rounds of alternating hit and total-shape controls
preserving the sector. [A rectangular spectator](docs/qft/routing/merge-limit.md)
allows arbitrary marked permutations on the fully matched input orbit,
including balanced cuts for a sign spectator. A separate tall-rectangle
regime uses direct rewiring without Fourier calls. A
[signed differential equation](docs/qft/routing/merge-flow.md)
for a sign spectator of size $p$ handles **all** crossing counts
with $k$ arbitrary marks. The proposed physical cost is
$\widetilde O(p+k+k^4/p)$ at $p\ge2k$, quasilinear in the physical
size at $p\ge k^2$. [Canceling disjoint moves](docs/qft/routing/merge-local-flow.md)
reduces the physical bound to $\widetilde O(p+k+k^{5/2}/\sqrt p)$
for $p/k$ above a sufficient polylogarithmic threshold and gives
quasilinear cost throughout $p\ge k^{5/3}$.
[Collective rotations with collision repair](docs/qft/routing/merge-collective.md)
improve this to $\widetilde O(p+k+k^2/\sqrt p+k^4/p^2)$ in the
same asymptotic regime, quasilinear throughout $p\ge k^{4/3}$. A
[bound for local changes](docs/qft/routing/merge-local-flow.md#6-how-far-must-the-outer-circuit-move)
requires $\Omega(k^{3/2}/\sqrt p)$ layers if each changes rank
by a constant and $k\le p\le k^3$. The unrestricted exponent
remains unchanged.

At $p=k$ a [reverse deletion circuit](docs/qft/routing/merge-fixed.md)
proposes $\widetilde O_H(k)$ gates for all columns with at most
$H$ initially missing edges, for any fixed $H$. This includes arbitrary
marked types and unrestricted output ranks. Interpolation over
the size of a retained subset accounts for all repeated edge
choices on the two axes. A [spectral truncation](docs/qft/routing/merge-completion.md)
gives $\widetilde O(k(b+1)^2/\delta^5)$ gates at balance for
at most $b$ input holes if one post-twist marked first row has
length at most $(1-\delta)k$. Neither bound is uniform over
all input ranks at balance. A [fused determinant](docs/qft/routing/merge-determinant.md)
gives individual signed entries for all shapes and all $p\ge k$.
The determinant sums the intermediate channels before normalization.
[Interpolating complete local unitaries](docs/qft/routing/merge-subsets.md)
proposes $\widetilde O(k(b+1)^3)$ gates with at most $b$ input
holes and no marked type restriction.

For **all compatible ranks at $p=k$**, the
[determinant derivative](docs/qft/routing/merge-product.md)
and a [physical source sweep](docs/qft/routing/merge-sweep.md)
give a proposed $\widetilde O(k)$ signed replacement when the
post-twist target first row has length $\widetilde O(\sqrt k)$.
No Fourier labels are supplied. This also gives arbitrarily small
normalized Frobenius error over the whole partial matching space.
A [single circuit](docs/qft/routing/merge-tradeoff.md#4-one-circuit-for-the-entire-tradeoff)
extends this to the span where $(h+1)w=\widetilde O(k)$, for
initial hole count $h$ and post-twist target width $w$. At widths
through $k/2$ on both axes, a [logarithm of weighted deletion](docs/qft/routing/merge-logarithm.md)
and its adjoint leave a residual of constant block normalization.
The [collision echo](docs/qft/routing/merge-echo.md) and
[blank-source construction](docs/qft/routing/merge-vacuum.md)
give a proposed physical cost $O_\eta(k(k/\epsilon)^\eta)$
for every fixed $\eta>0$, on **all ranks** if either marked
width is at most $(1-\delta)k$ for inverse polylogarithmic
$\delta$. This uses an order-averaged bound for every deletion
length and Hermitian evolution of the two logarithms.
The [order estimates](docs/qft/routing/merge-auxiliary.md#7-keeping-track-of-the-order)
sharpen this to $\widetilde O(k\exp(O(\sqrt{\log k})))$.
An [order doubling formula](docs/qft/routing/merge-brackets.md)
reduces the extra factor to $\exp(O((\log\log k)^2))$
at inverse polynomial error.
For every fixed $\tau>0$, the
[auxiliary-target calculation](docs/qft/routing/merge-auxiliary.md)
proposes **quasilinear** physical cost at all ranks when
one specified marked shape has width and height at most
$k^{1-\tau}$. A swap sum with an extra position bounds
brackets of arbitrary fixed order. Constants grow rapidly
as $\tau$ approaches zero. Tracking the order also permits
the box side $k\exp(-c\log k/\log\log k)$ for fixed $c>0$.
[Equal half-width rectangles](docs/qft/routing/merge-auxiliary.md#8-a-fixed-depth-obstruction-at-linear-width)
retain order-$k$ brackets at every fixed depth.

**The rectangular obstruction can be bypassed.**
The [symmetric reservoir](docs/qft/routing/merge-reservoir.md)
realizes the extensive ordered generator by a shared sample of
physical slots. Combined with a [short final interval](docs/qft/routing/merge-cone.md),
this gives a proposed $\widetilde O(k)$ physical circuit at
$p=k$ on the span where **any one** of $h,k-\alpha_1,k-\beta_1$
is at least $\delta k$ for inverse polylogarithmic $\delta$.
All outputs are allowed. It also gives $\widetilde O(k)$ in
matching coordinates on every input at $p\ge(1+\delta)k$,
plus $\widetilde O(p+k)$ for the physical conversions.
[Two first-row extractions](docs/qft/routing/merge-peel-wide.md)
and a [collective correction on the remaining matching](docs/qft/routing/merge-exit.md)
give a proposed **quasilinear** circuit when all three
counts are at most a small constant times $k^{4/5}$.
This also works on the asymmetric ranges (9) and (15)
of the latter note. Separately, [interval symmetry](docs/qft/routing/merge-tableau.md)
gives a cost of $\widetilde O_b(k+(d+1)(w+1)^2)$ when the
occupied shape below a fixed $b$ rows has $d$ boxes fitting
in a $w\times w$ square. The joint transport removes the count
restriction in the small-hole, near-full-width branch.

The [two sweeps](docs/qft/routing/merge-cascade.md) propose
quasilinear cost at width $w=\widetilde O(k^{3/5})$ with
height $\widetilde O(k^2/w^2)$ or less on that axis.
[Sparse Pieri induction](docs/qft/routing/merge-broad.md)
gives another quasilinear range at $k-h=\widetilde O(k^{1/5})$.
See also [dominant-row extraction](docs/qft/routing/merge-peel.md)
for $h\ge(1-10^{-5})k$, both widths within polylogarithmic
distance of $h$, and internal width and height
$\widetilde O(\sqrt k)$ or less.
If compact labels are supplied, the derivative circuit is
quasilinear through width $O(k^{2/3})$.

An earlier bound **with arbitrary marked types and all ranks** uses
[batched swaps](docs/qft/routing/merge-batch-shift.md) in
the [one-spectator shifts](docs/qft/routing/merge-shift.md)
and a collective circuit up to a small remaining gap. It proposes
$\widetilde O(k^{2-\zeta})$ gates at $p=k$ for some absolute
$\zeta>0$. The proof leaves the saving unoptimized.
The [combined circuit](docs/qft/routing/merge-exit.md#10-one-circuit-across-the-ranges)
handles the union of the new balanced ranges without a
supplied flag. The first
[two-letter obstruction and its repair](docs/qft/routing/merge-exit.md#12-the-smallest-failure-of-a-common-correction-angle)
show why adjusting one common angle is insufficient for
the next order. The joint transport addresses both required changes
by moving the action and the zero eigenspace together.

For four margins $(r+1,r^{p-1})$ a [two-column test](docs/qft/routing/merge-probe.md)
gives an error floor tending to $1/20$ for a single exterior
square on five sites in the first case $(p,r)=(2,1)$, allowing
separate rotations within equal-hit, equal-resonance blocks.
The [six-factor identity](docs/qft/routing/merge-six.md) and
[two-mark rule](docs/qft/routing/merge-crystal.md) lead to a
[different circuit](docs/qft/routing/merge-marked.md) costing
$\widetilde O(p(p+r))$ at large coupling on compact channels,
quasilinear for $p=O(r)$. This includes repeated LR copies.
With [two arbitrary added diagrams](docs/qft/routing/merge-diagrams.md)
the classical rule separates the two LR indices and fixes the
total shape at all sizes. For two margins $(r^p)$ and two with $k$
boxes added, [continuous height](docs/qft/marks/mark-continuation.md)
gives a new ordinary copy convention without dense synthesis.
The [quantum fork calculation](docs/qft/routing/merge-marked-growth.md)
gives a proposed $\widetilde O(\operatorname{poly}(k+1)p(p+r+k))$
scattering circuit in compact coordinates at large coupling.
This is quasilinear for $p=O(r)$ and polylogarithmic $k$, including
growing multiplicities. The [horizontal-strip calculation](docs/qft/routing/merge-strip-quantum.md)
supplies an independent phase check. In the
[31-channel radial comparison](docs/qft/routing/merge-marked-growth.md#7-checking-a-genuinely-repeated-block)
the four-copy block has a nontrivial complex rotation. At $g=3.1$
the predicted and measured eigenvalues of its transpose product
agree within $8\cdot10^{-9}$.

[One box on a third margin](docs/qft/routing/merge-third.md)
can split this shape on nine letters. A $\widetilde O(p+k)$
classical reversible test predicts which copy goes to which
shape for arbitrary first and second diagrams. With a
[horizontal third margin](docs/qft/routing/merge-strip.md) we
now get the full signed classical permutation in the same bound,
including both LR copies and the inverse. The strip may occupy
any number of rows. With [four horizontal margins](docs/qft/routing/merge-four.md)
the entire classical permutation costs $\widetilde O(p)$ on
row lengths and cut profiles, even for unequal strip lengths.
For a [general third diagram](docs/qft/routing/merge-stack.md)
the proposed Burge rule passes small checks but its proof
remains open. The quantum rotations still need a general gate bound.
The [Cartan loading analysis](docs/qft/routing/merge-cartan.md)
locates exponential intermediate copy ranks in a remaining basis
conversion and gives a rectangular Bell state construction.

## Quasilinear circuits on invariant inputs

The proposed [character transform](docs/qft/routing/word-roof.md)
uses three oscillator shears to implement the normalized character
table in $\widetilde O(n)$ gates. The
[one-point transform](docs/qft/routing/word-mark.md) extends this
to amplitudes invariant under conjugation by the permutations fixing
one point. Both give ordinary two-index outputs using
[paired tableau preparation](docs/qft/growth/sparse-tableau.md).
[Direct trace comparisons](tests/test_word_mark.py) cover every
entry of the one-point transform through $n=8$. A simultaneous
transform of [many distinguished points](docs/qft/routing/word-mark.md#6-a-sufficient-many-point-case-with-no-closed-cycles)
on alternating orbits would suffice for unrestricted inputs.
Its gate bound is open.

The [window decoder](docs/qft/routing/mark-erase.md) reduces the
compressed one-point matrix to $\widetilde O(\sqrt n)$ gates.
The [growing-mark recurrence](docs/qft/routing/mark-growth.md)
uses $\widetilde O(n+B(\sqrt n+k))$ gates for $k$ marks, where
$B$ bounds $k-1$ plus the ordinary points on the paths from
marks 2 through $k$. This permits $k,B=O(\sqrt n)$ and arbitrary
successor permutations. [Whole matrix comparisons](tests/test_mark_growth.py)
include four marks through $n=6$. With $d$ closed cycles, the
[length-sensitive bound](docs/qft/routing/mark-growth.md#6-very-long-paths-and-the-closed-cycles)
replaces $\sqrt n$ by $\min(\sqrt n,d+k)$. A
[sufficient family](docs/qft/routing/mark-order.md)
with ordinary labels first needs only gaps zero and one, with
linearly many marks. [Shared currents and collisions](docs/qft/routing/mark-current.md)
give an exact compression of commuting operators with quasilinear
evolution on the larger space. A single projected evolution can
still leak constant probability.

## Directions that could change the bound

- The [review of earlier QFT algorithms](docs/qft/origins.md)
  gives two alternative targets. The [cyclic tower](docs/qft/routing/origins-major.md)
  reduces the full transform to a fixed matching phase on the
  hybrid code. The [singlet construction](docs/qft/routing/origins-duality.md)
  proposes a quasilinear physical encoder at a chosen rank
  $O_\delta(n^{1+\delta})$ for fixed $\delta>0$. Joining two
  such encoders gives a [batched circuit](docs/qft/routing/origins-square.md)
  for both outcomes of square exchanges with fixed fresh partners.
  The phase circuit and general path readout remain open.
- [A quasilinear last transfer](docs/qft/routing/color-spherical.md)
  handles growing $t$ and growing rank when the old rows are equal.
  The [physical implementation](docs/qft/routing/color-harmonic.md)
  costs $\widetilde O(qt)$ gates. The full signed column-reading
  seed for those endpoints costs $\widetilde O(q(t+c+d))$ including
  the old array. [Symmetric powers and their duals](docs/qft/routing/color-symmetric.md)
  allow many old plateaus in the final count gate. With
  [two old plateaus](docs/qft/routing/color-mixing.md), normalizing
  each input column separately can yield almost identical outputs
  from orthogonal inputs. These proposals
  have small numerical checks. The unrestricted power remains
  $3/2$.
- [A reduction preserving quasilinear cost](docs/qft/routing/color-quasilinear.md)
  needs a signed word reset at each merge and the embedding of one
  public shape at the root. A [pure-word reduction](docs/qft/routing/word-super.md)
  removes mixed signs below the root conditional on ordinary reset costs.
  A [collective Hamiltonian](docs/qft/routing/word-bath.md) transfers
  at least an eighth of the expected excess negative count in one
  random-time evolution on the padded space. Its synthesis, a pure
  reset and the public embedding remain open.
- [Normalized permutation dynamics](docs/qft/routing/word-alternate.md)
  require $\widetilde\Omega(n^{9/8})$ integrated volume for one tableau
  in the stated polylogarithmic arity and memory model. The result
  places no superlinear power lower bound on general circuits.
- [Colored matchings](docs/qft/routing/color-kernel.md) reduce all passes
  to one normalized isometry on multiplicity registers. The overhead
  alone fits the target with $\tau=1/3$. The
  [content identities](docs/qft/routing/colored-jm.md) and
  [image projector](docs/qft/routing/color-spectral.md) give partial
  circuit constructions. The [balanced multiplicities](docs/qft/routing/color-rank.md)
  require more than a color rotation, and
  [projection from equal squares](docs/qft/routing/color-overlap.md)
  can have exponentially small overlap.
- [Paired LR transfer](docs/qft/routing/color-polar.md) factors the
  full isometry through two polar maps. The [equal-count block](docs/qft/routing/color-tree.md)
  has full rank and condition number $\exp(\Theta(m\log k))$ on
  the balanced staircase. A [unitary rotation](docs/qft/routing/color-pulse.md)
  extracts all hits of one color. [Matched rectangles](docs/qft/routing/color-hahn.md)
  admit a $\widetilde O(m)$ two-color transform from compact labels.
  The unrestricted exponent remains $3/2$.
- [Scattering with memory](docs/qft/routing/color-flag.md) gives an
  exact normalized step per band of a determinant endpoint. The
  [pair filters](docs/qft/routing/color-tiles.md) and their readout
  costs extend to unequal and overlapping rectangles. A
  [four-site witness](docs/qft/routing/color-braid.md) excludes
  chaining the obvious unitary completions.
  [Erasing one position](docs/qft/routing/color-flag.md#erasing-one-marked-position)
  gives a $\widetilde O(q^{7/4})$ final count transfer at $t=1$
  with distinct row lengths. The
  [two-square reduction](docs/qft/routing/color-pair.md) still needs
  an efficient change of continuous coordinates. A subcubic circuit
  for each whole normalized band step would suffice under the
  physical Bell and reset hypotheses.
- [Joint preparation](docs/qft/routing/joint-seed.md) gives a conditional
  power saving for arbitrary paths at endpoints with sufficiently few
  plateaus. One recursive call removes one plateau. The
  [determinant reduction](docs/qft/routing/determinant-seed.md) still
  permits more levels than this saving can cover. The remaining
  [path transform](docs/qft/routing/joint-seed.md#6-a-sufficient-fast-circuit-on-the-paths-alone)
  needs no intermediate path history. The desired cost in (8) is open.
  [Nearly full and nearly empty carrier columns](docs/qft/routing/joint-seed.md#8-full-plateau-count-with-nearly-full-and-nearly-empty-columns)
  give a separate conditional saving even at the full plateau count.
- [Fusing two inversions](docs/qft/routing/pass-fusion.md) joins
  two remaining paths before conversion. The
  [mixed-path bound](docs/qft/routing/mixed-closure.md#5-balanced-columns-with-the-full-count-of-distinct-lengths)
  saves a power for balanced columns with sufficiently uneven
  plateau heights. For equal-height staircases, [hit histories](docs/qft/routing/hit-expectation.md)
  and [multiplicity rank](docs/qft/routing/balanced-rank.md) obstruct
  two approaches to extending this saving. The unrestricted
  exponent is unchanged.
- [Rounded seeds](docs/qft/routing/rounded-seed.md) reduce a sufficient
  short-path preparation to endpoints on a common lattice, under the
  physical Bell state and collective reset hypotheses.

- [Rounded rectangles](docs/qft/routing/rounded-target.md) isolate a sufficient
  target for improving the worst-case three-halves exponent.
- [Equal-frequency signed words](docs/qft/routing/uniform-words.md) reduce
  unrestricted induction to exposing one tableau. The [readout](docs/qft/routing/content-pulses.md)
  and [two-phase reset](docs/qft/routing/cut-phase-pair.md) leave the
  elementary-gate cost of collective evolution open.
- [Bounded displacement](docs/qft/growth/bandwidth.md) and [small residual diagrams](docs/qft/growth/core.md)
  give proposed faster schedules under input promises.

## Supporting work

[Branching matrices](docs/a-matrices.md) covers the reference constructors,
the exact parity split, the cosine–sine counterexample and coherent overlap
encoding. [Induction methods](NEW_METHODS.md) retains the precision
arguments, one-box transport and permutation conversion.
[Alternative reductions](docs/qft/alternatives.md) and [graph-isomorphism measurements](gi/README.md)
have separate guides.
