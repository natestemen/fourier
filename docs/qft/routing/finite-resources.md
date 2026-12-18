# A finite-gate bound for the batched Young transform

**Theorem draft.** This gives a constructive resource argument for
the [three-halves schedule](three-halves.md). The local circuits,
carrier changes, error budget and memory allocation are part of the
argument. The logarithmic powers and cutoff below are sufficient
choices. They are very large. The construction has yet to be compiled
end to end or independently reviewed.

A [later schedule](slab-free.md) replaces the recursive slabs and
recovers both whole-word unsorts. Its cost argument is separate.
The formulas and checks below refer to the original slab schedule.

## 1. Statement

For $n\ge 1$ and $0<\epsilon\le 1/2$, put
$$
 T=2+\lceil\log_2(n+1)\rceil,\quad p=\lceil\log_2(1/\epsilon)\rceil,
 \qquad \Lambda=T+p .
$$
The compiler takes $n,p$ as public parameters. Allow a retained size
register $0\le d\le n$, a one-line permutation of $[d]$ padded with
fixed points through $n$, and clean auxiliary registers. Use the
direct sum $V$ of the real Young Fourier transforms, with ideal output
$$
 |d\rangle\sum_{\lambda\vdash d}\sqrt{d_\lambda/d!}
 \sum_{P,Q\in{\rm SYT}(\lambda)}
 \rho_\lambda(g)_{P,Q}|\lambda,P,Q\rangle |0\rangle_{\rm work}.
$$
Here $d_\lambda$ is the number of standard tableaux of shape $\lambda$.
The words use ordinary box coordinates with inactive slots zero.
At $d=0$ the unique input maps to the empty label. The ideal inverse
has the reverse promise. All scratch, including released input storage,
is included in the comparison.

**Claim.** The uniform circuit family constructed below has clean
isometry error at most $\epsilon/2$ in operator norm. After discarding
work the induced channel has diamond-norm error at most $\epsilon$ on
the valid subspace. The same conclusions hold for the physical adjoint
on the ideal output space. Sufficient bounds are
$$
 \boxed{\begin{aligned}
 G(n,\epsilon)&=O(n^{3/2}T^{54}\Lambda^7)
           &&\text{elementary Clifford+T gates},\\
 S(n,\epsilon)&=O(n T^{54}\Lambda^6)
           &&\text{simultaneously live logical qubits}.
 \end{aligned}}                                               \tag{1}
$$
A deterministic classical compiler uses $n^{3/2}\operatorname{poly}(\Lambda)$
bit operations including output. These are total gate counts in the
bounded-arity model with arbitrary wire connectivity. All data-dependent
table access and shape-dependent arithmetic are paid for in the circuit.

Only the last powers in (1) depend on precision. For inverse-polynomial
error the logarithmic powers combine to 61 and 60, respectively.
The proof uses a different slab count from the original proposal.
The original $J=t^{30}$ gives powers 64 in place of 54 with a sufficiently
large fixed cutoff. Neither choice gives a useful estimate of the
practical crossover with the [direct-induction construction](../../../paper.tex).

## 2. Which exact map is compiled?

The following identities are proved in the linked notes. Preparing
one Fourier column alone would not give the guarantee in §1.

1. **Singleton grid.** [Partial induction](band-grid.md#2-the-uncompressed-boundary-of-a-partial-transform)
   factors $V$ by crossing one domain and one image position at a time.
   At a cut the live matching and the paths form an orthonormal basis.
   A permutation on consecutive positions with the same reach relabels
   pending endpoints and acts by the induced rank permutation on the
   old skew word. This follows by Fourier equivariance at a straight cut
   and commuting the cells outside those positions.
2. **Carrier changes.** For the cut representation $D_0$ of $S_a$,
   prepare the uniform group register, apply its controlled action and
   Fourier transform that register. On any isometric copy $J_\alpha$
   of $\nu$, [Schur orthogonality](carrier-resources.md#2-what-is-called-by-an-extraction)
   gives
   $$
      J_\alpha|j\rangle\longmapsto
      d_\nu^{-1/2}\sum_i|\nu,i,j\rangle J_\alpha|i\rangle .
   $$
   Substituting a seed for $j$ leaves a state in the image of this
   extraction. Its adjoint is therefore called on its promise. Save
   the original index and shape until the chunk is restored. Each
   stable crossing intertwines the two carriers, so temporary changes
   of seed cancel in the transported copy. This works for arbitrary
   superpositions of copies on both axes.
3. **Signed crossings.** Row and column readings give trivial and sign
   runs. Within one rectangle, fix just the exterior assignments.
   The [normalized open boundary](band-grid.md#3-crossing-a-rectangle-with-an-open-boundary)
   factors into signed strip vectors, slot shuffles and a table with
   at most one hit per opposite-sign pair. Remove the slot shuffles
   before consuming the hit bits. The [window determinant](../induction/exterior-lemma.md)
   computes each mixed open cell, including both alternatives for
   its hit. The [mixed ribbon determinant](../induction/two-dimensional.md#5-exchanging-two-adjacent-signed-runs)
   exchanges two runs inside one word. Their local coordinate changes
   have different phases, as specified in [the local circuit proof](../induction/local-circuits.md).
4. **Same-sign panels.** Complete the endpoint of the two horizontal
   lists and use the rounded prefix and vertical suffix of
   [the virtual cut](three-halves.md#31-same-sign-exchange-using-only-a-virtual-suffix).
   Write the virtual induction as $U=WP_0$. The
   [prefix identity](skew-uniform.md#91-canceling-a-prefix-of-the-color-induction)
   gives $UR(g)U^\dagger=W R_{\rm cut}(g)W^\dagger$. Execute the
   inverse suffix, the cut action, then the forward suffix.
   Move pending columns with their runs, include
   $(-1)^{\sum_i n_{iX}n_{iY}}$ for equal negative colors exchanged
   between the two lists, and stably exchange the active subwords.
   This restores the supplied left vector. Its description erases
   against the invariant set of cells. The transposed branch includes
   both changes of tableau gauge and the permutation sign.
5. **Return to the full word.** Group the secondary bands for the
   active exchange, restore every seed, expand the signed words and
   undo routing. The [two bisections](../induction/routing.md#4-reversible-routing-controls-in-near-linear-size)
   implement every controlled permutation by such stable exchanges
   and adjacent generators. In the full grid there is no whole-word
   unsort. At the last cut the two restored axes are the two output
   tableaux of the singleton grid.

These identities prove the ideal action by simultaneous induction on
public width. A panel or full grid uses strictly smaller carrier calls.
At a given width prove the panel, then gather, then arbitrary action,
then full transform. Section 4 below supplies the bases. The binary
refinement of the skew action, Hamiltonian simulation and the
conjectural subcubic rectangle are unnecessary.

## 3. Local circuits and chargeable operations

Call one occurrence of $F(b)$ (Fourier), $B_N(b)$ (panel),
$U_N(b)$ (gather) or $P_N(b)$ (permutation) a **frame**. A frame
has its own local work and a list of child frames, counting repeated
calls and adjoints separately. Define a local slot as one occurrence
of one of the following approximate maps, including its internal
arithmetic, inversions and cleanup. A slot with local tolerance $\xi$
uses $D=T+\lceil\log_2(1/\xi)\rceil$ up to a constant factor.

| Map | Gates | Live qubits |
| --- | --- | --- |
| Mixed open cell in area $A$ | $O((1+\sqrt A)D^7)$ | $O((1+\sqrt A)D^5)$ |
| Ribbon with total interval cap $c$ | $O((1+c)D^7)$ | $O((1+c)D^5)$ |
| Signed conversion with length cap $h\ge1$, interval cap $c$ | $O(h(1+c)D^7)$ | $O((1+h+c)D^6)$ |
| One uniform factorial digit or adjacent Young generator | $O(D^6)$ | $O(D^6)$ |
| One direct Fourier circuit of public bounded size $d\ge1$ | $O(d^{5/2}D^5)$ | $O(dD^3)$ |

The first three rows follow from the [coordinate and phase circuits](../induction/local-circuits.md).
The [finite exterior proof](../compiler/exterior-resources.md) computes
one table of interlacing weights with integer moments, implements
independent amplified particle walks by simultaneous reversible reads
of this table, and conjugates by the signed permutation preparation.
Its [precision schedule](../compiler/exterior-resources.md#2-a-public-precision-schedule)
allocates at most $\xi/2$ to arithmetic and $\xi/2$ to synthesis,
including every reflection and inverse. The walk uses $O(T)$ rounds.
A single joint reflection for all particles would give a different
map. The signed conversion divides its own allowance between successive
deletions. No amplified walk or direct base calls a recursive child.

The [carrier circuits](carrier-resources.md#1-uniform-controls-and-reversible-data-access)
give the fourth row using bounded-word probability rotations.
All rank, sorting, parity and padding operations are exact. There
is no approximation per row of a classical reversible table. A
controllable half-angle word and its physical adjoint cancel the
projective synthesis phase even between coherent sizes. Under a local
enable, first form the conjunction of the predicates. The innermost
rotation is then controlled just once. The classical compiler for
the public words uses the finite-precision single-qubit construction
of [van Melkebeek and Watson, §4](https://theoryofcomputing.org/articles/v008a001/v008a001.pdf#page=26),
as detailed in the exterior proof.

The last row uses the [direct theorem](../../../paper.tex) at a
channel target $\xi$, which even gives clean error at most $\xi/2$.
This includes its own exact promise reflections and precision schedule.
Only bounded bases use this row. In particular the exponent $5/2$
never enters the recursive child sum.

## 4. A public schedule with fixed constants

Set $\gamma=2^{-8}$ and use the following public layout for every
non-base grid and panel. The scales $L,W,Z$ and all band rules are
as in [the three-halves argument](three-halves.md#3-a-panel-at-every-ambient-scale).
Only the slab count and the fixed cutoffs are specialized here.
$$
 \begin{aligned}
 b_0&=2^{4096},\qquad M=2^{160},\qquad
 t=1+\lceil\log_2(2b)\rceil,\\
 w&=\lfloor b/M\rfloor,\qquad J=2^{820}t^{25},\qquad
 u=\lceil w/J\rceil .
 \end{aligned}                                                \tag{2}
$$
For $b>b_0$, $t\ge4099$ and $w\ge 2^{t-3-160}$. This lower bound
is at least $32J^2$ at $4099$ and remains so since
$(1+1/t)^{50}<2$. Thus $J\ge t$, $4\sqrt{2w}\le u\le w$ and
$u\le 2b/(MJ)$. These are the layout conditions for packing
complete columns or rows without a spill. The large constant in $J$
will absorb a constant in the recurrence. Use the following bases.

* At $b\le b_0$ use direct adjacent actions for interval operations.
  At every size also use them if $b^8\le N^3$. A public schedule of
  $O(b^2)$ masked adjacent generators needs only $O(b)$ positions
  and offsets by the [rank implementation](carrier-resources.md#4-additive-gate-and-space-charges).
  For $Z=N^{3/10}b^{1/5}$, the short-interval test gives $b^2\le bZ$.
  In the fixed base range $b^2=O_{b_0}(bZ)$ too.
* At $b\le b_0$ the direct sum for $F(b)$ may loop over its at most
  $b$ nonempty sizes. Convert the active permutation to the paper's
  transversal digits, apply that size's direct circuit, and convert
  its output into the stated coordinates. Use the [rank conversion](../../../NEW_METHODS.md#146-an-actual-peripheral-improvement-near-linear-permutation-encoding)
  and erase fixed padding against the retained size. Implement each
  branch with the exact size predicate computed once. Controlled
  Boolean gates, $T$ and Hadamard have constant-size exact templates.
  Compute the conjunction for $T$, and conjugate a controlled $Z$
  by a Clifford-conjugated $T$ implementing a projective $y$ rotation
  through $\pi/4$ for Hadamard. Include all signs as controlled phases.
  Only the selected circuit acts, with no relative phase freedom.
  Allocate a slot for each nonempty size, reusing scratch serially.
  This costs $O(b^{7/2}D^5)=O_{b_0}(b^{3/2}D^5)$ gates and
  $O(bD^3)$ qubits. At a known root size one branch suffices.
  The empty input has an exact circuit, without a child call.

For larger frames the [transfer count](carrier-resources.md#3-transfer-multiplicities)
bounds the number of calls **to each of** $P_N$ and $F$ from a panel
or grid by
$$
 256 M\ \text{at width }w,\qquad
 256 M^2t^5J\ \text{at width }u.                              \tag{3}
$$
This counts both directions. The first coefficient covers saving and
restoring at most $4M$ chunks. In the second, each of at most
$4M^2t^2$ primary encounters has at most $24J$ primary extractions
and $8J+24Jt^3$ secondary ones. The secondary stages change a whole
group of indices before crossing its pairs. One extraction per pair
would invalidate (3). The children receive their actual subgroup
sizes or supported permutations as data, including for empty slots.

For a grid of cap $b$ set the action ambient cap to $2b$. For other
actions reserve $b$ boxes, so the actual area is at most $N-b$.
Extending an isolated word to child width $v\le b/2$ takes at most
$v$ boxes, leaving area at most $N-v$. Remove them before any
corner-sensitive crossing. Bisections use existing subwords.
All ambient caps are at most $2n$ and all parameters of (2)
are public integers. The comparisons with the powers in $Z,L,W$
can use integer powers and upward rounding.

## 5. Two bounds on the same recursion tree

Give the four frame types two weights. Here and below $W$ denotes
work, replacing the earlier row-length scale. We use $H$ to count
frames and $W$ to bound gate work before logarithmic factors. Put
$q=6/5$.

| Type | $H$ | $W$ |
| --- | --- | --- |
| Panel $B_N(b)$ | $\gamma^2 b^q$ | $\gamma^2 N^{3/10} b^q$ |
| Gather $U_N(b)$ | $\gamma b^q$ | $\gamma N^{3/10} b^q$ |
| Action $P_N(b)$ | $b^q$ | $N^{3/10} b^q$ |
| Fourier $F(b)$ | $b^q$ | $b^{3/2}$ |

Ignore public width zero, for which there is no operation. For either
weight the sum over direct children of a frame is at most $31/32$
of the parent's weight. To verify this for (3), a child of width $v$
contributes at most $2\gamma^{-2}(v/b)^q$ in parent units for either
type of child. Indeed the Fourier child of a panel has the additional
factor $(v/N)^{3/10}\le1$ and the action child of a grid has factor
$2^{3/10}<2$. For $H$ these factors are absent. Summing the two types
and using the upper bounds on $w,u$, the two contributions are at most
$$
\begin{aligned}
 4\cdot256\,\gamma^{-2} M^{-1/5} &=1/64,\\
 4\cdot256\,\gamma^{-2} \cdot 4 M^{4/5} t^5 J^{-1/5} &=1/256 ,
\end{aligned}                                                 \tag{4}
$$
where $2^{6/5}<4$ absorbs the ceiling of $w/J$. This explains the
choice $J=2^{820}t^{25}$. With the older $t^{30}$ the second
contribution instead goes to zero as $1/t$.

For the [gather and action](band-routing.md#4-controlled-action-and-the-full-transform-recurrence)
the two subwidths have ratios $x,1-x$ in $[1/4,3/4]$.
The sum of their $q$-th powers is at most $(3/4)^{1/5}<19/20$.
The gather also calls one panel of at most its own width, costing
at most $\gamma$ in relative weight. The action calls two gathers,
costing at most $2\gamma$. Even $19/20+2\gamma<31/32$.
The bases have no children. The tree is finite by the induction
order in §2.

Sum by tree depth, treating every execution separately. Since
$H\ge2^{-16}$ per nonempty frame, we obtain both
$$
 \#\text{frames}\le 2^{21}n^{6/5},\qquad
 \sum_{\text{frames}}W\le32 n^{3/2}.                           \tag{5}
$$
The first bound has no precision dependence. It counts frames,
not individual gates or the many mixed cells inside one frame.

## 6. An explicit precision rule

For the root $n,p$ use
$$
 a=p+22+\left\lceil\tfrac65\log_2 n\right\rceil,\qquad
 \xi_f=2^{-a-\lceil\log_2 R_f\rceil}.                          \tag{6}
$$
Here $R_f$ is the number of local slots of §3 in frame $f$, or one
if that number is zero. Equivalently use any larger polynomial
public upper bound. Count the padded occurrences in the local schedule
**before** lowering rotations. Count each use of a map and each use
of its adjoint, including masked calls. An exterior invocation inside
a cell or a deletion inside a conversion is already paid for in that
slot. Omit all child frames from $R_f$. A counting pass over the
finite public loops suffices. The size count can also be paired with
its reversed layout so that adjoints have identical parameters.
Use identical parameters and reverse the actual gate list wherever
an exact physical inverse is required. The internal walk schedule
in §3 already does this.

**A formula using just the width.** One can instead take $R_f=b^2$
for $b\le b_0$ and $R_f=b^{10}$ above it. Here is a loose count,
independent of the work estimate in §7. The bases use at most $b$
size branches or $b^2$ adjacent generators. Bisections have at most
$2b$ local switches. At larger grid and panel widths each of
$M,t,J,w,u$ is at most $b$ and $2Mt\le b$ by the layout bounds.
There are at most $b^2$ primary encounters. The total extractions
in (3) require at most $512 b^9$ local digits since each occurrence
uses at most $b$ padded digits. In one primary encounter each band
has at most $(2J+1)w\le 3b^2$ runs of cap at most $b$, hence at most
$3b^3$ pieces even if every piece has cap one. Opposite runs give
at most $9b^6$ crossings. For equal signs the suffix length
$\lceil L\rceil\le b$ follows from $b^8>N^3$, so the two sweeps
use at most $12b^4$ crossings. All primary strip conversions and
shuffle digits fit $100b^4$ slots per encounter, allowing both
ends and two permutations per shuffle. In the secondary exchange
at most $2Jt\le2b^2$ bands have at most $u\le b$ runs each.
Each pair crosses at most twice across all stages, costing at most
$2(2b^3)^2$ mixed crossings in total. Each of at most $6b^2$
stages uses at most $4b^3$ strip conversions. The sum, including
all primary encounters, is less than $b^{10}$ for $b>2^{4096}$.
Interior launches and half-angle rotations are already paid for
inside individual slots.

For example, $n=1000$ and $\epsilon=10^{-6}$ give $p=20$ and
$a=54$. A frame with 1000 slots would give each slot tolerance
$2^{-64}$. This illustrates the rule, not the arithmetic word width
of an entire circuit.

Every complete traversal of the local slots in a frame contributes
at most $R_f\xi_f\le2^{-a}$ to the hybrid bound. Indeed on a clean
promised state $\psi$, for a target isometry $A$ and physical unitary
$\widetilde A$ the identity
$$
 \|\widetilde A^\dagger A\psi-\psi\|
     =\|A\psi-\widetilde A\psi\|
$$
holds with all embeddings understood. For a composite circuit,
replace operations in chronological order with ideal maps. The
difference for each replacement sees the exact ideal prefix, for
which its input promise holds, and a physical unitary suffix. Thus
errors add in norm even when the same scratch carries leakage
through every call. All bounds hold on superpositions of unchanged
controls and tensor with arbitrary reference systems. No resetting,
measurement or postselection of imperfect work is used.

By (5) and (6), the clean isometry error satisfies
$$
 \|\widetilde V-V\|\le 2^{21}n^{6/5}2^{-a}
                 \le 2^{-p-1}\le\epsilon/2 .
$$
The adjoint identity applies to the entire clean image as well.
Expanding $\widetilde V X\widetilde V^\dagger-V X V^\dagger$ into
two differences bounds its trace norm by
$2\|\widetilde V-V\|\,\|X\|_1$, also with an identity on a reference.
Partial trace is a channel of diamond norm one. This proves the stated
channel guarantee.

## 7. Gates, memory and uniformity

By the [per-frame calculation](carrier-resources.md#4-additive-gate-and-space-charges),
a non-base panel has at most $O_M(bZ t^4J^2)$ units of local work,
and a full grid at most $O_M(b^{3/2}t^4J^2)$. The calculation
charges the following operations.

* A primary grid encounter uses $O(J^2w)$ mixed cells, at
  $O(\sqrt b)$ units apiece. There are $O(M^2 t^2)$ encounters.
  The padded lengths and rank routes come from harmonic sums.
* For a mixed panel, split runs at $\lceil Z\rceil$ before conversion.
  There are $O(Jt Z)$ pieces per side with total cap $O(Jtb)$.
  Summing $1+h+k$ over opposite piece pairs fits
  $O(J^2t^2 bZ)$ per encounter.
* For an equal-sign panel, the two suffix sweeps use
  $O(Jt\, b/Z)$ real runs against $\lceil L\rceil$ virtual ones,
  where $L=N^{1/10}b^{2/5}$ and $\sqrt N L=Z^2$. With
  $O(\sqrt N)$ units per cell this fits the same charge.
  Within the active panel the [plateau estimate](three-halves.md#32-paying-for-the-active-panel)
  gives $O(Z)$ corners even during changes of index. Charge
  $O(J^2t^2u)$ ribbon exchanges there. Signed expansion, reseeding
  and reversals at the grouped stages are included in the frame
  calculation.

Each slot uses at least one unit. The bisections and bases of §4 also
use at most a constant times $W T^{54}$ units, with a constant depending
on the fixed cutoff and $\gamma$. Consequently $R_f$ is polynomial
in $n$ independently of $p$, so every $D$ in §3 is $O(\Lambda)$.
This avoids solving a circular precision inequality. Using
$t^4J^2=2^{1640}t^{54}$ and $t\le T$, local gates in each frame are
$O(W T^{54}\Lambda^7)$. Summing by (5) proves the gate bound.

**Space.** On the full grid, keeping a complete compact shape at each
of $b$ possible positions could use order $b^{3/2}$ records. Use
[one moving vertex](../induction/local-circuits.md#moving-the-frontier)
and store the other edges as absolute strip increments. Reconstruct
the two neighbors, clear the old increments, do the cell and recover
the new increments. Consecutive visits in a column require one step,
and a new column at most the number of rows. This adds linear travel
in the padded cell count when both axes are nonempty. The incoming
lengths for the adjoint are the two outgoing lengths of the forward
cell. There is no matching-table search at a crossing.

Thus the per-frame live allocation in the cited calculation, including
the suspended parent's own data during a child, is bounded by
$O(T^{54}\Lambda^6)$ times $b$ for a grid and $Z^2$ for an interval
frame. The virtual list uses at most $O(\lceil L\rceil\sqrt N)=O(Z^2)$
records and $b\le Z^2$. Successive siblings use the same wires. On any
active call stack each scale factor is at most $(2n)^{3/5}b^{2/5}$.
After a bounded number of edges the width decreases by a factor at
most $3/4$, by (2) and the bisections. The sum of these bounds along
one stack is therefore $O(n)$ by a geometric series with ratio
$(3/4)^{2/5}$. This proves the second part of (1), including input,
output, scratch, and all coherent controls. Retaining the gate history
of all children would not give this bound.

**Uniformity.** Integer comparisons determine the shapes of the
public loops, including the direct option and all capacities. The
compiler can visit each frame's local schedule twice, once for the
slot count and once to emit its gates and recurse at child calls.
Skip children in the counting pass. All wire indices, loop counters
and precision specifications have polynomial bit length in $\Lambda$.
Every local unit, including deterministic synthesis of the public
rotations, has polynomial classical cost in $\Lambda$. Thus (5) gives
the stated bit complexity. Shape-dependent data are computed on the
quantum registers themselves. This completes the resource argument.

## 8. What has been checked

The [Lean project](../../../lean/README.md) proves a conditional version
of the clean-error and resource bounds. Its [recursion proof](../../../lean/Fourier/Resources.lean)
uses the counting weight $H$ and bounds every ambient factor by
$(2n)^{3/10}$ for gates and $(2n)^{3/5}$ for space. This gives the
exponents of (1) directly. The [execution schedule](../../../lean/Fourier/Rates.lean)
keeps the parent live and requires a child to finish before its sibling
can run. [FrameOrder](../../../lean/Fourier/FrameOrder.lean) checks the
actual call orders for action, gather, grid and panel, including the
reversed orders. Reversal preserves the peak allocation and the total
cost when the adjoint has the same price. The [precision proof](../../../lean/Fourier/Accuracy.lean)
uses the ceiling in §1 and the dyadic allowances in (6).

The [Young representation](../../../lean/Fourier/Representation.lean)
and [dimension identity](../../../lean/Fourier/Dimension.lean) give an
exact Fourier equivalence. The [singleton sweep](../../../lean/Fourier/ColumnNetwork.lean)
computes it from box contents. Lean also proves
[prefix cancellation](../../../lean/Fourier/VirtualCut.lean) on straight
cuts, [extraction on translated bands](../../../lean/Fourier/BandExtraction.lean)
and [unitarity of the exterior windows](../../../lean/Fourier/WindowUnitary.lean).
The [ordered sweep](../../../lean/Fourier/MovingStream.lean) acts on the
entire word register. Its [horizontal](../../../lean/Fourier/PieriWindow.lean)
and [vertical](../../../lean/Fourier/VerticalPieri.lean) minor formulas
use the current diagrams for every local crossing.
[PhysicalCell](../../../lean/Fourier/PhysicalCell.lean) computes the
same compressed matrix from signed Young columns.
[SweepStrip](../../../lean/Fourier/SweepStrip.lean) derives these columns
from the exact suffix on signed masks. The [rectangle proof](../../../lean/Fourier/FrontierEnds.lean)
constructs the sector decompositions from the actual Young diagrams,
margins and pending matches. The [traversal](../../../lean/Fourier/RectangleSchedule.lean)
counts frontier motion separately from the gate costs of those operations.

[OpenEndpoints](../../../lean/Fourier/OpenEndpoints.lean) proves the
suffix identity in both directions, allowing the exterior tableaux to
be entangled with a cut. [SingletonFourier](../../../lean/Fourier/SingletonFourier.lean)
identifies the ordinary permutation input and the two terminal tableaux.
[SingletonAction](../../../lean/Fourier/SingletonAction.lean) computes
the exact intermediate action on a straight cut. The [mixed exchange](../../../lean/Fourier/RibbonFormula.lean)
and the [panel transport](../../../lean/Fourier/PanelTableAction.lean)
include their signs. [PanelCircuit](../../../lean/Fourier/PanelCircuit.lean)
derives the entire horizontal destination vector with its virtual
chain fixed. [CarrierRelease](../../../lean/Fourier/CarrierRelease.lean)
proves group-register cleanup for arbitrary input vectors.
[ReadingBank](../../../lean/Fourier/ReadingBank.lean) and
[ReadingEncounter](../../../lean/Fourier/ReadingEncounter.lean) check
that once-saved indices can be reused. [SliceOutputs](../../../lean/Fourier/SliceOutputs.lean)
restricts the grid to each fixed exterior assignment. The two
[character conditions](../../../lean/Fourier/SingletonSigns.lean)
give [lossless compression](../../../lean/Fourier/OpenEncoder.lean).
[GridFourier](../../../lean/Fourier/GridFourier.lean) proves the full
ideal grouped grid correct, including the blank final bank.
[GridCalls](../../../lean/Fourier/GridCalls.lean) and
[SecondaryAudit](../../../lean/Fourier/SecondaryAudit.lean) identify
the chronological child lists. The [input conversion](../../../lean/Fourier/SliceBridge.lean)
is a composition of two isometries on the promise.
[OpenLookup](../../../lean/Fourier/OpenLookup.lean) reduces an entry
of that composite to old-word and matching coefficients. The
[primary network](../../../lean/Fourier/PrimaryNetwork.lean) proves
the ideal permutation action. [GridRates](../../../lean/Fourier/GridRates.lean)
and [PrimaryRates](../../../lean/Fourier/PrimaryRates.lean) bound
the respective visit budgets under local price estimates.

[CliffordExecution](../../../lean/Fourier/CliffordExecution.lean)
interprets gate lists and their literal inverses. The reversible
arithmetic includes [products](../../../lean/Fourier/BooleanMultiply.lean)
and [division](../../../lean/Fourier/BooleanDivide.lean).
[SynthesisRates](../../../lean/Fourier/SynthesisRates.lean) verifies the
error and cost of compiled rotation words under the explicit one-wire
synthesis contract and a bound on the computed angle. For integer
probabilities, [ProbabilityRotation](../../../lean/Fourier/ProbabilityRotation.lean)
also supplies the computed angle, including reversible square roots,
rounded CORDIC steps, rational constants and endpoint cases.
[ForcedGrid](../../../lean/Fourier/ForcedGrid.lean) reduces the mixed
window to the free modes and both row-prefix signs.
[ForcedError](../../../lean/Fourier/ForcedError.lean) charges the
single-particle error once per free particle. [FmmRawCircuit](../../../lean/Fourier/FmmRawCircuit.lean)
implements all signed dyadic moments from unsorted padded inputs,
including scratch cleanup and gate and wire counts. The
[full mass circuit](../../../lean/Fourier/FmmMassRates.lean) continues
through the ordinary rounded masses in sorted order. Paired
[prefix queries](../../../lean/Fourier/FmmTwinBank.lean) use one
public tape size for all tree levels.

[SeedSandwich](../../../lean/Fourier/SeedSandwich.lean) prepares and
unprepares the signed state by a reversible sort. Both transfers
together add at most twice the collision norm. The
[degree padding](../../../lean/Fourier/PaddedMinor.lean) introduces
no determinant sign or leakage. The [window bound](../../../lean/Fourier/PaddedWindow.lean)
then needs one particle estimate for the common padded alphabet and
the specified signed endpoint encodings.

[FmmTransduction](../../../lean/Fourier/FmmTransduction.lean) builds
the signed acceptance word from a lookup tape.
[FmmCircuit](../../../lean/Fourier/FmmCircuit.lean) combines two launch
words with explicit reflections and inverses, subject to the launch
accuracy and cost hypotheses. The complete lookup, launch and
many-particle circuits still need a joint implementation proof.

The [batch theorem](../../../lean/Fourier/SweepCircuit.lean) combines
encoded suffix actions into the ideal columns for a single schedule.
The [channel theorem](../../../lean/Fourier/TraceChannel.lean) uses the
operator-dual trace norm. It derives the forward and inverse bounds
after tracing out work, for every finite reference dimension. The
[exterior cost proof](../../../lean/Fourier/ExteriorSteps.lean) supplies
local bounds given the call volumes, encodings, template estimates and
prices. [GridParallel](../../../lean/Fourier/GridParallel.lean)
synchronizes the ideal grid over all input sizes and saved files.
[GridCompiled](../../../lean/Fourier/GridCompiled.lean) derives the
two channel bounds for the actual concatenated gate list from
[local circuit segments](../../../lean/Fourier/GridTape.lean) and
a bill for that list. A uniform Clifford+T emitter providing all
these segments with their accuracy and cost proofs is still open.

The [integer schedule](../../../experiments/three_halves_resources.py)
and [tests](../../../tests/test_three_halves_resources.py) check (2)–(6)
by integer powers and rational comparisons, including widths above
$2^{4096}$ without materializing those arrays. They also exercise the
shared-scratch estimate with complex unitary completions. Other checks
cover [integer moments](../../../tests/test_exterior_resources.py),
[the moving frontier](../../../tests/test_local_circuits.py),
[carrier changes](../../../tests/test_carrier_resources.py),
[the entire small band transform](../../../tests/test_band_grid.py)
and [virtual cuts](../../../tests/test_skew_uniform.py).

The saved [exterior examples](../../../data/exterior_compile_audit.json)
use the earlier bounded executable, with a different mass calculation.
They are evidence for individual circuit components. They do not
certify (1). The very large constants, the proof of every representation
identity at general size and the integration of the finite circuits
are important targets for independent review. There is no exact
finite-gate or sub-three-halves claim.
