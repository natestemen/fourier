# A banded two-dimensional QFT for the symmetric group

**Research claim, 14 December 2026.** For each fixed integer
$\ell\ge6$, the proposed upper bound for the **full** real Young
Fourier transform of $S_n$ is
$$
     \boxed{\widetilde O_\ell(n^{3/2+1/\ell})\text{ bounded-arity gates}.}
$$
Six bands give **$5/3$**. More generally this would give
$\widetilde O_\eta(n^{3/2+\eta})$ for each fixed $\eta>0$.
The constants can grow very rapidly with $\ell$. The later
[three-halves argument](three-halves.md) changes the panel
recursion to obtain a fixed polylogarithmic loss. The present
note supplies its cut action and mixed-cell identities.
The tilde hides fixed powers of $\log(n+1)+\log(1/\epsilon)$ for
isometry error $\epsilon$, including scratch. There is no unit-cost
indexed memory. This derivation and its gate model need independent
review. The checks are small, dense calculations and schedule tests.

The [15 December proof audit](five-thirds-audit.md) adds an
explicit lookup circuit, a precision budget for the coherent
exterior transform and a rational certificate for the six-band
recursion. It also tests a compressed multi-run rectangle.
The [exterior compiler](../compiler/exterior-compiler.md) gives an explicit
bounded-arity implementation of the strict interlacing transform
with a uniform error budget and recorded finite gate counts.

The [fixed-sign construction](../induction/two-dimensional.md) first makes
both axes of a permutation into signed runs. Equal-sign intersections
are relatively expensive. Here we **change a band's tableau index
during the transform**. Whenever a pair of bands meets, one is
horizontal and the other vertical. In particular the asymptotic
improvement does not require a bound on the average number of corners
of a partition. [A counterexample](grid-obstruction.md) explains
the difficulty with that approach. The online restriction in
[the earlier batch calculation, §6](../induction/batched-induction.md) also
does not apply. A rectangle uses both incoming skew words together
and can consume an internal matching before exposing any individual
outgoing letter.

The proof has two parts. This note gives the full-transform recurrence,
including the action on a partially transformed input. The companion
[band routing note](band-routing.md) proves the simultaneous
recursion for controlled permutations of skew words. They use the
[opposite-sign determinant](../induction/exterior-lemma.md), its
[implementation and the signed interval exchange, §§4–5](../induction/two-dimensional.md),
and the [signed strip induction, §2](../induction/batched-induction.md).

## 1. Why complete rows are useful

Let $F(n)$ implement the direct sum of the transforms on $S_d$,
$0\le d\le n$, with $d$ retained. Let $P_n(b)$ implement a controlled
permutation of $b$ consecutive tableau labels in any ambient shape
of size at most $n$. At this level take a large fixed $M$ and
$w=\lfloor n/M\rfloor$, using direct bounded-size bases for $n<2M$.
Split image and domain labels separately into public consecutive
chunks of capacity $w$, with a possibly shorter final chunk. Inactive
labels beyond $d$ are padding. Each axis has $O(M)$ chunks.

On each chunk extract the irrep and tableau index for its left or
right regular action, save them, and put the carrier in the
row-reading tableau of the extracted shape $\nu$. The extraction
identity is
$$
 E_D J_t|j\rangle=d_\nu^{-1/2}\sum_i|\nu,i,j\rangle J_t|i\rangle,
 \quad
 E_D=(F_a\otimes I)\frac1{\sqrt{a!}}\sum_{g\in S_a}|g\rangle D(g)
$$
on an isometric copy $J_t$ of $\nu$ for a chunk or band of size
$a\le w$. A prescribed change of index uses $E_D$, a swap of the
two known indices, and $E_D^\dagger$. This is a coherent operation
on every multiplicity. The initial saving and final restoration
are the corresponding register transfers in
[§1 of the fixed-sign note](../induction/two-dimensional.md).

Band $j=0,\ldots,\ell-1$ consists of **complete** rows of $\nu$
whose indices are at most $\lfloor w^{(j+1)/\ell}\rfloor$ and,
for $j>0$, strictly greater than $\lfloor w^{j/\ell}\rfloor$.
This includes the first row in band zero. Its labels are consecutive.
With the other rows held fixed, its possible fillings form exactly
one copy of the irrep of the translated straight diagram of those
rows. Every legal filling works. All earlier rows have smaller labels
and later rows larger ones. The content shift cancels in each Young
generator. Different bands give a tensor product of such copies.

The row-reading seed gives H runs, one per row, and the column-reading
seed gives V runs, one per column. Public bounds on their counts are
$$
        H_j=\lfloor w^{(j+1)/\ell}\rfloor,\qquad
        V_j=\lfloor w^{1-j/\ell}\rfloor .
$$
The width bound follows from $i\nu_i\le w$. For $j\le k$ choose H
on band $j$ and V on band $k$. The number of intersections is at most
$$
                  H_jV_k\le w^{1+(j+1-k)/\ell}\le w^{1+1/\ell}.
                  \tag{1}
$$
Each list of run capacities $\lfloor w/i\rfloor$ has harmonic sum
$O(w\log(w+1))$. Empty bands and runs retain their public slots.
Band lengths, orientations and all slot maps are known from the
public stage and the saved irrep shapes.

**Six-band example.** For $w=64$ the row cuts are $2,4,8,16,32,64$.
The respective upper bounds on the numbers of columns are
$64,32,16,8,4,2$. For instance band two against band four needs at
most $8\cdot4=32$ mixed cells. At equality of indices the product
of the two public bounds is $128=64^{7/6}$. The cost per cell is
$\widetilde O(\sqrt n)$ even if the surrounding diagram has many
corners. This example illustrates the count within a pair, before
the constants for grouping, recursion and precision.

Stably gather all bands of a common index across chunks, in increasing
index order, on each axis. On the permutation side this is literal
composition $g\mapsto p_L g p_R^{-1}$, a pair of sorted joins.
On the Fourier side we must undo the two whole permutations by their
Young actions. We pay for those calls in §5.

## 2. The uncompressed boundary of a partial transform

Start with the ordinary **singleton** growth diagram. Rows are image
positions and columns are domain positions. An order ideal $I$ of
processed cells is closed toward the northwest. Its southeast
boundary is a path from the southwest to the northeast corner, with
one step per row and per column. Store

* a matching of still-unprocessed hits, with both endpoints named,
* a shape path starting and ending at the empty shape. On going up
  past a row remove a box if that row has no pending hit. On going
  right past a column add a box if that column has no pending hit.
  For an endpoint still matched outside $I$ the step is flat.

Thus pending rows and columns are in bijection by the stored matching.
The exterior matching uses at most $d$ pairs. Only the active
band rectangle ever needs a dense table. The shape at a boundary
vertex has size equal to the number of hits in the corresponding
northwest rectangle, as determined by the step counts. A vertical segment is read from top to bottom when used as
a growing skew word. Store the box's actual coordinates at each
nonflat position. Starting or ending shapes at specified cuts can
be computed or erased by summing the changes in each row. Even
materializing a bounded number of boundaries by a scan is affordable.

At an available cell replace the path through its northwest corner
by the path through its southeast corner. If either endpoint is
matched outside this cell, its other position is a spectator and
the corresponding flat step passes unchanged. If both are available,
the incoming data are either a match between them or two old boxes.
With the southwest and northeast neighbors $R,S$ fixed this is
exactly the ordinary star/removable-column transform for $R=S$,
or the unique detour for $R\ne S$. Its inverse recovers any match.
In particular the classical matching can be in superposition with
an already processed pair. The number of pending edges is not a
preserved history register.

This specifies a unitary $U_I$ from permutations to the boundary
basis. One way to verify completeness is to invert any legal boundary
one available southeast corner at a time. A flat step with a match
outside the corner passes back unchanged. Two active steps are
inverted by the transpose of their full interlacing block or the
detour. Each recovered state is legal. Independent available corners
use disjoint position pairs and change only their own middle vertex.
A pending edge between them makes the relevant crossings inactive.
Shared exterior vertices are controls. Thus the order within $I$
does not matter. By columns this is precisely successive one-point
induction, so the completely filled grid gives $F_d$ in the convention
$\sqrt{d_\lambda/d!}\,\rho_\lambda(g)_{P,Q}$. Interchanging the
axes gives the same singleton rule, with the two words exchanged.

### Action of a whole band at a cut

Suppose a consecutive band of rows has a common processed width.
For $g$ in its symmetric group let $U$ be the increasing set of its
positions with no pending hit. Relabel pending endpoints by $g$ and
move the active set to $gU$. On the skew word of its $|U|$ old
boxes apply
$$
            \rho\bigl(\operatorname{rank}_{gU}\,g\,
                              \operatorname{rank}_U^{-1}\bigr).
            \tag{2}
$$
Ranks are increasing bijections onto $[|U|]$. Read the word in
increasing row position, reversing the traversal of the boundary.
For a band of columns of common processed height the same formula
uses increasing column order. These actions compose by cancellation
of consecutive rank maps. In particular it is wrong to permute
the old records as classical symbols.

**Intertwining proof.** For the cut after the first $z$ whole domain
columns, fix the images of the remaining domain labels. The map on
the complement is exactly $F_z$ on its increasing ranks. Relabeling
images moves the exterior assignments and left-multiplies the
restricted permutation by the corresponding rank map. Intertwining
of $F_z$ gives (2). On a consecutive band that map is supported on
a consecutive subword and acts by the skew Young matrices. For an
arbitrary ideal where the band has width $z$, move between the
straight cut and that ideal by undoing and doing cells outside
those rows. This can be done via their intersection. Such a cell
does not change the band's old subset or word. If its column is
matched to the band it remains inactive under any band relabeling.
Otherwise its action is independent of the names of those positions.
Any shared endpoint of its path is preserved. Hence it intertwines
(2). This proves the assertion for every such ideal. The column
case follows by reflection, or right multiplication on the restricted
permutation. The conventions give the same real matrices on the
second tableau factor.

This proof concerns the **full** band, including positions assigned
to future cells. Its irrep copy therefore travels with the frontier.
An extraction can change its row-reading index to column-reading,
or back, without knowing the multiplicity or measuring which slots
are still pending. On both sides of a completed band rectangle the
bands again have constant reach. No change of seed is made partway
through an individual rectangle.

### Cost of (2)

Compute the old subset, the new subset, the rank permutation and
the endpoint of the skew word by sorted joins and prefix sums.
Gather the old records in increasing order. There are at most $w$.
If necessary append boxes at the end of row one of the known outer
endpoint until the word has $w$ records. This is a legal skew word
in ambient size at most $n+w\le2n$. Extend the rank permutation by
fixed points and make one $P_{2n}(w)$ call. The total permutation
fixes the added boxes, which erase against the preserved endpoint.
Scatter the result onto $gU$. The matching and rank maps uncompute
from the relabeled endpoints and $g^{-1}$, and the skew endpoints
are invariant. This handles a coherent number of active slots,
including zero. Applying (2) to the permutation side or to a fully
processed axis is the corresponding endpoint case.

The additional reversible work per application is $\widetilde O(n)$
on the uncompressed boundary. $E_D$ uses one such action and one
$F(w)$ controlled by the actual band size. Its adjoint reverses the
same operations. Neither subgroup size nor the number of old boxes
causes a multiplicative loop over possible values.

## 3. Crossing a rectangle with an open boundary

Take a rectangle of one row band and one column band with its top
and left edges exposed and its interior untouched. The two bands
are in opposite orientations. Condition on all pending matching
edges leading **outside** this rectangle. These edges are spectators.
In each signed run delete the positions so occupied, keeping their
slot maps. The remaining positions are either old box steps or
matched inside the rectangle. In particular the surviving positions
may be nonconsecutive within the original run.

The subgroup fixing the deleted positions pointwise acts on the
remaining positions by (2), exactly as for consecutive positions in
their induced order. Its character is the original sign restricted
to this subgroup, since inserting fixed points does not change
permutation parity. Thus within every fixed exterior assignment the
active subsequences are signed runs. No phase relative to the exterior
is to be discarded. Use the **same** active order before and after
the local map. Conditioning here means reversible direct-sum control.

The active input consists of a skew word on each incoming edge and
an internal partial matching. The compressed basis consists of the
two incoming signed chains and the table of internal counts, with
old slots first in each run, followed by matching slots ordered by
partner run. To see this, fix the table. In each run choose the old
slots and partition the rest among the partner runs. The character
on the old slots gives the unique normalized skew vector. The other
slots form a uniform signed shuffle with the indicated canonical order.
An internal cell can have at most one match, since all pairs have
opposite signs. Thus the two shuffles determine the matching, with
no residual within-cell permutations. The coefficients factor because
the position groups on the two axes commute. Prepare or undo these
shuffles by the permutation conversion of
[§2 of the fixed-sign note](../induction/two-dimensional.md). The old slot
counts are determined by the matching table and active margins.

For a **single run pair**, denote the outer neighbors by $R,S$,
the interior old shape by $\kappa$, the new one by $T$, and the
internal count by $s$. With the notation of that note the old
lengths are $h-s,k-s$. For $s=1$ the matched positions $i,j$
have signed amplitude
$$
                 \tau^{h-i}\sigma^{k-j}/\sqrt{hk}
$$
times the two incoming skew vectors. For $s=0$ just the two vectors
remain. On output both words are fully active. The matrix between
these compressed bases is exactly (1) of the fixed-sign note, hence
the exterior transform of its §4.

Here is a way to justify the identification even with a nonempty
old corner on both axes. Complete the local rectangle to a square
of size $N=|S|+h=|R|+k$ with the two runs last. The first $N-h$
image and $N-k$ domain positions are singletons. Process everything
except the last $h$ by $k$ rectangle. The exterior of the displayed
valley now consists of straight paths to $S$ and $R$, which may
be chosen arbitrarily. Every legal valley extends this way. By
§2 this partial transform is onto and intertwines both last-run
groups. The exterior paths are unchanged by the last rectangle.

For an explicit normalization check put $r=|\kappa|$, $a=h-s$ and
$c=k-s$. Use the canonical permutation taking ordered groups
$[r,a,c,s]$ to $[r,c,a,s]$ with internal orders preserved.
Project onto the two characters and normalize, multiplying the
projector by $\sqrt{h!k!/s!}$. Fix an arbitrary tableau $U$ of
$\kappa$ and test the two exterior paths against
$(U,v_\sigma(S/\kappa))$ and $(U,v_\tau(R/\kappa))$ respectively.
These are allowed superpositions since the last rectangle ignores
the exterior paths.

Before projection the partial transform factors into the Fourier
transform of the northwest identity on $r$ labels, followed by
two ordered inductions of $a$ and $c$ labels on its two indices.
Each induction has the identity representative, since its new
labels come last. With this representative the two new skew words
are copied into the corresponding exterior paths. This is just
the identity matrix element in the ordinary induction formula.
Testing those paths fixes the old shape, selects the two prescribed
old skew vectors, and leaves the multiplier
$$
 \sqrt{\frac{d_\kappa}{r!}}\,
 \sqrt{\frac{d_R r!}{d_\kappa |R|!}}\,
 \sqrt{\frac{d_S r!}{d_\kappa |S|!}}
 =\sqrt{\frac{r!d_R d_S}{d_\kappa |R|!|S|!}}.
$$
The partial unitary transports the two character projectors by §2.
The canonical match sits last on both axes. Its overlap with the
normalized incoming shuffles is
$1/\sqrt{\binom hs\binom ks}$ for $s=0,1$. Including the orbit
multiplier therefore multiplies the last display by $\sqrt{a!c!}$.
There is no sum over other incoming valleys after these exterior
tests. In the full transform, testing the same exterior paths and
the two outgoing skew vectors instead gives the matrix element of
the group permutation in (1) of the fixed-sign note, times
$\sqrt{d_T h!k!/(N!s!)}$. Dividing the two nonzero normalization
factors gives exactly
$$
 \sqrt{\frac{d_T d_\kappa}{d_R d_S}
        \frac{h!k!|R|!|S|!}{N!s!a!c!r!}} .
$$
This also checks that no alternating phase is lost in passing from
the domain assignment to the open top edge.

For several runs process the cells in column order. On either
incident run write $m=a+s+f$ for old slots, the current match and
future partners, after removing exterior holes. The signed shuffle
factors into placement of the $f$ labeled partners followed by the
local shuffle on $a+s=m-f$ slots. The counts multiply since
$m!/a!=[m!/(a+s)!]\binom{a+s}{s}$ for $s=0,1$, and permutation
signs multiply. The first placement depends only on the future
partners and $m-f$, both preserved, even as $s$ changes. The
new old word occupies those $m-f$ positions. Clear all original
slot maps and old counts before entering the sweep. Keep only
the path, unspent bits, fixed exterior and band controls.
At the end expand the two new signed chains and
scatter their records into the retained active slots. The external
edges recover the slot maps, so those maps clear. No old subset
within the rectangle survives. This is the ordinary singleton
rectangle restricted to the promised input space. In particular
changing a band index at the next cut is justified by (2).

There is one conversion at either end of a whole band rectangle.
By harmonic padding, skew expansion and compression cost at most
$\widetilde O(w\sqrt n)$ each, plus $\widetilde O(n)$ to handle
the outer path and matching and near-linear work in the table size.
Keep the interior boundary as compact shapes. With a charge of
$\widetilde O(\sqrt n)$ per run pair, a band pair ordered as in (1)
therefore costs
$$
                \widetilde O(n+\sqrt n\,w^{1+1/\ell}).
                \tag{3}
$$
With $r$ row runs and zero-based cell $(i,j)$, the middle path
vertex has public index $r-i+j$ from the southwest. Each cell
reads its two neighbors and consumes its bit. Even an empty run
pays its padded charge and needs the vertex update specified in
[the grid primitives, §3](../induction/two-dimensional.md). There is no
whole-frontier scan, orientation change or recursive call per cell.

## 4. Public order and restoration

After grouping, use a fixed order of the $\ell^2$ rectangles of
**classes** of row and column bands, for instance columns first.
Before a class pair meets, make the lower-index class H and the
higher V, taking the image class H at equality. Reseed every band
of those classes as needed by (2) and extraction. Process all
$O(M^2)$ individual band rectangles in this class pair in ordinary
column order. No further reseeding occurs inside the class pair.
This order is a linear extension of the northwest partial order.
Every band is a consecutive interval with constant reach at each
orientation change. Empty public intervals do not alter that fact.

After the last rectangle restore all bands to row-reading. Undo the
two stable permutations by the corresponding whole-tableau actions,
at most two calls to $P_{2n}(n)$ on padded output words. Restore the
saved original chunk indices with the extraction maps on their
original public intervals and erase the saved shapes. To prove
correctness, move each band index conversion through the partial
intertwiners of §2. The resulting product on each known band index
returns it to its initial state, including phase. The two physical
regroupings then cancel by left and right intertwining, and the
initial and final chunk transfers cancel on every multiplicity.
What remains is precisely $F_d$, coherently in $d$.

## 5. Closing the gate count

Put $q=1+1/\ell$ and $p=q+1/2$. There are $O_\ell(M)$ extractions
and their inverses, since the number of orientation stages depends
only on $\ell$. There are $O_\ell(M^2)$ **nonrecursive** band-pair
operations of cost (3). For a constant $C_\ell$ independent of
$M,n,\epsilon$ this gives
$$
 F(n)\le C_\ell P_{2n}(n)
       +C_\ell M\bigl(P_{2n}(w)+F(w)\bigr)
       +\widetilde O_{\ell,M}(n^p).                         \tag{4}
$$
Calling a smaller transform separately per pair would put $M^2$ in front of
the recursive terms and lose the improvement. The whole-tableau
actions in (4) also cannot be dropped.

In [band routing, §§3–5](band-routing.md), a fixed adjacent panel
exchange of total length $b$ makes $O_\ell(M)$ calls on chunks of cap
$\lfloor b/M\rfloor$. Its other work is
$\widetilde O_{\ell,M}(\sqrt n\,b^q)$ by the signed exchange formula.
The permutation network recurses into two halves, whose $q$-powers
sum asymptotically to the fraction $2^{1-q}<1$ of the parent's.
Induct first on interval length for the controlled actions, then on
the full QFT at the same length. Choose the coefficient of
$P_n(b)\le A'\sqrt n\,b^q$ sufficiently small relative to the
coefficient of $F(n)\le A n^p$ to absorb the first term in (4),
suppressing a common logarithmic factor. Then fix $M$ sufficiently
large to absorb the remaining recursive terms, whose ratios contain
$M^{1-q}$ or $M^{1-p}$. Finally enlarge the common constant for
additive work and bases. The companion proof gives explicit slack
and budgets one tolerance over the whole physical circuit, without
multiplying polylogarithmic overheads at recursive levels.

For $\ell=6$ this gives $q=7/6$ and $p=5/3$. The same proof works
for any larger **fixed** $\ell$. The bounds are asymptotic. They
allow large workspace and constants and do not certify a compiled
implementation, optimality, or priority.

## 6. What the numerical checks cover

[The combined reference](../../../experiments/band_grid.py) uses a straight
chunk as each band so that a change of index is nontrivial even on
four labels. It implements the two subgroup transfers, changes the
indices on open boundaries, evaluates each active run pair by the
determinant, and restores the saved indices. It uses the independent
singleton calculation to enumerate legal boundary labels only.
For ease of verification it expands after every run pair and evaluates
the matrix units by explicit sums. The proposed cost uses a compressed
table throughout one band rectangle.

| Image band sizes | Domain band sizes | Largest entry error against the direct QFT |
|---|---|---:|
| 1, 3 | 3, 1 | $3.89\times10^{-16}$ |
| 3, 1 | 1, 3 | $3.33\times10^{-16}$ |
| 2, 3 | 3, 2 | $2.22\times10^{-16}$ |
| 1, 3, 1 | 3, 1, 1 | $2.78\times10^{-16}$ |

All columns are included. Omitting the changes of index after the
first crossing in the first schedule gives Frobenius error $4.11$.
The tiny examples use prescribed band order, independently of the
large-$w$ power cutoffs. Further checks isolate the following points.

* [The cut calculation](../../../tests/test_frontier_seed.py) checks (2) for
  every admissible adjacent generator on all 98 staircase cuts of
  sizes one through four. It also checks moving exterior labels and
  changing a tableau index on all columns at selected larger cuts.
* [Open rectangles](../../../tests/test_frontier_cell.py) compare 2,352 signed
  input columns with ordinary singleton induction, before projecting
  either output. This tests both incoming shuffle phases and leakage.
* [Band routing](../../../tests/test_band_routing.py) checks translated straight
  copies through eight boxes, a transported index change with padding,
  the public capacity inequalities and stable mixed-only schedules.
  [The permutation tests](../../../tests/test_young_routing.py) trace every
  permutation through size eight and larger cases with odd splits.
* [The exterior and exchange calculations](../induction/two-dimensional.md)
  have separate tests against direct Young action and induction.

Run the central checks in the configured environment with

    .venv/bin/python -m pytest -q tests/test_band_grid.py tests/test_frontier_cell.py tests/test_frontier_seed.py tests/test_band_routing.py tests/test_young_routing.py tests/test_panel_swap.py tests/test_strip_exchange.py tests/test_exterior_window.py

A separate audit should concentrate on the implementation of many
coherent queries to the same interlacing data, the reversible
conversion at open rectangles, and the constants on recursive calls.
The dense references do not compile those operations, test their
asymptotic resource use or provide an independent review of the proof.
