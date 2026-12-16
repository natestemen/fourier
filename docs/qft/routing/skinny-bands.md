# Elongated bands and the short-interval obstruction

**Scope.** Sections 1–4 handle the [full grid](band-grid.md)
and [long panels](band-routing.md). Section 5 explains where
that particular schedule runs out of slack. Use the
[rounded virtual cut](skew-uniform.md#9-a-different-bound-that-closes-the-short-interval-gap)
for shorter panels. The combined reduction leaves one missing
operation, a balanced open rectangle with a fixed power saving.
[Rounding both exterior shapes](rounded-target.md) further
narrows that hypothesis.

Suppose a mixed **open star rectangle** on at most $R$ runs per
axis, in ambient size $O(R^2)$, can be implemented in
$\widetilde O(R^{3-\Delta})$ gates for a fixed $\Delta>0$.
It must accept arbitrary incoming signed chains, coherent lengths,
both incoming nonempty edges, and internal matching bits. It must
also implement the inverse, with complete-output error controlled.
Assume the [batched skew conversion](../induction/skew-batching.md) or another
conversion costing $\widetilde O(N^{4/3})$ on total padded length
$\widetilde O(N)$ in ambient size $N$.

Under these assumptions there is a power saving in the nonrecursive
work of the full grid and the **long-interval** panel exchanges.
A virtual induction implements a permutation of two panels with the
same open-star operation. The [joint recursive bound](skew-uniform.md#95-conditional-consequence-for-the-full-qft)
then gives a conditional exponent $3/2-s/64$ for the full transform.
The required subcubic open-star circuit remains conjectural.

## 1. Scales

Take $0<s\le\min(\Delta/128,1/128)$ and fix $\ell$ with
$e=1/\ell\le s$. The common ambient cap is $N$. For the panel
analysis let $N^{1-s}\le b\le N$ be its total length. In the full
grid take $b$ comparable to $N$. A chunk has cap
$w=\lfloor b/M\rfloor$ for a sufficiently large fixed $M$.
Write $a=j/\ell$ for band index $j$. As in the band construction,
its height and width have respective bounds
$$
 h_a\le w^{a+e},\qquad v_a\le w^{1-a}.
$$
All counts below allow fixed multiples depending on the subdivision
constants. Empty bands, short final chunks and partial lengths still
have their public slots. For band parameters $a\le c$, use three cases.

* If $c-a\ge5s$, the mixed orientation H on $a$, V on $c$ costs
  $\widetilde O(\sqrt N\,w^{1+e+a-c})
   =\widetilde O(N^{3/2-4s})$ by the existing cells or exchanges.
* If both bands satisfy $a,c\in[1/2-20s,1/2+20s-e]$, each axis
  has at most $O(N^{1/2+20s})$ runs in either orientation. Split
  both axes into groups of cap $R=\lceil\sqrt N\rceil$.
  The $O(N^{40s})$ calls cost
  $\widetilde O(N^{3/2-\Delta/2+40s})$.
* Otherwise, if the first two cases do not apply, both bands have
  small height, or both have small width. In the height case
  $a<1/2-20s$ and $c<1/2-15s$. For small width transpose, replacing
  the two ordered parameters by $1-c-e,1-a-e$.

A group boundary may be placed inside a longer signed run if the
hypothesis also caps each run length at $R$. Refine all such runs
**before** starting the sweep. Expand the original signed sector
to the singleton frontier with its normalized matching shuffles,
then compress consecutive pieces with the restricted character.
Retain the new hit table coherently. Its entries can vary even at
fixed original hit locations because the shuffle distributes each
hit among the pieces. Clear the old table in the change of basis.
Intertwining recovers the original character sector at the far end.
Total length $O(N\log N)$ adds $O(\sqrt N\log N)$ runs, covered
by logarithmic factors. For a balanced virtual left seed in §3, one can instead
split a straight seed run directly when defining its character group.
Applying this refinement to the low-height prefix estimate of §2
would require retaining the original carrier restriction.

Subrectangles within a class pair use the open-boundary rule of
[the grid, §3](band-grid.md#3-crossing-a-rectangle-with-an-open-boundary).
Lay out the dense table once in public blocks of $R$ runs per
axis. Store the sum of the pending bits in each block row and
column. At a block crossing use as local margins the full run
lengths less hits in strictly later partner blocks. Those future
bits remain untouched. Compute their sums from the corresponding
row or column subtotals, then undo the computation after crossing.
Clear the current block's subtotals from its own bits **before**
the oracle consumes it. The row and column controls need at most
$O(R N^{20s})=O(N)$ records for one crossing. The current table
and its two compact boundary paths also use $O(N)$ records.
The total layout and local access charge is therefore
$\widetilde O(N^{1+40s})$, within the $N^{3/2-2s}$ budget
throughout the stated range of $s$. Scanning the full table
at each subrectangle would give the larger exponent $1+80s$.
No subgroup extraction is called at the artificial boundaries.

## 2. Skinny rectangles in the full grid

Order the image classes by **increasing** row exponent and the
domain classes by **decreasing** row exponent. The stable permutations
on the input and their inverses on the Fourier outputs are charged
as in the original schedule. Crossing classes still use the smaller
parameter as H, regardless of which axis it occupies. Process a
northwest order of class pairs in this new order. Reseed at class
boundaries. All bands being reseeded have constant reach.

At a frontier vertex whose image prefix ends in class $j$, the
height of its partition is at most the sum of the heights of the
image carriers in that prefix, including the current band at full
height. The domain prefix likewise bounds the width by the sum of
the corresponding carrier widths. These are support statements on
the seeded image, even if an individual run is in the other orientation.

To see this, commute each prior change of seed back to a choice of
input carrier indices by [the cut intertwiner](band-grid.md).
For a fixed vertex, its northwest prefix rectangle can be processed
first. Later cells leaving the vertex on the frontier cannot alter
its label. Fix the matching to the exterior of this prefix rectangle.
The active positions in each incoming band form a subgroup fixing
all other positions pointwise. Projection on this exterior assignment
commutes with that subgroup. Restricting the carrier to it gives only
subdiagrams of the carrier, by conjugating the active subset to an
initial interval and using Young branching. The shape at the vertex
is the Fourier shape of the active permutation. Its restriction to
the product of those subgroups must contain one of these products of
constituents. A row-reading vector in each constituent is invariant
under the row groups, so the vertex admits a chain of horizontal strips
whose length is bounded by the sum of their heights. Each step can add
at most one row. Column-reading gives the width bound. The same
argument works for a partially traversed band and for a prefix with
no active positions.

For two low-height parameters this gives height
$O_{\ell,M}(N^{c+e})$ throughout the rectangle, and for two
low-width parameters the transposed argument gives the analogous
width bound. A single mixed cell can use that many explicit rows
or columns and the corresponding number of free modes. Allow one
additional temporary row because the output extends one exterior
neighbor by a horizontal strip. The same one-row allowance works
on inversion. The reduced cap is required on the ideal prefix of
the computation. Conversions outside the promise can be completed
by reversible defaults. No intermediate size test is measured.
The charge in the low-height case is at most
$$
 \widetilde O(N^{c+e} w^{1+e+a-c})
 \le \widetilde O(N^{1+a+2e}).
$$
This step uses the full-grid input carrier promise. For an arbitrary
skew interval the same bound on the height of its absolute endpoint
is false.

## 3. Replacing a long panel crossing by a virtual induction

Consider a contiguous pair of bands with prescribed carriers, known
index seeds and total length $d\le2w$ in a skew tableau. Keep the
inner and outer endpoint shapes $\kappa,\mu$ as controls, with
$|\mu|-|\kappa|=d$. Use the [signed color induction](skew-action.md)
on this interval. Supply a virtual left tableau of shape $\mu$.
For the height case let
$$
 T=\lceil N^{c+4s}\rceil.
$$
Fill the first $T$ rows in row order, then the remaining columns in
column order. There are at most $T$ H runs and $N/T$ V runs, up to
rounding. The virtual chain is a single signed-chain basis vector
up to its known phase. Each row and each lower column is straight.
The phase cancels between preparing and erasing the same chain.
Compute its runs as row or column intervals from $\mu$. A scan
of $O(N)$ records and sorted joins suffice, including when the
number of runs is large. There is no need to copy a full ambient
partition for every virtual run. In particular a compact chain
uses **increments**, with the current endpoints materialized as
needed. The old chain reached on inversion is allowed to be
arbitrary and must be retained.

The right action on the color input of $U_A$ permutes the color
word with the parity for each negative color. The action on the
path output is the desired skew Young action. Use $U_A^\dagger$,
the color permutation, then $U_A$. The endpoint $\mu$ is a
retained parameter of the construction. The intermediate state
ranges over the full color space with no projection onto $\mu$.
The virtual tableau is recovered because the action on the
output changes only the right path.
The old chain ending at $\kappa$ is unchanged in the color step.
The virtual left signs and their run layout stay fixed throughout.

For the implementation of $U_A$ orient the right bands V during
the H prefix and H during the V suffix. Use the reverse order in
$U_A^\dagger$. Each right band is a whole interval of labels,
including the positions still assigned to later virtual runs.
At the cut after the H prefix its representation consists of a skew
word on the active positions and a color word on the pending positions.
A subgroup element moves the masks, applies the induced rank
permutation to the active word, and stably reroutes the pending colors,
including the parity of reordered assignments in each negative color.
This follows either from the cut action on the corresponding signed
permutation or by factoring the old-first shuffle in each virtual
run. The cut can thus use the same extraction and reseeding operation
as the full grid. Keep active and pending lists in increasing position
order. The signed shuffle between them is undone or prepared at a
change of representation. The shuffle is the normalized character
vector on binary placements, for which the uniform permutation
conversion suffices. A potentially large same-sign color table for
the **future** suffix is unnecessary. Keep its ordered color records
and compress it only after reseeding, when opposite signs hold.

In the forward direction the H prefix starts at the empty shape
on the left, even though its old strips may be nonempty. Every
prefix vertex has at most $T$ rows. The right active skew word
connects the old endpoint of that prefix to its new endpoint.
The rest of the old chain goes from the old endpoint to $\kappa$.
The V suffix then starts with a nonempty corner and uses the
general open-rectangle promise. These statements apply to every
legal color-side input to the indicated stages, so inversion has
the required support on the transported sector as well.
At the midpoint, any tables for already processed slots have
been erased. The only matching information remaining is the
pending color word and its position mask.

The [partial-cut tests](../../../tests/test_color_cut.py) check both
interior cuts for three colors, all eight choices of signs and
three nonempty old shapes. They compare both the factorization
and the right action with the full color transform. Omitting the
equal-negative-color sign fails the intertwining check.

The color permutation maps each right carrier to its transported
copy, preserving its internal order. It intertwines the chosen
subband indices with their new locations. Commuting the two
changes of index through this action cancels them, including phase,
on returning to the path representation. No assumption about a
canonical multiplicity basis is required.

The two cell costs, omitting fixed subdivision factors, are
$$
 \widetilde O(T^2 w^{1-a})\quad\text{and}\quad
 \widetilde O(\sqrt N\,(N/T) w^{c+e}).
$$
The first exponent in units of $N$ is at most
$1+c+(c-a)+8s\le3/2-2s$, and the second at most
$3/2+e-4s\le3/2-3s$. The role of the adjustable cut is to
make the long V suffix sparse enough while its H prefix still
has small height. For transposed carriers, transpose the entire
skew word by negating contents and multiplying basis words by their
permutation parity relative to a fixed physical box order. Adjacent
Young generators then gain a minus sign by the diagonal content
flip and the reversed parity of swappable words. Include the sign
of the block permutation, $(-1)^{d_1d_2}$, and undo the basis
conversion. Equivalently interchange row and column roles and
characters throughout the virtual construction.

For balanced carriers take $T=\lceil\sqrt N\rceil$ instead.
Both virtual axes have $O(\sqrt N)$ runs. Use the balanced star
hypothesis on the H prefix and V suffix, with the grouping of §1.
This reduces the general ribbon problem at this scale to star
rectangles. It never requires the width of the nonempty old chain
to be small.

## 4. Preventing a quadratic number of expensive recursive calls

A virtual induction for each pair that paid for separate full-width
reseeds would create $O(M^2)$ recursive calls at size $w$. Instead
fix a second constant $J$ after $M$, and put $u=\lceil w/J\rceil$.

For each band whose column lengths are at most $u/2$, use a
column-reading seed and group complete consecutive columns greedily
into slabs of capacity $u$. Every slab but the last has more than
$u/2$ boxes, so there are $O(J)$ public slots. Their widths need
not be fixed. These are translated straight copies by the transposed
complete-row argument of [band routing, §2](band-routing.md).
Use the H and V orientations of the **slabs** within the band.
They multiply the H run count by at most $O(J)$ and preserve the
V count. If columns might be too tall, use the row version with
the opposite default. Choose the rule by public class alone, taking
column slabs below the halfway row exponent and row slabs above
it. At the long-interval scales $w$ grows and the smaller public
dimension is $O(w^{1/2+e})=o(u)$, which justifies the cutoff.
Use bounded-size bases for the finitely many smaller values.
A greedy scan of actual lengths, plus offsets computed from
the saved shape and the public band order, makes these coherent
subintervals available without branching the circuit schedule.
Every assignment of orientations is a prescribed standard index
of the original carrier. All fillings of a single slab with the other
slabs fixed are valid.

Use the original $O_\ell(M)$ chunk extractions of width $w$ for
initial saving and final restoration. Choose these prescribed seeds
directly. The stable group schedule may now reorient both bands
separately even at **each** pair crossing, since changes at the
virtual cut or on the path each use only $O(J)$ extractions of cap
$u$. A constant number of such conversions per pair suffices.
Empty slabs carry the trivial direct-sum branch. This applies also
to collecting and scattering the groups within each panel. All
physical offsets are recomputed from fixed stage identities and
lengths. A stable exchange of two bands preserves their internal
slab order.

The virtual construction needs the two endpoint shapes of its
interval. They can either be supplied by the surrounding tableau
or synthesized from the union of local box records alone. For this
second method, in a changed row use the largest occupied column as
the outer length. In an unchanged row use the next outer length
below, or zero if no lower row changes. Subtract the number of
occupied boxes on each row to get the inner length. This is a valid
pair of partitions. At a gap of unchanged rows, the original inner
length above the gap was at least the original outer length of the
first unchanged row, hence also at least the new outer length
through the gap. All other inequalities follow from the original
endpoints or monotonicity of the new constant stretches. The area
can only shrink. The actual coordinates, and thus every adjacent
generator on the interval, stay the same. The union of boxes is
invariant across its permutation, so the two shapes are erased from
the returned records. This costs $\widetilde O(N)$ per long pair.
For shorter intervals the [compressed reconstruction](skew-uniform.md#92-a-rounded-endpoint-and-all-possible-active-subshapes)
stores unchanged gaps by their endpoints.

For active subsets of slab size $m<u$ the induced rank action may
use an isolated skew word. Append $u-m$ row-one boxes and extend
the rank permutation by fixed points. The skew endpoint of the
active subword, available at the cut from its path, is invariant
under its internal permutation. It recovers the padding for erasure.
A convenient fixed accounting convention gives a parent call of
length $b$ actual ambient cap $N-b$. For a child length $u\le b/2$
the enlarged ambient is at most $N-b+u\le N-u$.
This convention also works for width $w$. A call on a half of an
existing word, including the larger half of an odd split, keeps
the actual ambient unchanged. A stable exchange with unequal band
lengths preserves the order in both blocks. The sign on transposition
uses their actual lengths, including zero. At the root take $N$ a fixed
multiple of the original ambient size. The induction argument
never increases this common parameter with depth.

For a proposed envelope $P_N(b)\le A N^\alpha b^q$ and
$F(b)\le A' b^{\alpha+q}$ with $q>1$ and $\alpha>0$,
the extra recursive charge relative to the panel envelope is at
most a constant times
$$
 M^{1-q}+ M^{2-q} J^{1-q}
 + (A'/A)\left(M^{1-\alpha-q}
          +M^{2-\alpha-q}J^{1-\alpha-q}\right)(b/N)^\alpha .
$$
The constants in front of recursive terms are independent of
$M,J$. Ceilings in the slab caps cost at most fixed factors for
large $w$. Thus one can first choose $M$ and then $J$ to make
this ratio small, including the slack for [the gather and action
recurrences](band-routing.md). There is no extraction per
individual run or balanced subrectangle. The nonrecursive
coefficient can grow with both subdivision constants.

The long-interval nonrecursive costs above are
$\widetilde O_{\ell,M,J}(N^{3/2-2s})$. To use the same budget
as the [short panels](skew-uniform.md#95-conditional-consequence-for-the-full-qft)
take $e\le s/16$, $q=1+s/64$ and $\alpha=1/2-s/32$. Then
$\alpha+q=3/2-s/64$ and
$$
 N^\alpha b^q\ge N^{3/2-65s/64-s^2/64}
                  >N^{3/2-2s}\qquad(b\ge N^{1-s},\ N>1).
$$
Error is charged on the actual clean
isometries, using the ideal prefixes and physical suffixes of the
composition. The number of operations at each size is polynomial
for fixed subdivision constants. The one-budget argument in
[the audit](five-thirds-audit.md) applies to the combined
construction under the circuit hypotheses above.

## 5. Why this does not close the recursion

This comparison concerns the **two-sweep schedule of §3**.
The shorter-interval construction cancels the first sweep and
uses a new endpoint, so its cost has a different dependence on $T$.

For $b=N^x$ and $h=w^a$ in a matching pair of low-height bands,
write $T=N^t$ and ignore band-cutoff slack. The costs of §3
have powers
$$
  2t+x(1-a),\qquad 3/2+xa-t .
$$
To beat $\sqrt N\, b$ on both requires
$$
   1-x+xa<t<1/4+xa/2,\qquad xa<2x-3/2 .
$$
This **fails even at $a=0$ for $x\le3/4$**. It is a limitation
of these sufficient estimates. It does not rule out a different
choice of chain or a faster implementation.

The old mixed routing estimate also fails as a short-interval base
for the desired induction. If $\alpha+q=3/2-\delta$ with
$q>1$, the ratio is
$$
 \frac{\sqrt N\,b^{1+e}}{N^\alpha b^q}
  = N^\delta (N/b)^{q-1} b^e \ge N^\delta .
$$
The direct $b^2$ method is affordable up to
$b\le N^{\alpha/(2-q)}$ for $1<q<2$. This threshold lies below
$\sqrt N$ for the sub-$3/2$ target. At $b\asymp\sqrt N$ a
uniform action bound of this form already demands a power saving
over quadratic gates **in the interval length**. A factor
$\Theta(N/b)$ of disjoint calls at one permutation-routing depth
matters. Merely sharing one virtual left layout between all of
them leaves this factor in the number of right runs.

Deleting unused rows of the ambient shape cannot generally reduce
the effective size. Take $b$ rows of lengths $2b,2b-2,\ldots,2$
and add one box to every row. The interval is an antichain of $b$
boxes, uses all rows and has an ambient of order $b^2$. Its content
differences enter the Young generators, so an arbitrary squeeze of
the spacing is also incorrect. This is a useful test family for a
separate short-interval algorithm. No gate lower bound for it is
claimed here.
