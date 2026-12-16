# A smaller sufficient target for breaking three halves

15 December 2026. **Conditional result.** For the full two-index
Young QFT, it suffices to improve a balanced open rectangle with
*both* exterior shapes rounded. The required faster circuit for
that narrower family remains open. The proof changes the large
balanced calls in [the short-interval reduction](skew-uniform.md#95-conditional-consequence-for-the-full-qft).

Fix **any** constant $0<\xi\le1/4$. Suppose a mixed open growth
rectangle on $O(K)$ signed runs per side in area $O(K^2)$ costs
$\widetilde O(K^{3-\Delta})$ for some $\Delta>0$, subject to
the following promises on the two invariant exterior shapes
$R,S$ in the [open-boundary convention](open-window.md#1-an-exact-change-of-the-two-boundary-bases).

* Both fit inside a square of side $O(K^{1+\xi})$.
* Each has at most $O(K^\xi)$ distinct positive row lengths.
* The row lengths of the southwest
  endpoint and the column heights of the northeast endpoint
  are multiples of a common public power of two at least
  $K^{1-\xi}$ in the orientation with V rows and H columns.
  In the reflected orientation exchange the conditions.

The oracle must handle arbitrary legal incoming chains, hit
tables, coherent lengths, both directions and clean error.
Individual lengths can be capped at $O(K)$. A uniform circuit
for all such data is required, including coherent exterior
labels. The grid need not be square and the two lists can
contain empty slots. Costs include bounded-arity gates, and
tildes suppress fixed powers of the logarithms of size and
inverse clean error. The oracle cost includes all its own
subroutines.

Then under the other gate hypotheses of
[the elongated-band argument](skinny-bands.md), the full
transform has proposed cost
$$
 \widetilde O(n^{3/2-s/64}),\quad
 \eta=\min(\Delta,\xi,1/4)/16,\quad s=\eta/512 .               \tag{1}
$$
In particular, the exponent of the allowed corner count can be
chosen arbitrarily small before looking for the square algorithm.
These promises concern two **exterior shapes only**. They do not
bound the intermediate corner counts by $O(K^\xi)$.

## 1. Rounding both fixed endpoints upwards

First consider a mixed rectangle with $O(K)$ runs per side, both
exterior shapes inside side $B=O(K^{1+\eta})$ and area $O(K^2)$.
Choose a power of two $l$ between $K^{1-4\eta}$ and twice that
quantity. Round every positive row length of $R$ up to a multiple
of $l$, obtaining $R^+$. Round the positive column heights of $S$
the same way to obtain $S^+$. Zero lengths stay zero.
The two diagrams have at most $O(B/l+1)=O(K^{5\eta})$ corners
each. Their new areas increase by at most $O(Bl)=O(K^{2-3\eta})$.
Widths and heights still fit $O(B)$. Since $5\eta\le\xi$ and
$4\eta\le\xi$, the rounded shapes and the public spacing $l$
meet all three promises simultaneously.

Adjoin at most $l$ vertical runs after the original V list.
They grow from $R$ to $R^+$, taking one box on every unfinished
row at each step. Adjoin horizontal runs from $S$ to $S^+$ by
the transposed rule. Each intermediate shape is the componentwise
minimum of the final rounded lengths and the old lengths plus
the step number. These are legal signed chains. Initialize
**all** new hit bits to zero.

Let $J_{\rm in}$ attach the new paths and zero hit bits, and
$J_{\rm cut}$ attach the same data just after the original
rectangle $G$ has been processed. Let $G^+$ be the enlarged
transform and $U$ the sweep of only the added cells, including
their intersection once. Then
$$
                  U^\dagger G^+ J_{\rm in}=J_{\rm cut}G .       \tag{2}
$$
Indeed the original rectangle is a northwest order ideal of
the enlarged grid. One may process it first. Its margins and
old chain lengths are unchanged because all the added hits
are zero. The added data are spectators up to this cut, which
gives (2) by cancellation. Implement $G^+$ by the oracle, apply
the ordinary mixed cells of $U^\dagger$ in reverse order, then
undo $J_{\rm cut}$ by recomputation. Keep $R,S$ as controls
throughout, since rounding can map several shapes to one.
This cleans the auxiliary paths and zero bits coherently on
every input. The adjoint handles every original output.

The additional ordinary work is
$\widetilde O(K(Kl+l^2))=\widetilde O(K^{3-4\eta})$
including the full cost of the intersection and with compressed
vertices. If a length cap is required, refine the added runs
into consecutive pieces of cap $K$ **only at the oracle interface**.
This adds $O(K)$ pieces by the total area bound. Convert first
to ordinary words and then to their shorter signed chains,
preserving all internal superpositions. The added runs have
only old letters at input and only ordinary output chain
letters at output. Thus their refinement introduces only zero
hit bits at input and can be reversed on the oracle output by
intertwining. The number of pieces is computed from the fixed
run lengths, which are available on both sides.
Undo it before processing the added cells individually.
[Signed preparation](../induction/skew-batching.md) charges
$\widetilde O(K^{8/3})$ on $O(K^2)$ total length.
It suffices to make the same refinement for real runs once
before the larger sweep as in
[the existing grouping proof](skinny-bands.md#1-scales),
including normalized placement of any hits. All these costs fit
$\widetilde O(K^{3-4\eta})$.

## 2. The large full grid

Set $K=\lceil\sqrt N\rceil$ for the common ambient cap $N$ in
the [elongated-band schedule](skinny-bands.md). Use its
fixed band width $e\le s/16$ and its ordering of image classes
by increasing row exponent and domain classes by decreasing
row exponent. Separated and elongated pairs keep the estimates
of that schedule. For the remaining balanced pairs each carrier
has row and column caps $O(N^{1/2+20s})=O(K^{1+40s})$.
The image prefix through such a pair has total carrier height
at most this bound times a fixed constant, since earlier
image classes have no larger height cap. The domain prefix
has the analogous width bound. Thus both exterior shapes at
**each subrectangle** in such a pair fit inside side $O(B)$.
This uses the [active subgroup support argument](skinny-bands.md#2-skinny-rectangles-in-the-full-grid),
including the partially processed bands. Its proof applies to
the ideal trajectory, with no measurement of the intermediate
shapes. One may retain full-size registers for failure branches.

Each axis splits into $O(K^\eta)$ groups of at most $K$ runs
after any length refinements. Apply §1 per pair of groups.
Including the extra boundary work gives
$\widetilde O(K^{3-2\eta})$ in total. There is no carrier
extraction at the artificial group cuts.

## 3. The long panels

An arbitrary skew interval can have an endpoint $\mu$ extending
far beyond $B$ in either direction. In the balanced case choose
the virtual left chain in [the panel reduction](skinny-bands.md#3-replacing-a-long-panel-crossing-by-a-virtual-induction)
as follows, with $B=\lceil K^{1+\eta}\rceil$.

1. Fill $\lambda=\mu\cap[B]^2$ by its columns, using at most
   $B$ vertical runs.
2. Fill the portions to the right of the square by rows,
   using at most $O(K^2/B)$ horizontal runs. No row below the
   square can extend beyond its right edge by the area bound
   for sufficiently large $K$.
3. Fill the portions below the square by columns, using at
   most $O(K^2/B)$ vertical runs.

All runs are straight and the left chain is fixed by the
supplied endpoint. Orient the balanced right bands H, V, H in
the three stages, changing their **whole** slab indices when
the virtual prefix changes orientation. Use the reverse order
in the inverse. The old mask, pending colors and active-word
rank permutation are part of these changes as in the original
panel proof. Its cut intertwiner allows any fixed list of
signed left runs. Each extra change costs only one more
constant set of slab transfers. Do not keep an old hit table
as a second description of the cut.

For the first region the right-edge virtual prefixes are
subshapes of $\lambda$. In the inverse sweep visit column
groups from right to left. At each group, both eastern vertices
are inside the square of side $B$. Its southwest shape is a
subshape of the southeast shape along the outgoing horizontal
chain. Its northeast shape is already on the eastern edge.
Thus both exterior labels obey the size promise **before**
calling the inverse. Its restored western chain is inside the
same square by containment, which propagates the bound to the
next column group. At each seed change the action preserves the
new prefix chain and the endpoints of the active word.
For a forward sweep, the ideal input at any group equals the
inverse of that group and the subsequent groups applied to the
ideal final state. The same support argument therefore holds
on the entire forward trajectory, as in
[the binary argument](skew-uniform.md#102-coherent-support-through-the-sweep).
The middle color permutation is the right action, so the final
virtual chain is exactly the supplied one. This reasoning
requires correctness on the ideal trajectory at each crossing,
including all multiplicities. It does not impose a fictitious
balanced shape on the original ambient endpoint.

The first region again uses at most $O(K^{2\eta})$ groups of
run pairs, at $\widetilde O(K^{3-4\eta})$ each by §1. The
other two regions use ordinary mixed cells with no width or
height restriction, at combined cost
$$
 \widetilde O(K\cdot K^{1-\eta}\cdot K^{1+40s})
                 =\widetilde O(K^{3-\eta+40s}).
$$
For these regions keep the long completed left runs compressed,
without splitting them inside the elementary sweeps. A scan
of area $O(K^2)$ for the virtual layout is affordable at
these long scales. There is no crossing between the two sets
of added left runs in the virtual induction itself.

## 4. Composition

The new terms above are all at most
$\widetilde O(N^{3/2-2s})$. Other long pairs use the original
separated or skinny estimates. Short and intermediate panels
use [§9 of the uniform action proof](skew-uniform.md#94-exponents-at-every-short-and-intermediate-scale).
The number of large recursive extractions is unchanged up to
fixed constants, since the virtual chain has two changes of
sign, the group boundaries have no reseeding, and the square
routine is charged at its full gate cost. The
[simultaneous induction](skew-uniform.md#95-conditional-consequence-for-the-full-qft)
therefore gives (1). As usual use a common precision parameter
and a gate hybrid on the ideal prefixes. The oracle is assumed
uniform on all its promised labels and inverses. In particular
an oracle depending on a separately compiled classical value
of an endpoint would not suffice.

The [small checks](../../../tests/test_rounded_target.py) evaluate the
two-endpoint identity, including the recovery of the originally
zero table, and check the geometry of the bulk and two tails.
Rounding external diagrams does not simplify all their internal
paths. Even a rectangular endpoint can contain many different
staircase subdiagrams. The remaining target includes coherent
half-density matching data.
