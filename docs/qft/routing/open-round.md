# Moving a rounded endpoint through an open growth rectangle

15 December 2026. Attach an auxiliary chain of strips, move it
through the rectangle and erase it. This lets the middle sweep
start at a partition with fewer corners. The identity in §1 is
exact. Its proposed cost assumes the local primitives of
[the three-halves bound](three-halves.md), the
[binary interval refinement](skew-uniform.md#10-binary-refinement-of-the-rounded-endpoint)
and [batched signed preparation](../induction/skew-batching.md).

Let the physical area be bounded by $N=K^2$ up to constant factors.
Use $D\le K^2$ for a public cap on the sum of both lists of full
run lengths after removing exterior slots. A hit contributes one
letter on each axis. Both old chains, all hit positions and all
multiplicities may be in superposition.
For a sparse singleton frontier or a signed rectangle with
$O(K^2)$ total table and boundary input records, the proposed
clean cost in either direction is
$$
 \boxed{\quad \widetilde O\left(
      K^2+ K D (D/K^2)^{1/12}\right).\quad}                    \tag{1}
$$
Fixed factors in the caps can be absorbed by enlarging $K$.
The singleton version stores the pending hits by endpoints.
If using many signed runs, keep the strips by their increment
records, with the total cap stated above. There is no need for
an explicit ambient diagram at each singleton. For the
[open complement](open-window.md) one may take $D$ to be the
smaller total after either encoding. In particular for deficits
$D=O(K^{3/2})$ this gives $\widetilde O(K^{59/24})$, or
$\widetilde O(n^{59/48})$ at $n=K^2$. In the fully active case
$D=\Theta(K^2)$, (1) still costs $\widetilde O(K^3)$.
[Section 6](#6-an-alternative-bound-for-unequal-axes) gives a
separate saving if only one axis is short. Tildes hide fixed
powers of $\log((K+2)/\epsilon)$ for clean vector error
$\epsilon$, including on entangled inputs.

## 1. The boundary identity

First take $p$ vertical runs and a list $B$ of $q$ horizontal
runs, with $pq\le D$ and $p\le\sqrt D$. Let $R,S$ be the
southwest and northeast shapes. A valley from $R$ to $S$ goes
backwards down the vertical chain to $\kappa$, then grows by the
old horizontal strips. Call the open transform $G_B$. A vertical
run has full length $h_i$ and $z_{Bi}$ pending hits. The old
part has length $h_i-z_{Bi}$. Attach a known horizontal chain
$A$ from any $\lambda\subseteq R$ to $R$ at the left of this
path. Use a **normalized signed chain** throughout. Keep $R$ as
an external control, recoverable from the output of the original
rectangle. Write $z_{Ai}$ for the hits in V run $i$ with
partners in the new list $A$ after step 1. The construction uses
four maps.

1. Apply $G_A^\dagger$ to the virtual chain and the old vertical
   chain with vertical lengths $h_i-z_{Bi}$. The still pending
   $B$ table and its old H chain are untouched. This creates
   a new table for $A$. The resulting state is exactly
   the starting cut of the enlarged grid with horizontal list
   $[A,B]$ and southwest shape $\lambda$.
2. Exchange $A,B$ at the input cut. Permute the pending columns
   with their runs. Apply the ordinary stable exchange to the
   **active** H words and include the phase
   $$
                        (-1)^{\sum_i z_{Ai}z_{Bi}}.            \tag{2}
   $$
   The resulting valley has horizontal order $[B,A]$.
3. Process $B$ with vertical lengths $h_i-z_{Ai}$. Its southwest
   neighbor is now $\lambda$. Preserve the remaining pending
   table for $A$. Process $A$ with full lengths $h_i$.
4. Exchange the two full horizontal output words back to $[A,B]$.
   The initial segment is exactly the attached chain ending at
   $R$. Erase it against its controls.

For the proof let $X_{\rm in},X_{\rm out}$ be the two stable
exchanges in the direction $[A,B]\to[B,A]$. Then
$$
     X_{\rm out}^{-1}G_{[B,A]}X_{\rm in}=G_{[A,B]} .            \tag{3}
$$
This is the [frontier intertwiner](band-grid.md#action-of-a-whole-band-at-a-cut),
or its restriction after completing the exterior of the
rectangle by straight paths. In each V run the pending assignments
are in partner order, following the old slots. Reversing the
two partner lists creates exactly $z_{Ai}z_{Bi}$ inversions.
The normalized internal shuffle in each transported H run does
not change. The active slots in each H group are consecutive in
the old subsequence. These facts give (2), including its sign on
a superposition of tables. At the output there are no pending
hits. By the [factorization of the signed shuffles](band-grid.md#3-crossing-a-rectangle-with-an-open-boundary)
the right side of (3) processes $A$ first with the reduced
lengths of step 1. This cancels its inverse exactly. What remains
is the prescribed chain tensored with $G_B$. Intermediate
endpoints, hit counts and old lengths must be allowed to change.
Compute the reduced V lengths from the spectator table in each
sweep. Reverse that computation using the same table before its
hits are consumed. The temporary chain, the cut mask and the
input hit counts therefore leave no extra output labels.

If the shorter list consists of horizontal runs, use the same
identity with the two axes exchanged. Attach vertical strips at
$S$, round row lengths, and exchange the old or full vertical
subwords. In this case the pending partners are in **positive**
horizontal runs, so the input permutation of pending lists has
phase $+1$. No internal order of a transported negative run is
reversed. Equivalently interchange axes in the singleton boundary
calculation before restricting to the same two characters.

## 2. Relative rounding and a cap on all middle vertices

If $D=0$ there is only an empty operation. Otherwise increase
$D$ to $K$ if smaller, which fits the $K^2$ term.
Write $r=D/K^2$. Take $P$ to be the next power of two at least
$r^{-5/6}$ and $L=\lceil K r^{3/4}\rceil$. Write $C=K r^{1/12}$.
Values rounded to integer capacities change only constants.

In the horizontal-chain case round **column heights** of $R$.
Leave heights at least $PL$ unchanged. For a positive height
$v<PL$ in $[2^j,2^{j+1})$, round down to the nearest multiple
of $\max(1,2^j/P)$. Keep zeros fixed. This is a nondecreasing
function with error at most $\min(L,v/P)$. The rounded shape
$\lambda$ has at most $O(P\log(2K))$ plateaus on the short
columns, including the zero tail. There are at most
$O(K^2/(PL))=O(C)$ tall columns. Restore the residual heights
by adding one cell per still unfinished column at each step.
The intermediate heights are componentwise minima of decreasing
sequences and hence partitions. This gives at most $L$ horizontal
strips with total size
$$
                    a\le O(K^2/P)=O(K^2 r^{5/6}).              \tag{4}
$$
Only $O(K)$ plateau records are needed for the initial shape,
with a scan per virtual strip. Use the transposed construction
when attaching vertical strips.

Every vertex of the new $B$ rectangle differs from $\lambda$ by
at most $D$ cells in symmetric difference. From the southwest
corner go up part of the V edge, then right along a horizontal
path. The total number of changed boxes is at most $D$. This
is true for every legal configuration, including variable
northeast endpoints. Charge all tall columns individually.
On a remaining plateau with $d_i$ changes in absolute height,
$m_i$ distinct resulting heights cost at least
$\lfloor m_i^2/4\rfloor$ total absolute deviation from the old
height, allowing changes in both directions. Include a sufficiently
long zero tail to cover newly added columns. Cauchy–Schwarz gives
a bound on every vertex's number of corners
$$
 \widetilde O\left(K^2/(PL)+P+\sqrt{DP}\right)
                    =\widetilde O(C),                         \tag{5}
$$
using $1/K\le r\le1$. In particular large original areas and
staircase endpoints are allowed.

The $pq$ mixed cells in the middle sweep cost $\widetilde O(DC)$.
Use $\widetilde O(C)$ intervals per compact shape as in
[the mixed-cell count](skew-uniform.md#102-coherent-support-through-the-sweep).
Initialize the reduced frontier by merging each increment with
the preceding compact partition. A strip changes at most one
row per old plateau, or has that property on transpose. Thus
the increments fit the same cap. Use ordered lists of increments
for the edges, avoiding a $K$-record scan at each of the $q$
positions. The two virtual sweeps cost
$\widetilde O(KpL)\le\widetilde O(K^3 r^{5/4})$ for $p>0$, within
$\widetilde O(DC)$. This count includes construction of the
virtual increments. A long strip uses compact intervals.

## 3. Long virtual words and unknown active lengths

The two ordinary H exchanges in §1 may involve many more than
$D$ letters. They nevertheless fit (1). Expand the two H paths
to ordinary skew words. Split the **virtual** word into pieces
of length at most $D$ and move the real word past them in order.
Use the public capacity $A=O(K^2 r^{5/6})$ from (4).
In the cut exchange the old lengths come from the column hits,
in the final exchange they are the full lengths. All these
lengths are recovered from unchanged margins and the appropriate
transported table, with no old order register left behind.
A fixed surrounding window or endpoint padding implements a
controlled stable exchange on at most $2D$ letters at each step.
The ambient cap stays $O(K^2)$ including such temporary padding.
The [binary bound](skew-uniform.md#10-binary-refinement-of-the-rounded-endpoint)
charges
$$
 \widetilde O\left((1+A/D)K^{1/2} D^{5/4}\right)
         =\widetilde O(K^3 r^{13/12})=\widetilde O(DC).
$$
Even routing the entire word on each invocation uses only
$\widetilde O((A+D)^2/D)=\widetilde O(K^2)$ gates.
No signed restriction is required between two successive pieces.
For each of the two word exchanges, recompress only after all
pieces have crossed. The composite permutation preserves the order
within each run even when a piece boundary divides that run.

For signed expansions and their inverses use the
[one-level batching bound](../induction/skew-batching.md) at chain cap
$O(K)$ and total harmonic capacity $\widetilde O(A+D)$.
This costs $\widetilde O(K^{2/3}(A+D))\le\widetilde O(DC)$
because $r^{-1/4}\le K^{1/4}$. Rank the run lengths by size
for physical capacity assignment only. Run $i$ by rank needs at
most $(A+D)/i$ slots. The active lengths used for the cut
conversion are known from the margin and table. Restore the
physical run order by sorted joins. In particular this accounting
includes decompression of the virtual strip list before each
ordinary exchange. No temporary term proportional to $K A$
is used.

## 4. Arbitrary singleton or signed margins

First expand a signed input to the ordinary singleton frontier
including its normalized signed shuffles. A sparse singleton
input is already in these coordinates. At each axis of cap $D$
save its carrier by the [whole-axis extraction](open-window.md#2-paying-for-the-smaller-active-problem).
Each extraction, reseeding or restoration costs a constant
number of controlled actions at cap $D$ and full transforms of
cap $D$, plus reversible sorting. By (1) of
[the three-halves proposal](three-halves.md) and the binary
refinement these cost at most
$\widetilde O(K^{1/2}D^{5/4}+D^{3/2})$. The first term equals
$K^3 r^{5/4}$ and the second is no larger, so both fit $DC$.
Use one chunk per axis, and **dyadic** bands by complete rows
$[2^j,2^{j+1})$ as in that proposal. No subdivision is needed.
Seed horizontally on the smaller band index and vertically on
the other at each meeting. The number of run pairs is at most
$D$ because $2^j\lfloor D/2^k\rfloor\le D$ for $j\le k$.
At least one count is at most $\sqrt D$, as required in §1.
Use the entire cut action for reseeding, with the active rank
permutation and the relabeling of pending endpoints.

Apply §§1–3 to each band pair with its own internal matching
and two old chains. All exterior assignments are spectators.
Even separately restoring each band after each encounter uses
only a polylogarithmic number of calls. Compress and expand at
these boundaries with the same signed preparation and harmonic
capacities, now of total size $\widetilde O(D)$. If the initial
signed lists include many empty or variable runs, compact their
nonempty increments and hit records by sorting before the
conversions. The original margin controls recover this layout.
Restore the saved carrier indices at the end and return to the
requested output basis. This proves (1) under the stated circuit
hypotheses. Only polynomially many local calls occur and no
amplification encloses the new exchanges. Use a clean error
budget and telescope on ideal prefixes in both directions.

The [dense reference](../../../experiments/open_round.py) and
[tests](../../../tests/test_open_round.py) compare the four operations
of §1 with every column of the target, retaining off-seed rows.
For $R=S=(3,1)$, both lists $(2,1)$ and virtual chain
$(1)\to(2,1)\to(3,1)$, the computation has 22 input columns,
75 reached cut labels and 62 off-seed output rows. Omitting
(2) gives operator error above 1.5. The tests cover both
orientations. Geometry checks are separate from these amplitude
comparisons. No complete gate sequence has been compiled.

## 5. Why splitting a fully active square is still expensive

Take a $K$-by-$K$ square with all margins of order $K$. A tile
of side $s$ can have active size $D=\Theta(Ks)$ even when it
contains only $s^2$ hit bits. The new charge per tile in (1),
ignoring the additive $K^2$, is of order
$K^2s(s/K)^{1/12}$. Multiplying by $(K/s)^2$ gives a budget
of order $K^3(K/s)^{11/12}$. The savings for low total margins
do not yet pay for repeatedly handling those same long edges.
This is a cost calculation for the proposed schedule, with no
lower-bound claim.

## 6. An alternative bound for unequal axes

There is another saving when **only one** axis is small. Let
$1\le J\le H\le N$ be the two total length caps with $N=K^2$,
and use the same sparse frontier or signed input conventions.
Then an alternative cost is
$$
 \widetilde O\left(N+\sqrt{NHJ}+N^{1/3}H J^{1/6}\right).       \tag{6}
$$
For $H=N,\ J=N^{1-\delta}$ this gives exponent $3/2-\delta/6$.
The two axis lengths can be chosen after complementing. The proof
of (6) uses the binary interval action, independently of §§1–3.

Expand once to singleton coordinates. On the long side take
consecutive chunks of public cap
$m=\min(H,\lceil (NJ^2)^{1/3}\rceil)\ge J$, with one chunk on
the short side. Process the long chunks in order. Within each
chunk pair, save and restore the two carriers, use dyadic
complete-row bands and reorient at each band pair. For dyadic
row scales $v,v'$ on the long and short sides, respectively,
the two possible products of the run counts have minimum at most
$$
                \min(v J/v',v' m/v)\le \sqrt{mJ}.
$$
Use the cheaper orientation. Both signs of the mixed cell are
available by reflecting the singleton grid. The number of band
pairs and extractions per encounter is polylogarithmic.
By the binary action and $F(m)$ the extraction work per encounter
is $\widetilde O(N^{1/4}m^{5/4})$, including isolated frontier
padding. The original mixed cells cost $\widetilde O(K\sqrt{mJ})$.
Signed conversions need $\widetilde O(mN^{1/3})$ by the one-level
preparation, including repeated conversion of the short side.
The initial and final signed interfaces use the same bound with
$H$ in place of $m$, plus the layout cost $O(N)$ up to logarithms.

For locality store each short slot's pending partner as a global
long-slot number. In the unvisited long chunks keep the per-slot
flat flags and old letters, without a duplicate partner name.
This is reversible from the original sparse matching. Relabeling
the short side reorders the partner list and preserves every
unvisited flat flag. At the current chunk reconstruct both
directions of the incident matching from that list by sorting.
Inside this chunk, relabelings affect only its own slots and
the short list. Recompress to this storage before advancing.
Carry just the current short path between encounters. More
explicitly, let it run from $X$ to $Y$ and let the next old long
chunk run from $X$ to $X'$. Compute $X'$ from the old chunk,
then clear the separate register for $X$ using $X'$ and that
chunk's increments **before** crossing. The two controls $X',Y$
are invariant. The new short path runs from $X'$ to $Y'$ and the
new long chunk from $Y$ to $Y'$. Compute $Y'$ from the new short
path and erase $Y$ against $Y'$ and the new long chunk. The
initial and final moving endpoints are recovered from the two
fixed exterior shapes and the respective short paths. Thus old
interior vertices need never be saved for later uncomputation.
These updates use $\widetilde O(m+J+K)$ additional work per
encounter and $\widetilde O(H+J+K)$ initial work, with no scan
of the long side at each reseeding. The inverse traverses in reverse.

Multiplying by $O(H/m)$ gives the two terms
$N^{1/4}Hm^{1/4}$ and $KH\sqrt{J/m}$, plus the conversion cost.
The first is at most a constant times $N^{1/3}HJ^{1/6}$.
The second has the same bound for $m\asymp(NJ^2)^{1/3}$ and
is $\sqrt{NHJ}$ when $m=H$. This proves (6). Both axes of
a half-filled balanced grid can still have order $N$.
