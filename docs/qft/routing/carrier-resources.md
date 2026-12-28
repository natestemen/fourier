# Coherent carrier changes and the cost of one recursion frame

Consider the [three-halves schedule](three-halves.md) with public node width
$b$, fixed integer $M\ge 4$, and
$$
 t=1+\lceil\log_2(2b)\rceil,\quad w=\lfloor b/M\rfloor,\quad
 J\ge t,\quad u=\lceil w/J\rceil,\qquad 4\sqrt{2w}\le u.
$$
Here $J$ is an integer. The last inequality is imposed only above the
base threshold, where $w\ge2$. It implies $J\le w$, $uJ\le 2w$.
All schedules use public capacities, including empty slots. Define
$Z=N^{3/10}b^{1/5}$ for panel actions with ambient cap $N$ and
use $N=2b$ for the children of a full transform. Put $D$ at least the
binary logarithm of the root size plus the logarithm of inverse local
tolerance, up to a constant additive guard. All precision-dependent
work below is charged to $D$.

Use the [local constructions](../induction/local-circuits.md). One open
cell in area $A$ takes $O(\sqrt A D^7)$ gates and $O(\sqrt A D^5)$
qubits. A mixed ribbon on two lists totaling $c$ records takes
$O((1+c)D^7)$ gates and $O((1+c)D^5)$ qubits. A length-$h$
signed conversion with chain cap $c$ takes $O(h(c+1)D^7)$ gates
and $O((h+c+1)D^6)$ live qubits by recycling the deletion
workspace. These bounds include both directions and the clean
error guarantee. For the remaining controls §1 uses at most
$O(D^6)$ gates per record, so their entire reversible histories
fit $O(D^6)$ qubits per record too.

**Frame bound.** Excluding recursive children, the full transform and
stable panel exchange have the following upper bounds. The first column
counts units of local work independently of precision. Each unit costs
$O(D^7)$ gates and can be charged a constant number of local error
allowances. The last column counts peak live qubits including retained
data but excluding a child's private workspace.

| Node | Local units | Live qubits |
| --- | --- | --- |
| Full transform | $O_M(b^{3/2}t^4J^2)$ | $O_M(b t^4J^2 D^6)$ |
| Panel above the direct cutoff | $O_M(bZ t^4J^2)$ | $O_M(Z^2 t^4J^2 D^6)$ |

In particular $t^4J^2=t^{64}$ for $J=t^{30}$. The proof does not
need this particular choice. The action and gather bisections each
need $O(b)$ additional units and $O(bD^6)$ additional qubits.
The direct option at $b^8\le N^3$ takes $O(b^2)\le O(bZ)$ units and
$O(bD^6)$ live qubits, as explained below.

## 1. Uniform controls and reversible data access

A public array of $s$ records uses fixed comparator networks on
$O(D)$-bit keys and payloads. The arrays here have size polynomial
in the root cap. One sort has $O(sD^2)$ comparators, each costing
$O(D)$ elementary gates by subtraction and controlled swaps.
Retain comparison bits, copy the desired classical function by XOR
and reverse. Segmented prefix sums, ranks, expansion into public slots,
and lookups by sorted joins use $O(sD^3)$ gates and at most as much
workspace. For expansion, put the segment starts in output-rank order
and propagate the last nonempty start to the subsequent output positions.
Never scan the source array once per request. Pointer doubling,
a greedy packing pass, or a divide-by-index tree of sorts fits
$O(sD^4)$ gates. In a greedy pass retain the previous fill and slab
number per item and invert the pass after copying the labels.
All predicates have reversible defaults outside the promise.

For a permutation of $a$ letters use the rank digit
$r_i=1+\#\{j<i:g(j)<g(i)\}$ at $1\le i\le a$. The digit ranges are
independent, with $1\le r_i\le i$. The [two rank conversions](../../../NEW_METHODS.md#146-an-actual-peripheral-improvement-near-linear-permutation-encoding)
take $O(sD^4)$ gates at public cap $s$. For several consecutive variable
groups starting after offsets $p$, assign global digit $p+r_i$ in slot
$p+i$. These are precisely the global ranks of permutations preserving
the groups, since all earlier groups have smaller values. Unused slots
get their own index. This permits one decoder even on a superposition of
different group boundaries.

To prepare one uniform digit, bisect a public binary register from the
most significant bit down. For each prefix intersect its two children
with the allowed range and use their integer counts as the two masses.
Use exact zero-child decisions. The desired amplitudes are the square
roots of the relative counts by telescoping down the tree. For a target
digit error $\tau$, assign operator error at most $\tau/(2m)$ apiece
to the angle arithmetic and rotation at each of the $m=O(D)$ levels.
The [probability rotation](../compiler/exterior-angle-compiler.md)
with $O(D)$ input and precision bits uses $O(D^2)$ arithmetic gates
and $O(D^5)$ gates per level including [synthesis](../compiler/exterior-resources.md#probability-rotations-and-synthesis).
The count including all $m$ levels is
$O(D^6)$ for the **whole digit**, charged one error allowance. Use
the exact circuit adjoint for unpreparation. Controlled rotations use
the phase-cancelling pair of a half-angle word and its actual inverse.
Size masks enter the counts or local predicates. There is no loop over
$a$ and no unknown global phase between sizes.

At a [compressed frontier](five-thirds-audit.md#3-open-rectangles-no-hidden-copies-and-no-long-scans)
each run has ordered old slots and distinct pending partners. At fixed
table, undo a shuffle with $a$ undistinguished old slots by preparing
an independent uniform permutation on these $a$ slots. Inserting the
permuted labels in the old positions gives a uniform permutation of
all slots, by the unique decomposition into placement and internal
order. First cancel the placement character computed in canonical
old-first, then partner order. The old positions are standardized in
increasing order for that parity. The appended permutation is unsigned.
The same decoder and its inverse act in parallel over all runs.
Clear digit data, rank controls, input counts, and all sorting histories
which depend on consumed bits **before** a cell changes the table.
Only fixed exterior holes, public margins and path increments remain
besides the table itself. Each conversion uses linear units in the
padded lengths plus table size. The inverse circuit restores the signed
placement. A simultaneous transposition on opposite characters forbids
multiple hits in a single run pair, so no extra cell permutation occurs.

## 2. What is called by an extraction

For a real Young carrier $J_\alpha$ of partition $\nu$ in a possibly
large representation $D_0$ of $S_a$, the operation
$$
 E=(F_a\otimes I)\,(a!)^{-1/2}\sum_{g\in S_a}|g\rangle D_0(g)
$$
is an isometry. Its coefficient on $|\lambda,p,q\rangle J_\alpha|i\rangle$
at input $J_\alpha|j\rangle$ is
$\sqrt{d_\lambda}\sum_g\rho_\lambda(g)_{pq}\rho_\nu(g)_{ij}/a!$.
Schur orthogonality therefore gives
$$
 E J_\alpha|j\rangle=d_\nu^{-1/2}
       \sum_i|\nu,i,j\rangle J_\alpha|i\rangle.
$$
No matrix on the copy label is chosen. To save an arbitrary index, XOR
the exposed shape into a fresh register, exchange the exposed $j$ with a
blank register, and insert the seed computed from that shape. This state
is in the image of $E$, so $E^\dagger$ returns clean ancillas. Restore by
the inverse operations at the destination. To change known seeds without
a save, transpose the two named indices in the last register, with identity
when they coincide. Any isometric intertwiner carries the displayed
formula to the corresponding formula in the transported copy. This proves
restoration on entangled copies, including relative phases. It also proves
that a clean forward bound for $E$ controls its adjoint on this image:
apply the physical unitary to the difference of inverse outputs. No
assumption about its action on other states is required.

One occurrence of $E$ or $E^\dagger$ uses at most one $F(v)$ and one
$P_N(v)$ at public capacity $v$, in addition to the digit circuit and
sorted routing. Here $a\le v$ is data. At a grid cut the
[whole-band representation](band-grid.md#action-of-a-whole-band-at-a-cut)
acts on the active ranks $U$ by the order-preserving identifications
of $U,gU$ with $[|U|]$ and the bijection $g:U\to gU$ between them.
It separately relabels the pending endpoints. Compute the active ranks,
gather in increasing order, apply the resulting rank permutation, erase
the controls while $U$ is still available, and scatter to increasing
$gU$ while updating the endpoints. The inverse is obtained with $g^{-1}$.
Gather and scatter depend on positions and matching, never on a copied
pre-action tableau. Recover the endpoint of the active subword by a
scan of the entire singleton frontier, adding signed records by row.
Only a bounded number of such scans occurs per extraction.

For an isolated subword of length $a'<v$, append $v-a'$ consecutive
boxes to the first row at its outer endpoint and extend the acting
permutation by fixed points. The desired action is supported on the
original positions, hence preserves that endpoint and the added boxes
on its ideal output. Uncompute them before the next crossing. The
first-row length alone suffices. In a skew panel it can be read from
the endpoint reconstructed from the active records or from the fixed
outer shape. The [gap completion](skew-uniform.md#92-a-rounded-endpoint-and-all-possible-active-subshapes)
preserves all box coordinates, decreases or preserves area and depends
only on the unordered set. The empty word admits the empty completion.
If the parent has area at most $N-b$, the padded child has area
at most $N-b+v\le N-v$, because $v\le b/2$. In a full grid use
$N=2b$. This padding is internal to the supported action. No bound
on corners of a padded path is used in a later ribbon exchange.

All the children execute on every branch, using their own data and
ordinary public inverse schedules. In particular $F(v)$ receives size
$a$, and $P_N(v)$ receives a full permutation, possibly the identity.
A zero active length uses identity data and dummy padding, including
when both panels at a virtual cut are empty. No ancestor adds another
control to each gate of a child. Reversible controls are erased from
the preserved input permutation, saved shapes or transported matching.
No repeated invocation of a child is needed to uncompute its classical
parameters.

## 3. Transfer multiplicities

Count an extraction or its adjoint as one occurrence. Saving and restoring
a chunk uses four. A single change of orientation uses two. At cap $w$
there are at most $2M$ chunks per axis since $b/w<M(1+1/w)$.
This charges at most $16M$ occurrences in all. The ungrouped primary
order has at most $4M^2t^2$ encounters, since a chunk has at most $t$
dyadic bands. There is no final whole-word action.

At each encounter two bands of at most $2J+1$ slabs apiece change to the
new orientations and back. This uses at most $24J$ occurrences at cap
$u$. The orientation changes act on consecutive whole slabs at constant
reach. Each slab is a translated straight shape. A standard tableau of
it has the same Young matrices after translation since contents shift
by a common constant. Its arbitrary standard filling extends with the
other slabs fixed, by the complete-row or complete-column cuts. Thus
the seed changes in §2 are applicable. Slab packing and all orientation
maps are functions of the saved shape. Empty public slots keep their
places in the schedule.

Only a same-sign encounter has a secondary panel. At its virtual cut,
each of the two active counts is at most $w$ on every branch. Split
*each list separately* into exactly $J$ public slots of capacity $u$,
using the first $\min(u,(a-ju)_+)$ positions of slot $j$ on a list
of length $a$. This avoids a spill between the two lists when either
last chunk is short. There are $2J$ chunk saves and restorations,
costing at most $8J$ occurrences. Use the
[grouped exchange schedule](band-routing.md#3-a-panel-schedule-with-linearly-many-reseedings)
with at most $t$ bands per chunk. There are at most $4t$ collection and
reverse-collection stages, $t^2$ group exchanges, and one reset stage.
Change each participating band's current orientation directly to the next
one, with no intermediate reset. Each stage needs at most $4Jt$
occurrences. This costs at most $24Jt^3$ occurrences, since
$t^2+4t+1\le6t^2$. All band-pair crossings inside a stage use the same
orientations. Summing, the number of calls to **each** child type is
bounded by
$$
       16M\quad\text{at }w,\qquad
       4M^2t^2(24J+8J+24Jt^3)\le224M^2t^5J
                  \quad\text{at }u.
$$
The Fourier and action children counted here include adjoints. These
bounds hold without regard to the number of empty slots or the precision.
They allow a common coefficient $256$ in the
[child recurrence](three-halves.md#4-closing-the-recursive-cost-without-an-exponent-loss).

## 4. Additive gate and space charges

Account in the local units of the table. Live record counts below are
inflated by at most $O(D^6)$ for scratch and arithmetic. Records held
across a child call are charged to the parent. Distinct children and
successive local operations reuse a single work pool, with the clean
error hybrid applied to ideal inputs. None of the reversible Boolean
histories used to route controls span the whole sequence of cells.

**Primary layout.** One slab has at most $H_j$ horizontal or $V_j$
vertical runs, where $H_j=2^j$ and $V_j=\lfloor w/2^j\rfloor$.
A run in position $i$ is assigned $\lfloor w/i\rfloor$ slots since
the lengths decrease in each orientation. Hence the padded length
per participating band is $O(Jwt)$ by the harmonic sum. Other bands
can wait in ordinary coordinates. In particular the uncompressed
frontier or panel uses $O(b)$ records. Use the sorted routing of §1
on these coordinates to change one slab index, then clear the routing
before the next. Even scanning the $O(b)$ records once per slab only
costs $O(Jb)$ per encounter. Index and run maps can be computed for
the whole band at once by segmented ranks. Packing all primary shapes
costs $O_M(bt)$ units before the encounters. A scan of all $O(Jwt)$
padded slots per slab, if used, would also fit the bounds below.

**Full grid.** A pair $j\le k$ has at most
$(2J+1)^2 H_jV_k=O(J^2 w)$ cells by $H_jV_k\le w$.
Unprepare placements once per rectangle as in §1. Treat the table as
a separate public array. One cell touches a fixed bit and the two
incident increments. Use the [moving frontier](../induction/local-circuits.md#moving-the-frontier)
with $O(\sqrt b)$ records at the current vertex and each other edge
stored by its increment in its own padded slots. The path position of the
middle vertex at zero-based cell $(i,j)$ is $r-i+j$ with $r$ row runs.
In column order it changes by one inside a column and by $r$ between
columns. Including beginning and ending traversals, total movement is
$O(rq+r+q)$ for $q$ column runs. The slots used at each move are public,
even for a flat edge or empty run. This avoids allocating $\sqrt b$
records at each of $\Theta(b)$ vertices. Total units per encounter are
$O(J^2t^2 b^{3/2})$, including $O(Jwt\sqrt b)$ for signed conversions.
The table, increments and live scratch use $O(J^2t^2 b)$ record units.

**Mixed panel.** Above the direct cutoff, $Z\le b$, $b/Z\le Z$.
Split each primary run by its public capacity into pieces of cap at most
$\lceil Z\rceil$. This preserves the total padded length and adds
$O(Jwt/Z)$ slots per band. For a mixed orientation both run counts
are $O(Jt Z)$. Summing the two incident lengths plus one over all
pairs costs $O(J^2t^2 bZ)$ since the individual caps sum to $O(Jwt)$
and $Z\le b$. No table or ambient shape is needed per ribbon. A signed
conversion on each piece takes its length times $O(Z)$ units. Expand
the pieces into ordinary coordinates after the stable permutation,
which transports the original whole-run character. Space is bounded
by the padded lengths and one local scratch pool.

**Two bands of equal sign.** In this case the total run count after
splitting is $p=O(Jt b/Z)$. If transposing, map each box to its transpose
and multiply by the parity of the original word relative to lexicographic
order of its coordinates. This parity is the product of switch signs in a
sorting network on distinct records. Conjugating an adjacent Young matrix
by this sign map negates the off-diagonal terms while transposition negates
the reciprocal content difference. Thus include the sign of the stable
permutation and undo the map after the horizontal calculation. Apply
this conversion to ordinary coordinates, before any signed compression.

Put $l=\lceil L\rceil$ with $L=\sqrt N(b/N)^{2/5}$. Both virtual sweeps
together have $O(lp)$ open cells and $O(lp+l+p)$ moves. We can charge
the same bound with a positive public slot on either axis, even if it is
empty. The [scale identities](three-halves.md#3-a-panel-at-every-ambient-scale)
give $L\sqrt N=Z^2\le bZ$ and $L\ge1$. Thus the sweeps, virtual
endpoint construction, and all sign and table scans use $O(Jt bZ)$
units. For space, $l\sqrt N=O(Z^2)$ bounds the virtual strip storage,
and $lp=O(Jt b)$ since $L\le Z$. The physical lists use $O(Jwt)$
padded slots. Retain the old virtual chain and table at the cut. The
two actual active lengths, support maps and phase can be recovered from
the transported table and public run order as in the
[cut proof](skew-uniform.md#91-canceling-a-prefix-of-the-color-induction).
Expand only the active words. They use $O(Jwt Z)$ conversion units
since each piece still has length at most $\lceil Z\rceil$. No virtual
strip is expanded into a list of boxes.

**Secondary panel.** Each of the $2J$ secondary chunks has at most
$t$ bands, each of padded length $O(ut)$, hence the total padded
length is $O(bt^2)$ by $Ju\le 2w$. In each of $O(t^2)$ stages
we can expand once and recompress once, using $O(bt^2 Z)$ units
per stage by the [uniform corner bound](three-halves.md#32-paying-for-the-active-panel).
Every active shape lies within $b$ deletions from the rounded endpoint.
The same is true inside each signed conversion. During a stage, use
ordinary contiguous words for all reseedings, and then keep the signed
runs on their own fixed wires throughout the exchanges. A full scan of
the ordinary records per extraction costs $O(Jt^3 b)$ units in total.
No scan of a padded array is needed per band-pair exchange.

At most $O(J^2t^2)$ pairs of secondary bands meet, since within either
panel each pair can cross once during collection and once on reversal,
and between panels each pair crosses once. Each pair uses at most $u$
mixed cells at $O(Z)$ units apiece. This gives
$$
 O(bt^4 Z+Jt^3 b+J^2t^2uZ)=O(J^2t^2 bZ)
$$
per primary encounter, using $J\ge t$. Peak records fit in
$O(J^2t^2 Z^2)$ even including the waiting virtual data, since $b\le Z^2$.
The cost of the individual cells is paid serially.

Multiplying the per-encounter bounds by $O(M^2t^2)$ proves the table.
The same upper bound on space is conservative, since the encounters
are serial. Along a root-to-leaf stack an extraction uses width at
most $b/M$ or $u\le w$, and the
[gather and action bisections](../induction/routing.md#4-reversible-routing-controls-in-near-linear-size)
reduce the width by a constant fraction apart from a bounded number of
same-width calls. For root width $n$ the ambient cap never exceeds $2n$.
Thus the per-frame factors $b$ and $Z^2$ are bounded by
$(2n)^{3/5}b^{2/5}$, with sum $O(n)$ along the stack. For the uniform
logarithmic bound use the maximum of $t^4J^2$ across the widths.

The switch controls use $O(bD^4)$ gates and storage by batched pointer
doubling. Each adjacent matrix is a two-level real reflection on two
canonicalized box records, with the forced signs implemented exactly.
Its angle can be computed from squared half-angle masses proportional
to $|d|\pm1$ for nonzero signed content difference $d$, interchanging
the masses if $d<0$. On a swappable pair this gives cosine $1/d$ and
nonnegative sine after doubling. Charge the control and the phase-safe
synthesized angle one unit.

For the direct option, at stage $i$ move the symbol with target rank
$i$ to the front of the remaining list. Its displacement equals the
number of *larger* ranks preceding it in the original list, since earlier
stages preserved their order. Compute these $b$ offsets by the
divide-by-index rank circuit, apply the prescribed adjacent moves with
fixed public masks, and erase the offsets from the preserved permutation.
This sends input symbols to their required destinations in $O(b^2)$
units and $O(bD^6)$ qubits. It avoids a quadratic history of comparisons.

**Uniform emission.** The classical compiler can generate the public
orders in nested loops over chunk, band, slab, piece and cell indices.
It enumerates all slots of each chosen capacity. In a collection stage
the required adjacent swaps are the inversions of the public band order
relative to its stable partition. Emit them by insertion into the
collected prefix, paying one visit per band plus one per swap. At a
run exchange emit all pairs of the two public lists, without simulating
the unknown shape or the support of the hit table. Addresses, ceilings
and comparisons of fractional scales are computed by integer arithmetic
on $O(D)$-bit words, raising both sides to fixed powers as needed.
Public offsets into the work pool can be computed in a single preliminary
traversal of the entire call tree, recording the extents of its frames
and reusing storage at the end of each nested call.
Together with the local compilation bounds this costs at most a fixed
polynomial in $D$ per local unit, including writing the wire indices.

## Checks

The [schedule tests](../../../tests/test_carrier_resources.py) check the
transfer counts including empty chunks and independently verify the
direct routing, phase convention and active-list padding. They exercise
finite schedules. The inequalities above cover the asymptotic counts.
