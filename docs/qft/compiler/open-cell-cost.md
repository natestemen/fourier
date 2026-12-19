# An open cell on sparse Maya coordinates

18 December 2026. **Finite-size construction.** This note counts
the two exact shape conversions, their cofactor phases, and both
wedges bracketing the [adjacent-box walk](adjacent-boxes.md). The
[calculator](../../../experiments/open_cell_cost.py) gives constructive
Clifford+$T$ upper bounds. The input and output are canonical frontier
registers. Building the initial frontier, converting the final one,
building the residue table, the walk itself and preparing the reusable
phase gradient have separate charges.

## 1. Fixed layout and coordinates

Let $n$ bound all shape areas. Put
$$
 K=1+\lfloor(\sqrt{1+8n}-1)/2\rfloor,\quad d=\lceil\log_2(2n+1)\rceil,
 \quad f=\lceil\log_2(K+1)\rceil,\quad r=\lceil\log_2 K\rceil.
$$
The public particle capacity $p$ lies in $[1,K]$. For $0\le t\le 2n$
write $B_\lambda(t)=1$ exactly on the sites $\lambda_i+n-i$,
$1\le i\le n$, padding the shape with zero rows. The word vanishes
above the range. Write $\Delta B(t)=B(t)\oplus B(t+1)$. Record only
the sites with $\Delta B=1$, in decreasing order with an active bit
and zero inactive tail. Use $2K$ slots of $d+1$ bits. The empty
partition has just one toggle at $n-1$.

There are at most $K-1$ distinct positive row lengths by the staircase
bound, hence at most $K$ runs of occupied sites including zero rows.
If zero rows occur, the bottom occupied run ends at site zero and
needs just one toggle. If no zero rows occur, there are at most
$K-1$ runs. In either case fewer than $2K$ slots suffice.

Keep **all** $a_1+a_2+1$ vertices on a frontier of $a_1,a_2$ runs.
Their cost in live bits is $2K(d+1)(a_1+a_2+1)$ in addition to the
pending hit bits and work space. Each crossing touches three consecutive
vertices at public indices and one public hit slot, using the
[frontier order](../induction/local-circuits.md#moving-the-frontier).
The cell changes the middle vertex in place. There is no search for
adjacent shapes. A superposition of middle shapes has only one copy
of the middle label. This layout trades more live qubits for simpler
gates. The moving-vertex construction remains available for small
space.

## 2. Read the geometry from parity

Name the neighbors $R,S$ as in the [open-cell rule](../induction/local-circuits.md#one-open-cell).
Use the other orientation by exchanging their public roles. Define
$$
 X(0)=1,\qquad X(t)=B_S(t-1)\ (t>0),\qquad Y(t)=B_R(t).
$$
For $X$ shift the toggles of $S$ up one and append site zero if
$B_S(0)=0$, as determined by parity of the active count. These are
the two lists of weakly interlacing labels translated by $n$, with
the bottom sentinel retained. Merge their toggles in decreasing order,
grouping simultaneous changes. On this merged list keep the first
record of each group as an event and treat any second record as a
no-op.

For any word $B$ use the parity of its occupied suffix
$$
 H_B(t)=\bigoplus_{j\ge t} B(j)
       =\bigoplus_{h\ge t,\ h\equiv t\pmod 2} \Delta B(h).
$$
Indeed a toggle at $h$ contributes $h-t+1$ times when $h\ge t$.
Two parity accumulators suffice. On occupied sites exclusive to one
list the label is free. On a common occupied site the label is forced
if $H_X(t)=H_Y(t)$ and blocked otherwise. Weak interlacing makes
the excess number of $X$ sites over $Y$ sites weakly above $t$
either zero or one. At a tie the excess is zero for equal indices,
one for an $X$ index one larger. This proves the test by the
[tie classification](../induction/exterior-lemma.md#2-free-blocked-and-forced-coordinates).

These tests need only the events. Between changes the forced indicator
$F$ stays constant, since on common sites the excess stays constant.
A segment with $X\ne Y$ has just one site by interlacing. Thus each
free site occurs at its own event. Compute $\Delta F$ by an XOR with
the last event's forced bit and use the same parity scan for $H_F$.
At each free site it counts precisely the forced sites strictly above
it, modulo two.

Pack the two free lists separately, reversing the event order so that
finite sites increase. Carry the phase parity $H_F$ with each site.
The two live counts are $k,k-1$ with $k\le K$, since every free
$Y$ requires a descent of $S$. The star occupies column rank $k-1$
and has phase parity zero. This entire computation depends only on
the unchanged neighbors.

## 3. Convert the middle label in both directions

Let $e(t)$ indicate a selected finite $Y$ site and $z(t)$ a selected
$X$ site, including all forced sites. A move to the valley $\kappa$
shifts selected $Y$ sites down one. A move from $S$ to the peak $T$
shifts sites up one into the selected $X$ sites. Distinctness of the
resulting sites gives
$$
 \begin{aligned}
 B_\kappa(t)&=Y(t)\oplus e(t)\oplus e(t+1),\\
 B_T(t)&=X(t+1)\oplus z(t)\oplus z(t+1).
 \end{aligned}
$$
The bottom sentinel cannot be selected on a legal output of area at
most $n$. Taking suffix parity recovers the moves
$$
 e(t)=H_Y(t)\oplus H_{B_\kappa}(t),\qquad
 z(t)=H_X(t)\oplus X(t)\oplus H_{B_T}(t).
$$
Merge the middle shape's toggles with the event records, placing
middle toggles first at equal sites. Compute its suffix parity and
undo the recorded permutation on these one-bit answers. Gate the
move bits by free membership. Apply the recorded free-list permutation
to them and XOR the first $K$ bits into an occupancy mask. For the
valley XOR the pending hit into the star position. Reverse the
extraction work.

To go from mask to shape, take just the finite ranks and reverse
the free-list permutation on them, adding forced sites. Each move
word is constant between events. Form its toggle by comparison with
the preceding value. Taking $\Delta$ in the two occupancy identities
gives at most two contributions from each event at $t$.

| Shape | At $t$ | At $t-1$ if $t>0$ |
| --- | --- | --- |
| Valley | $\Delta Y(t)\oplus\Delta e(t)$ | $\Delta e(t)$ |
| Peak | $\Delta z(t)$ | $\Delta X(t)\oplus\Delta z(t)$ |

Whenever the next event is at $t-1$, XOR the two contributions there
and suppress the earlier copy. Each event occupies at most two raw
records so the next event is one or two places away. The surviving
toggles are already ordered. Pack and XOR the result, masked to zero
on the inactive tail, into the shape register. The valley also writes
the pending bit by testing membership of the star. Uncompute.

Use these two routines to erase the valley and its hit from the mask
before any mixing. Apply a controlled $Z$ between each mask bit and
its stored phase bit. Pack the occupied zero-based ranks to a sorted
list of length $p$, carrying the live count $v$. To clear the mask,
expand each live rank into a one-hot vector and XOR into it. The
ranks are distinct. This leaves just the degree, ordered subset and
invariant geometry. Given the geometry, $v$ already fixes the strip
lengths by $h=v+|F|$ and $k_{\rm strip}=h+|S|-|R|$. The branches
with an empty strip have $v=0$, hence phase and exterior action
both $+1$.

Perform the first wedge, the walk, and the inverse wedge. Use the
adjoint conversions on the peak side, including its cofactor phase.
Finally erase the invariant geometry. There is no leftover hit, rank
routing or mask history across the basis change. Each Boolean routine
uses XOR outputs and a literal adjoint. Outside the promise all
operations still use bounded registers and public wire indices.

## 4. Prices for the Boolean work

Use 15 gates per exact Toffoli and 17 per controlled swap of two
bits. A forward comparison of two $w$-bit registers costs at most
$22w$ using the [carry circuit](../../../experiments/shared_lookup_cost.py).
Allow $24w$ if one operand must first be initialized. Equality by XOR
and an AND tree costs at most $20w$. An out-of-place increment by
one bit on $w$ bits costs at most $17w$ by two CNOTs for each sum
and one Toffoli for each carry. A decrement by one uses at most
$20w$, complementing the input to the borrow gate. All of these
are forward costs with history retained.

**Stable packing.** On $l=2^u$ records of width $w$ including a live
bit, compute the exclusive prefix count of live records, keeping
$u+1$ bits for the total. Pack recursively at global rank modulo the
size of each segment. When merging two halves of size $h$, pair slot
$i$ with $i+h$ and swap if the left live item has rank bit $h$ set
or the right live item has that bit clear. The live ranks in each
segment are consecutive, hence distinct modulo the segment size.
This proves the routing rule even when both slots are live. The
switch predicate uses two ANDs, a complement with restoration and
an OR, at most 50 gates. Move the record and only higher rank bits.
Writing $J(l)=lu/2$, the number of switches, the forward charge is
$$
 P(l,w)=17l(u+1)+\frac l2\sum_{j=0}^{u-1}(50+17(w+j)).
$$
A separately routed bit costs $17J(l)$ using the retained switches.
Reverse all switches before undoing prefix arithmetic.

Put $q=2^r$, $a=2q$, $m=4q$. Use the odd-even merge size $M(v,w)$
from [the read template](../../../experiments/shared_lookup_cost.py)
on sorted power-of-two lengths. Each comparison including a swap
costs $39(d+2)$ for a descending key of active bit, site and role.
The following charges specify the subtotals in the calculator.

* **Geometry.** Reserve $m(40d+12)$ for the two copied streams,
  shifted coordinates, masking, parity and appending the sentinel
  at the first inactive slot. A shift plus mask costs $32d$, and
  the unshifted half needs only copies, leaving room for the first
  inactive test. Merge at $39(d+2)M(a,a)$. Reserve $100d+1000$ per
  raw record. The word operations are one decrement, equality to zero,
  equality to the next site and two tests of the decremented site
  against the next two. The bit work fits 50 Boolean operations
  at 20 gates each, counting an AND, OR, XOR or one-bit selector as
  one. Group start, membership of the two sources and their toggles
  take at most ten. For each word $X,Y,F$ update the value by XOR,
  update the two parity accumulators with the toggle and its site
  parity, and select the correct one, at most six operations each.
  The two free flags, forced bit and its gated change take eight.
  Gating the shifted collision tests by event validity and nonzero
  site takes eight more. For each free list add
  $m(d+2)+P(m,d+2)+15K(d+1)$ for copies, packing and masked
  coordinate and phase outputs. Add $20Kf$ for public equalities
  to the star rank. Double for cleanup.
* **Shapes.** On each side extraction costs
  $2[(m+a)(d+2+100)+M(m,a)(39(d+2)+17)+20m+17J(m)]+16K$.
  This covers merged copies, a parity scan with one active-role
  AND, two parity updates and a selector per record, reverse
  routing on the answers, at most two XORs and an AND per move,
  packing those bits, cleanup and the two possible XOR writes
  including the controlled hit. For reconstruction charge
  $15K+17J(m)+200m+2m(d+1)+P(2m,d+1)$ before reversal. This
  masks off the star, routes back to events and reserves ten Boolean
  operations per record to form candidate flags. Use an XOR with
  the forced bit, a gated change and value update, a base toggle
  XOR, two gated collision contributions and their XORs, and a
  gate for the surviving shifted candidate using the precomputed
  validity mask. Copy and pack these records. Double this forward
  charge and add $2K(15d+1)+15K$ for the masked shape write and
  hit extraction. Charge $3K$ per side for cofactor phases.
* **Subsets.** Per side the list and degree write costs
  $2[q(r+1)+P(q,r+1)]+pr+f$. Use the mask to copy only occupied
  public labels. Mask erasure costs $p[2(24f+17(q-1))+K]$.
  Route each live-slot indicator down a binary tree. Each split
  computes the right child by one AND and the left by XOR with
  its parent. XOR into the first $K$ mask bits, then reverse.

## 5. Wedge price and precision

For $p=1$ the wedge is free. Otherwise take $u=\lceil\log_2 p\rceil$.
For $i=1,\ldots,p-1$ independently prepare a digit $D_i$ uniform
in $[0,i]$ if $i<v$, and equal to $i$ otherwise. Apply the sign
$(-1)^{i-D_i}$ from its low bit. For decreasing $i$, sweep $j$ from
zero through $i-1$, exchanging labels $j,j+1$ if $D_i\le j$. This
selects the digit's rank among the remaining sorted labels and moves
it to slot $i$ without changing the order of the others. Thus the
active prefix has each permutation exactly once, the accumulated
sign is its inversion sign, and the suffix stays zero. Recover the
digit of an active slot by counting earlier smaller labels. For
inactive slots select $i$. XOR these digits away and erase the counts
using the new labels. The reverse circuit implements the second
wedge.

Use one [controlled kickback rotation](direct-clifford-cost.md)
per digit bit on the same gradient, writing $C_b$ for its cost at
$b$ angle bits. Higher bits either equal the prefix of $i$ or
describe a complete binary subtree on the ideal path. An equality
test selects the public boundary angle or the balanced angle.
The boundary angle is zero if only the lower child is possible.
Use the active predicate to disable both angles on inactive slots
and XOR the constant $i$ there. Approximate each public angle in
units of $\pi/2^b$ to within $1/8$ unit before nearest rounding.
The operator error per rotation is at most
$(5\pi/16)2^{-b}<2^{-b}$. A public square-root and arctangent
calculation as in the [wedge compiler](exterior-resources.md#5-wedges-error-and-resources)
suffices. Balanced angles are exact on this grid. This fits the
[adjacent precision budget](adjacent-boxes.md#4-a-common-precision-budget)
for both wedges since $u\le f$ and $p\le K$.

Charge each digit $48f+u+3$ for its active test and cleanup, constant
write and phase. Each of its $u$ bits costs
$2[20u+50+2(b+1)]+C_b$ for equality, controls, angle-word writes,
erasure and kickback. For each of $p(p-1)/2$ pairs add $48u+17r$
for the controlled shift and $2(22r+17u)$ for comparison and
increment with reversal. Finally add $41u$ per digit for selection,
XOR and cleanup. This triangular implementation is a finite-size
option. Its local price grows quadratically in $p$.

At $K=1414$, $d=21$, $b=87$, the combined charge is 867,161,662
gates for one particle slot, 902,943,034 for 100 and 4,424,640,676
for 1414. These are analytic ceilings. The
[tests](../../../tests/test_open_cell_cost.py) verify sparse geometry
and both middle-label conversions against row-index minors, exercise
the switch rule and enumerate the signed digit permutations through
seven slots. They do not emit an entire cell as a literal gate list.
