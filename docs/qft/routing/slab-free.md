# A single staircase cut and no recursive slabs

18 December 2026. **Research draft.** This is a different schedule for the
[finite three-halves argument](finite-resources.md). It keeps the same
two-index QFT, coherent sizes, precision convention and bounded-arity
Clifford+$T$ model. It uses the same local circuit lemmas. The additional
claims here are analytic and have small reference checks. The revised
schedule has yet to be formalized, independently reviewed or emitted
end to end.

For root size $n\ge1$, $T=2+\lceil\log_2(n+1)\rceil$, $p=\lceil\log_2(1/\epsilon)\rceil$,
$\Lambda=T+p$, $0<\epsilon\le1/2$, the proposed bounds are
$$
   G=O(n^{3/2}\Lambda^7),\qquad S=O(n\Lambda^6).
$$
The factor $T^{54}$ in the [earlier bound](finite-resources.md#7-gates-memory-and-uniformity)
came from $t^4 J^2$, with $J=2^{820}t^{25}$ chosen to absorb repeated
changes of tableau index. No $J$ occurs below. First we synchronize those
changes, then we bound their recursive cost by sizes in decreasing order.
Finally we charge local crossings to the actual lengths of the saved
rows and route their data with reversible sorting. The last step matters.
Paying for every independently padded rectangle would leave extra
logarithms.

The revised sufficient split is $2^{70}$. This is an existence
argument. The [finite comparison](#7-finite-sizes) instead uses small
splits and direct children.

## 1. Public calls for bands of unknown sizes

Use the [carrier identity](carrier-resources.md#2-what-is-called-by-an-extraction)
with the same real Young matrices. Saving an index and installing a
known seed costs two extractions, counting the inverse. Returning the
saved index costs two more. Changing one known seed to another costs
two. Each extraction costs at most one Fourier child and one action
child. The control permutation for an initial regular action is just a
relabeling. We may overcharge it as an action in the proof.

At width $b\ge M$ use $w=\lfloor b/M\rfloor$ and consecutive chunks of
capacity $w$. In each chunk save the shape and original index. Use the
[complete-row bands](band-routing.md#2-the-row-bands)
$2^j\le i<2^{j+1}$ for $0\le j\le\lfloor\log_2 w\rfloor$. In a band
of shape $\nu$ translated from these rows, H means the actual row-reading
tableau, V the column-reading tableau. Both are genuine standard indices
with all other bands fixed. Fill the entire chunk with its desired
initial band seeds before moving anything.

At a simultaneous change of bands of one chunk, order the affected bands
by decreasing number of boxes, breaking ties by original index. Emit
one extraction pair per **rank** $r$, at fixed capacity
$v_r=\lfloor w/r\rfloor$. Pad through the public band count, including
empty bands. For $q=6/5$,
$$
  a_{(r)}\le v_r,\qquad
  \sum_r v_r^q\le w^q\left(1+\int_1^\infty x^{-q}\,dx\right)=6w^q.
  \tag{1}
$$
Only the order of calls changes. No permutation of the tableau letters
is implicit in the sort. Use a sorted join to fetch the selected
interval, the induced permutation of its old ranks, and its pending
endpoints, then scatter and erase as in the carrier identity. These
bands can be far apart. Their group actions commute, including at a
grid cut where the two axes can share pending matches. Recompute the
current rank action at each call. The sorted choices use only saved
shapes and the public order. An empty choice uses size zero and identity
data. The number of full ordinary-word scans for this batch is $O(T)$.
No branch is skipped in the physical schedule.

The endpoint and padding rules of [the earlier proof](carrier-resources.md#2-what-is-called-by-an-extraction)
still apply. A supported child of width $v\le b/2$ can temporarily add
$v$ boxes to an endpoint of area at most $N-b$, leaving area at most
$N-v$. Undo the padding before a crossing. For the grid, $N=2b$ and a
whole-word output action needs no additional reserve beyond the initial
padding to $b$.

## 2. One switch in the full grid

Stably group the image bands by **decreasing** $j$, the domain bands
by **increasing** $k$. On the input these are two literal permutation
relabelings, controlled by the saved shapes. The orientation schedule is

| Region | Image | Domain |
| --- | --- | --- |
| $j>k$ | V | H |
| $j\le k$ | H | V |

The first region is northwest closed. Complete it in column order.
Every band now has constant reach. Expand the boundary and change
every band once by (1), in each chunk on each axis. Complete the second
region. The [whole-band action](band-grid.md#action-of-a-whole-band-at-a-cut)
intertwines at this staircase even with a coherent partial matching.
Using increasing keys on both axes would invalidate the cut.

Undo both grouping permutations on the output tableaux by **two**
$P_{2b}(b)$ calls, then restore the saved chunk indices directly from
the final seeds. Indeed a stable move transports the same copy of each
band, by equivariance. Conjugating a seed change back through the move
gives the change within the original chunk. The resulting complete
filling of that chunk is exactly its final seed. The return extraction
swaps in the saved index and erases this known final filling against
the shape. It need not first reinstall the initial filling. Keep the
shape controls through the unsorts. These two full-width actions are
charged in §6.

**One compression per region.** Use the [signed placement argument](band-grid.md#3-crossing-a-rectangle-with-an-open-boundary)
on just the incident run pairs of that region. Fix the exterior
pending edges whose cells will remain unprocessed throughout the region.
Their individual positions are holes in the runs. On the remaining
positions the restricted character is unchanged. Every pending edge
there has its cell in the region, with at most one hit in each opposite-sign
pair. For fixed hit bits the two endpoint choices are independent
normalized signed placements, one per run, with old positions first
and partners in their order of consumption on that run. The usual
stabilizer on the old positions leaves one normalized signed strip.
This argument requires only the list of allowed partners of each run.

To check the intermediate map, at the next cell write $m=a+s+f$ on
either run for the available positions, old count, current hit and
future hits, respectively, with $s\in\{0,1\}$. The local placement and
future placement multiply, including their signs, because
$$
    m!/a!=[m!/(a+s)!]\binom{a+s}{s}.
$$
The future partners and $a+s$ are invariant at this cell. The
[physical open cell](../induction/local-circuits.md#one-open-cell)
therefore acts with its usual star-last convention. This proves the
claim inductively until the remaining incident table is empty. Clear
all old counts, placement maps and dependent histories before mixing a
hit. At the end expand into the nonhole positions and erase the hole
maps against the retained exterior matching. At the switch use an
ordinary frontier again, with no saved copy of its matching. The
second region starts on this new cut. Its incoming runs have common
reach within each band even though different bands have different
reaches.

## 3. Stable exchange with at most three batches per chunk

For a panel use increasing keys on **both** lists. We first explain
the ordinary dyadic exchange, which will also be used at a virtual cut.
At any time use the full band identity, including the chunk number, to
order ties stably.

1. Collect the left panel in increasing key order by appending its
   chunks in succession. The accumulated list is V, the incoming list
   H. A stable merge crosses exactly the strict inversions, each larger
   V key over a smaller H key. Turn the incoming chunk to V in one
   batch after merging. On the right panel build from the other end,
   prepending V to accumulated H and turning the new chunk to H.
   The first accumulated chunk on each side already has its desired
   orientation.
2. Stable-merge the two collected lists in the same manner. The result
   is $A_0 B_0 A_1 B_1\cdots$ in key groups. Turn the left panel H
   and the right V. Move each $B$ band in increasing order left over
   the remaining $A$ bands of smaller or equal key. This exchanges
   the two lists, preserving their internal orders.
3. Undo collection on the new left panel by the inverse of an
   appending collection, and on the new right by the inverse of a
   prepending collection. These implement the inverse stable
   permutations irrespective of which merge order originally collected
   the panel. Each chunk turns at most once more. Restore the saved
   carriers from the resulting known seeds.

Each merge uses opposite signs throughout. The turn after a merge
can address several separated intervals of the incoming chunk at
once by (1). Between turns, compressed records follow their run
identities through the exchanges. Ordinary words are available again
before any turn. There are $O(M)$ merges, a constant independent of
the number of band keys. Expansion and recompression once per merge
is sufficient.

**Primary panel.** Use the [scales and direct test](three-halves.md#3-a-panel-at-every-ambient-scale)
$Z=N^{3/10}b^{1/5}$, $L=N^{1/10}b^{2/5}$, and the adjacent implementation
if $b^8\le N^3$. Otherwise $\sqrt b\le Z\le b$. Put
$H_j=2^j$, $V_j=\lfloor w/2^j\rfloor$ and modify the keys.

* All $V_j\ge Z$ become one low group per chunk, permanently H.
* All $H_j\ge Z$ become one high group per chunk, permanently V.
* Keep the middle keys unchanged. Only these take part in turns.

The two extremes are disjoint as $H_jV_j\le w<Z^2$. They are a prefix
and suffix. A low key can only be the smaller member of a strict
inversion, a high key only the larger, so collection and its reversal
still use opposite signs. After the merge in step 2, exchange the
**two entire low groups** by one HH operation, and the two entire high
groups by one VV operation. Omit those ties from the post-turn
exchanges. The other ties and all strict pairs use mixed ribbons.
Neither extreme is turned. This accounts for exactly two virtual cuts,
even with public empty groups.

At most $2w/Z$ original H runs occur in the low group of a chunk by
summing the $H_j$. The high group has at most $2w/Z$ V runs by the
geometric tail of $w/2^j$. Split each extreme run into pieces no
longer than $z=\lceil Z\rceil$ by its **actual seed length**, known
from the chunk shape. This adds at most $w/Z$ pieces per group.
Use $O(b/Z)$ public slots of cap $z$ across the chunks, by prefix
ranks. All middle runs already have length at most $z$ in either
orientation. A stable exchange preserves piece order within the parent
run, so restriction to each piece's character is enough. Expand after
the operation without keeping any copy of an intermediate chain.

For each like-sign exchange use the [same rounded virtual suffix](three-halves.md#31-same-sign-exchange-using-only-a-virtual-suffix),
with the full parent $b,N$, including the transpose gauge and the
pending-hit phase. Together the two real lists in that exchange have
length at most $b$. The suffix identity uses no smaller length bound.
In particular each active shape is within $b$ deletions of the
rounded endpoint, even when the grouped length exceeds $2w$. The $O(b/Z)$ real pieces cross $\lceil L\rceil$
virtual runs in each sweep. Since $L\sqrt N=Z^2$, this costs $O(bZ)$
local work units and $O(Z^2)$ records including the virtual chain.
At the cut, expand only the active pieces. Do **one ordinary dyadic
exchange** as above on the active words, without another virtual cut.
The [plateau estimate](three-halves.md#32-paying-for-the-active-panel)
bounds every intervening corner count by $O(Z)$, including during
conversion. Keep the two lengths as functions of the unconsumed
virtual data. Give each side its own slots of cap $w$ through the
original public length of that side of the panel, padding with empties.
Thus even in a coherent branch there is no spill. The two secondary
exchanges are serial and independent. Each saves and restores its own
chunks.

## 4. Linear volume in each schedule

In a saved chunk shape $\nu$, let $h_j$ and $v_j$ be the actual
height and width of band $j$ (zero if empty). Then
$$
 h_j\le 2^j,\qquad v_j=\nu_{2^j},\qquad
 \sum_j 2^j v_j\le 2|\nu|.
$$
For $j\ge1$ charge $2^{j-1}v_j$ to rows $(2^{j-1},2^j]$, and charge
$v_0$ to row one. These intervals are disjoint. Consequently for
two chunks $X,Y$,
$$
  \sum_{j\le k} h_j(X)v_k(Y)
     \le \sum_k 2^{k+1} v_k(Y)\le4|Y|.
  \tag{2}
$$
The other triangle costs at most $2|X|$ since its inner sum has a
strict inequality. This counts run pairs even when their local hit
or old length vanishes. It is a worst-case bound on each saved file.

Thus the grid and the ordinary secondary merges use $O_M(b)$ mixed
events. Each pair of chunks meets only a bounded number of times in
the stable merges, exchange and inverse merges. The same estimate
applies to the middle pairs in the primary panel. Per chunk the
middle H and V counts are each $O(Z)$ by geometric summation from
the respective extremes. The $O(b/Z)$ packed extreme pieces thus
add $O_M(b)$ mixed pairs, including opposite extremes since
$b\le Z^2$. The virtual suffix sweeps are charged separately in §3.

The actual run lengths sum to at most $b$ per axis at a conversion.
Take $K=O(1+\sqrt b)$ for the grid and $K=O(1+Z)$ for panels, with a
sufficient fixed multiplier for the corner bound. A length-$h$ run
needs at most $\min(h,K)$ interval records. Use its **full seed
length** for $h$, never the changing old count. Each mixed event
costs $O(KD^7)$ gates, with $D$ the common local precision logarithm.
For [signed conversion](../induction/local-circuits.md#elementary-signed-run-conversion)
make $h$ one-box steps per run, masking exhausted prefixes. An event
uses the interval records and one ordinary box slot. A source strip
can be retained for the entire conversion and erased from the final
word. No intermediate deletion history survives. Between the steps an interval list
can only shorten in the expansion direction. Compression is the
adjoint. The initial and final list conversions use segmented sorts
over all the boxes. This takes $O_M(b)$ steps in all per merge or
grid region. A public implementation of these **actual** counts
requires an additional argument.

## 5. Routing variable schedules with ordinary gates

A descriptor contains names and lengths of a bounded number of intervals
in packed arrays. Use $O_M(b)$ record slots in total and $O_M(b)$
event slots, with fixed dummy suffixes. A record has $O(D)$ bits.
The $O(K)$-record moving vertex and the scratch of one event can
occupy dedicated wires. At the boundaries of successive operations
touching a run, its increment always has the same bank name.
Use separate bits for the allowed cells in the grid region. The
[virtual chain](../induction/local-circuits.md#moving-the-frontier)
is outside this bank and has its own public sweep.

**Producing the descriptors.** Chunk shapes, intervals of labels and
the time order of the merges are unchanged controls. At a secondary
cut they also include the active lengths and saved secondary shapes.
For a complete-row band enumerate its H or V lengths by a segmented
sort of its boxes. Enumerate the $O_M((1+\log w)^2)=O_M(b)$
candidate band pairs in public order. Expand products of run counts
by prefix sums and joins to the $O_M(b)$ actual events of (2).
For a merge, take each incoming band in order and its crossed bands
in reverse order, doing the same for runs within a crossing. In a
grid region emit in **run-column order**. For each column use its
contiguous interval of participating rows. These endpoints come from
the two sorted key lists by prefix ranks.

For the grid carry a [single vertex](../induction/local-circuits.md#moving-the-frontier).
To see how to emit moves, let a column start at processed height
$a$ and end at $c\ge a$, in run units. Start just before that column
edge. Each of the $c-a$ crossings exchanges this edge with its preceding
row edge. To get to the next valley step backwards over the just
changed column edge. After the last crossing stand just after the column
edge, moving forward over it instead if the column was empty. To reach
the next column of initial height $a'$ pass the row edges from $c-1$
down to $a'$ (zero-based). The initial walk passes $r-a_1$ rows and
the final walk passes $c_{\rm last}$ rows, where $r$ is the row count.
The sums telescope to at most $3E+r+s$ events including cells for
$E$ crossings and $s$ columns. Thus these descriptors too are expansions
of consecutive ranges. If there are no columns only the endpoint walk
is needed. Each region starts and ends at an empty exterior endpoint.

Throughout, joins, prefix sums, expansions and comparisons of
$O(D)$-bit keys use [reversible sorting](carrier-resources.md#1-uniform-controls-and-reversible-data-access).
This costs $O_M(bD^4)$ for the schedules just described. No address
comes from a mutable box, a hit being consumed, or a choice observed
during a quantum rotation. Routing the pending matches to the table
and removing their placement histories is a separate coherent basis
change as in §2. In particular the descriptors are not a log of the
quantum execution.

**Serving the descriptors.** Here is an explicit implementation for $s$
bank records, $e$ event slots and at most $k$ distinct record requests
per event. Take $s,e=O_M(b)$ and $k=O(K)$, padding the bank to at
least $k$. Split the timeline into tiles of $m$ consecutive events,
where $m$ is the largest power of two at most $s/k$. Pad the last
tile with identities. Work on one tile at a time.

* At a node of $a$ consecutive events, expand their intervals into at
  most $ak$ requested names. Deduplicate by sorting **names only**.
  Stably move the union of the requested payload records to the
  front of the available bank by a sorted join. A leaf also permutes
  them into operand order. Route with recorded swaps controlled by
  the labels, with distinct dummy wires for absent operand slots.
* At a leaf, swap the requested records into a clean operand block.
  Unrelated records never serve as zero padding. Apply the local
  template with its public-cap precision and exact opcode and enable
  controls. Swap the requested outputs back. Unused operands return
  blank on the ideal image. At an internal node, give the first $ak$ records to each half in
  succession. Each half gathers its own smaller union. Reverse only
  the gathering swaps on return, leaving all payload updates intact.
  An address shared between the two halves therefore has its new
  value when the second half starts. Each node erases its classical
  controls using just the unchanged names.

The root of each tile scans $s<2mk$ records. At each depth the
sum of the available bank lengths is $O(mk)$ per tile. Bitonic
sorting, routing and joins cost $O(D^3)$ per record, allowing
$O(D^4)$ if an additional level of prefix expansion is used.
There are $O(D)$ depths. This gives $O((s+ek)D^5)$ gates. Because
children execute serially and the capacities decrease geometrically
after the first step, the retained routing data fit $O(sD^4)$
qubits. Requests are regenerated from the appropriate consecutive
descriptor subarray, with no $ek$-record array kept across tiles.
All comparisons are on metadata, so reversing swaps does not
require an old tableau or an old quantum signal. A common unitary
implementation on coherently selected layouts follows by direct sum.
The costs include the empty padded slots.

**Local totals.** The routing fits inside the $O_M(bKD^7)$ gate
budget. The $O_M(T)$ rank calls, each with a bounded number of full scans and
a width's worth of uniform digit work per extraction, add at most
$O_M(bTD^6)$, also within budget. The number of batches per chunk
is constant. Including the virtual cuts gives the following costs
apart from children.

| Frame | Gates | Live qubits |
| --- | --- | --- |
| Fourier | $O_M(b^{3/2}D^7)$ | $O_M(bD^6)$ |
| Panel | $O_M(bZD^7)$ | $O_M(Z^2D^6)$ |
| Gather or action bisection | $O(bD^6)$ | $O(bD^6)$ |

The controlled adjacent implementation at $b^8\le N^3$ fits since
$b^2\le bZ$. Below the fixed threshold use the earlier direct bases,
with constants depending on $M$. A variable-size direct Fourier
circuit may also execute each successive induction level only under
the retained size test, using one controlled template per level.
Convert one-line permutations by rank digits, blanking the unused
fixed digits. Restore the padded coordinates on output. Each ideal
size sector sees a prefix of exactly the direct induction, so there
is no relative phase from unexecuted levels. Synthesize controlled
rotations with the phase-canceling sandwich of the
[finite proof](finite-resources.md#3-local-circuits-and-chargeable-operations).

## 6. An explicit contraction and error budget

Use $M=2^{70}$, $w=\lfloor b/M\rfloor$ for $b\ge M$. Take the
following weights, counting each invocation and its adjoint separately.

| Frame | Weight |
| --- | --- |
| $F(b)$ | $4b^{3/2}$ |
| $P_N(b)$ | $N^{3/10}b^{6/5}$ |
| $U_N(b)$ | $N^{3/10}b^{6/5}/20$ |
| $B_N(b)$ | $N^{3/10}b^{6/5}/100$ |

A panel chunk incurs $4+3\cdot2\cdot6=40$ units of $w^q$ **for
each child type**, by (1). Count the primary panel and both secondary
panels, even on empty slots. The public side lengths sum to $b$, so
in each panel the number of chunk slots times $w$ is at most $b+2w$.
For a Fourier child of width $v\le w$, the ratio to the action weight
at $v$ is $4(v/N)^{3/10}\le4M^{-3/10}\le4/1024$. Thus the panel
child fraction is at most
$$
  100\cdot120(1+2/M)(1+4/1024) M^{-1/5}<0.736.
$$
In a grid there is one turn, charging $4+2\cdot6=16$ per chunk per
child type. The action ambient factor is $2^{3/10}<5/4$. Including
the two whole-word actions bounds the grid fraction by
$$
  2(5/4)/4+2\cdot16(1+1/M)(1+(5/4)/4)M^{-1/5}<0.628.
$$
This uses $v^{3/2}\le b^{3/10} v^{6/5}$. The Fourier parent is
the only frame that can call a full-width action.

In [the two bisections](../induction/routing.md#5-a-stable-gather-from-fixed-exchanges)
the larger child has relative size at most $0.51$ above the base.
The sum of the two relative $q$ powers is at most
$0.51^{1/5}<7/8$. The action adds two gathers of its own width.
The gather adds one panel of width $\lceil b/2\rceil$, costing
at most $(20/100)0.51^{6/5}<1/10$ in gather units.
Both fractions are at most $39/40$. The induction order is panel,
gather, action, transform. These bounds use $cw\le b+2w$ for the
slot count $c$, without assuming $c\le M+2$ for a floored width.

Hence the sum of weights over the entire tree is at most
$160n^{3/2}$. Every nonzero frame weighs at least $1/100$, so there
are at most $16000n^{3/2}$ frames. For a frame with $R\ge1$ public
local approximation slots (use one if empty), take the tolerance
per slot to be
$$
    2^{-p-15-\lceil (3/2)\log_2 n\rceil-\lceil\log_2 R\rceil}.
$$
Count a padded conversion step or exterior map with all internal
amplification and cleanup, a digit, a generator, or an entire direct
base as appropriate. The public caps above give polynomially many
slots independently of precision. For each masked deletion use the
one-step error estimate at public $b,K$ and the assigned slot tolerance.
There is no need to count actual
hits or actual ranks. Thus $D=O(\Lambda)$. The
[ideal-prefix error argument](finite-resources.md#6-an-explicit-precision-rule)
gives clean error at most $\epsilon/2$ since $16000<2^{14}$,
including adjoints and an unchanged reference. Tracing out scratch
gives diamond error at most $\epsilon$ on the valid subspace.

Sum the local gate bounds by weight. The live space of a frame is at
most $O_M((2n)^{3/5} b^{2/5}D^6)$ because the ambient cap never
exceeds $2n$. Apart from a bounded number of same-width edges each
path contracts in width by at least a fixed factor. Reusing space
between siblings gives $O_M(nD^6)$ live qubits, including all waiting
parents. Public schedules are generated by loops over padded capacities
and sorting networks. Emitting gates and wire indices takes
$n^{3/2}\operatorname{poly}(\Lambda)$ classical bit operations. The
new constants remain large and this choice of $M$ is only sufficient.

## 7. Finite sizes

**What was compared.** For a known root size $n$, choose $m=2,\ldots,64$
chunks per axis (at most $n$), of common cap $w=\lceil n/m\rceil$.
Run §2 once and use direct induction and masked adjacent actions for
all children, including the two unsorts. This finite hybrid needs no
recursive contraction hypothesis. It is distinct from iterating a
small constant split at every depth, which §6 does not justify.
Use static per-band run caps for this comparison. They allow a cell
to have fewer particle wires than the largest ambient degree.

The [angle counter](../../../experiments/slab_crossover.py) uses
the direct paper's padded $K_a$, the next power of two at least
$\lceil\sqrt{2a}\rceil+1$. Define
$$
 A(n)=\sum_{a=2}^n (2\lceil\sqrt a\rceil+1)(a-1+K_a-1),\quad
 P(v)=\binom v2,\qquad U(v)=\sum_{i=1}^v\lceil\log_2 i\rceil.
$$
Here $A$ counts generator and branching-tree angles, $P$ counts
adjacent generators and $U$ counts padded digit splits. These symbols
are local to this comparison. The transfer and unsort count is
$$
 8m[A(w)+U(w)]+4m P(w)+2P(n)
       +4m\sum_r[A(a_r)+P(a_r)+U(a_r)].
$$
Only bands with at least two rows and two columns need change.
For a band starting at row $l$ with height cap $h$, a size $a$
requires $a+(l-1)\lceil a/h\rceil\le w$. Sort the individual maxima
and intersect the $r$th cap with $\lfloor 2w/(2r+1)\rfloor$ to get
$a_r$, omitting ranks below three boxes. Indeed, before the earliest
of the first $r$ nontrivial bands at least half the $r$th size is
needed, in addition to the $r$ disjoint bands. Use size zero when a
rank is unoccupied.

The mode cap is $K=1+\lfloor(\sqrt{1+8n}-1)/2\rfloor$ by the descent
bound, and $d=\lceil\log_2(2n+1)\rceil$. Row $i$ has cap
$\lfloor w/i\rfloor$. Column $j$ of a band starting at $l$ has cap
$\min(l,\lfloor w/j\rfloor-l+1)$ when positive. For incident lengths
$h,k$ allocate $\min(h,k,K)$ particle wires. In the
[open cell](../induction/local-circuits.md#one-open-cell) with V side
$R$ the forced count is $\sum_i(R_i-S_i)_+$, and $h-k=|R|-|S|$.
The free degree is therefore also $k-\sum_i(S_i-R_i)_+$.
This cuts the number of walks, **not** the size of the shared table.

The [broader comparison](../../../experiments/slab_sensitivity.py)
includes both ends of each signed conversion, with $h$ deletion
steps and a binary tree padded to the next power of two at least
$\min(h,K)$ per step. It charges one incoming placement digit schedule
per run, and $2\lceil\log_2(K+1)\rceil$ wedge splits per allocated
particle. For a single placement pass, map the canonical old-first
labels to their physical positions, numbering the $a$ old labels by
increasing position. Cancel the placement sign. The first $a$
insertion ranks are exactly $1,\ldots,a$ and the remaining ranks
are independent uniform digits by the rank bijection. Unprepare
just this suffix, with the same padded circuit for every $a$.
For the walks the comparison counts all launches and their inverses.
The original uses $(2t+1)(2d+1)$ angles per particle with
$t=4\cdot 2^{\lceil\log_2(4d+4)\rceil}$. The [balanced variant](../compiler/balanced-boxes.md)
uses fewer rounds and adds a descriptor tree to each launch.

| $n$ | Original walk / direct | Balanced / direct | Best balanced $m$ | Balanced with setup priced at 0.1 |
| ---: | ---: | ---: | ---: | ---: |
| 1,000 | 144.787 | 22.881 | 2 | 28.401 |
| 10,000 | 28.450 | 6.924 | 3 | 9.095 |
| 100,000 | 9.973 | 1.605 | 9 | 2.494 |
| 200,000 | 6.209 | 1.059 | 13 | 1.675 |
| 250,000 | 5.211 | 0.907 | 13 | 1.478 |
| 500,000 | 3.289 | 0.558 | 18 | 0.997 |
| 1,000,000 | 2.035 | 0.366 | 25 | 0.699 |
| 3,000,000 | 0.966 | 0.181 | 37 | 0.384 |

Each ratio column independently minimizes the chosen cost over $m$.
The first two count **selected probability-angle slots** per direct
angle slot, including padding. The last column illustrates sensitivity.
For each grid cell the positive scaling iteration has
$2K(4d-1)(e-1)$ padded contributions, one per mode, side, descriptor
and update. Price each contribution **including its reversal** at
0.1 angle slots for illustration. This price has no gate calibration.
At $n=250{,}000$ the $m=13$ rotation saving could pay just 0.01176
angle slots per contribution, even before other omitted work.
At $n=10^6$ the $m=25$ allowance is 0.13104.

These numbers locate a change in the order of the rotation counts
between samples. They give no first crossing or Clifford+$T$ crossover.
The unit price ignores precision, public tag rotations and attenuation,
synthesis, reversible arithmetic, coherent table reads, wiring and
reflections. Even the $n=250{,}000$ balanced example has 125,605,025
padded cells and about $2.28\times10^{13}$ selected angle slots.
Actual comparisons require equal diamond error and gate charges for
both complete circuits. The later
[Clifford+$T$ comparison](../compiler/shared-table-cost.md) changes
the sampler, prices setup and repeated reads, and separates the
gate intervals of two concrete schedules at some sampled sizes.
Its finite workspace and arithmetic choices differ from §6.

### What one grid buys asymptotically

The small-split hybrid can be analyzed without using the constants
hidden in $O_M$. Take $2\le m\le\sqrt n$ and $w=\lceil n/m\rceil$.
Even charging static band rectangles separately, a sufficient gate
bound is
$$
 O\left(mw^{5/2}\Lambda^5+
         m^2 w\sqrt n\,T^2\Lambda^7+n^2\Lambda^6\right).
$$
The first term uses direct induction at the chunks and the summable
rank caps at the switch. Adjacent actions and uniform digits on these
children fit the displayed total. There are $O(m^2 T^2)$ band pairs.
For a pair the two padded lengths are at most $w$ each by the
$H_j\times V_j$ boxes. There are at most $w$ opposite-sign cells.
A full scan of $n$ ordinary records per pair fits $w\sqrt n$.
For this bound one may expand between band rectangles, in contrast
to the angle experiment's two region-wide conversions. The last
term pays for the two direct output actions.

There is also a one-grid **subquadratic** option. On the output,
undo each stable grouping by inverse rolling merges, using mixed
ribbons on the fully exposed tableau. For the domain this is the
inverse of appending H chunks to a V prefix in increasing key order.
For the image, first regard every chunk as internally ordered by
decreasing key. Undo the collection of these lists, the inverse of
appending V chunks to an H prefix in decreasing order. In either
case the sorted output has the required initial orientation for
the inverse merges. In a descending merge a smaller key on the left
crosses a larger key on the right, still H against V. This costs
at most one further turn per chunk plus the same bound on band
pairs, with $O(\sqrt n)$ interval records per ribbon. Finally undo
the internal descending order by a supported adjacent action in
each image chunk, costing $O(mw^2\Lambda^6)$ in all. Omitting this
last step would leave the wrong order inside a chunk. The changes
of seed can again be transported to the return extraction.

Consequently the last $n^2$ term can be replaced by
$m w^2\Lambda^6$. With $m=\lfloor n^{2/5}\rfloor$ the two larger
terms balance, giving $O(n^{19/10}T^2\Lambda^7)$ gates with just
one grid and direct subroutines. The bound uses no large recursive
cutoff. It can reuse one rectangle's space at a time. This option
trades whole-word actions for additional ribbons and transfers and
is **not** the schedule priced in the table.

## 8. Reproduction and limits

From the repository root run

```sh
uv run --no-sync python -m experiments.slab_free
uv run --no-sync python -m experiments.slab_sensitivity
uv run --no-sync pytest -q tests/test_slab_*.py tests/test_staircase_*.py \
  tests/test_packed_frontier.py tests/test_balanced_box_launch.py
```

The [merge and recurrence checks](../../../tests/test_slab_free.py)
test actual adjacent order, fixed groups, changes per chunk and rational
bounds. The [packed reference](../../../experiments/packed_frontier.py)
and [tests](../../../tests/test_packed_frontier.py) check coverage,
travel, per-chunk volume and overlapping updates through the routing
tree. The [small full transform](../../../experiments/staircase_grid.py)
uses actual Young matrix units and local mixed cells, expanding after
each run pair. Its [tests](../../../tests/test_staircase_grid.py) compare
every column for selected layouts of $S_4$ and $S_5$ and fail if the
switch or unsort is removed. The [compression tests](../../../tests/test_staircase_compression.py)
independently expand both ragged regions on five letters, including
fixed exterior assignments, either sign and the case of a column
with no work. They check the full ordinary output against the
singleton maps and enumerate the rank suffixes for placements.
The references do not jointly simulate the compressed router and
the quantum amplitudes. The [angle checks](../../../tests/test_slab_crossover.py)
and [setup sensitivity tests](../../../tests/test_slab_sensitivity.py)
compare the fast counters with explicit small schedules.
