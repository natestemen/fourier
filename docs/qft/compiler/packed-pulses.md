# A fixed clock for the occupied staircase cells

18 December 2026. The [reference](../../../experiments/packed_pulses.py)
uses the two saved lists of chunk shapes to determine *when* to run
each part of the [open-cell circuit](open-cell-cost.md). The clock
has the same length on every input sector. No decision depends on a
pending match, a measured tableau or the exterior degree. The total
number of cell **entries** has the simple public bound $6mn$ for
$m$ chunks per side and area $n$. The sharper count below also
budgets particle calls and frontier moves. The
[finite comparison](packed-table-cost.md) charges decoding on every
tick, even if the command is empty.

## 1. Traverse columns in both regions

Use dyadic bands $[r,2r)$ of one-based rows, $r=2^j$, with chunk
width $w=\lceil n/m\rceil$. Use H runs for horizontal rows and V
runs for vertical columns **within** each band. Omit only runs of
zero seed length. A nonempty run may still have no old boxes. All
its allowed crossings have to be scheduled.

In the first region V is on the image side, H on the domain side.
Reverse the direction along the frontier relative to the
[original schedule](../routing/slab-free.md#5-routing-variable-schedules-with-ordinary-gates).
Visit V lines in descending band order, H partners in ascending
band order, taking $j_H<j_V$. Within each band use the original
chunk and run order. Thus the V list is the previous row list and
the H list the previous column list. Changing which loop is outer
only interchanges disjoint cells. Every run sees exactly its old
partner order, and the physical image and domain ports of the
cell retain their meaning. Traversing the frontier backwards
exchanges the two **neighbor addresses** supplied to the kernel.
It does not transpose the Young matrix or change a sign.

In the second region V is on the domain side, H on the image side.
Use V in ascending band order and H in descending band order, taking
$j_H\le j_V$. This is the original direction. With $h$ H runs in
all, each V line sees a single interval $[a,c)$ of H indices.
These are prefixes with nonincreasing $c$ in region one and
suffixes with nonincreasing $a$ in region two. Empty lines, if
present, trail the active lines, since the first H band is present
for nonzero total area.

The [streaming frontier](stream-frontier.md) starts at the path
endpoint. In descending H index order, put each V edge at its
initial cut $a$ and finally at cut $c$. The incoming pair at a
turn is H then V. The outgoing pair is V then H. After a turn
that has more H partners in the same line, step back over the
V edge. After the last turn in a line with another active line,
move forward over the $c-a_{\rm next}$ H edges of indices
$c-1,\ldots,a_{\rm next}$. In region one this is the number
of partners just visited, in region two it is the number about
to be visited. Prefix travel to the first turn and suffix travel
after the last each traverse at most $2n$ edges. With no turn
just walk the initial path. These rules keep one stored vertex
at the valley or peak throughout.

## 2. What one tick does

Let $K=1+\lfloor(\sqrt{1+8n}-1)/2\rfloor$, choose a public particle
block size $1\le q\le K$ and a positive move allowance $B$.
For H length $u$ and V length $v$, reserve
$$
 t(u,v)=\left\lceil\frac{\min(u,v,K)}q\right\rceil
$$
consecutive ticks. The exterior degree is at most the numerator by
the [strip identities](open-cell-cost.md#3-convert-the-middle-label-in-both-directions).
Split only the independent walks in the middle of the two wedges.

1. On the first tick gather both edges, reconstruct the two neighbors,
   clear the old edges, and return the blank windows. Take the pending
   bit at this crossing's ordinal by a controlled swap. Convert the
   valley and bit into the signed subset, erasing both, and prepare
   one wedge on $K$ slots. Hold the two neighbors, degree and particle
   list across ticks. No old valley, placement label or hit remains.
2. In each useful tick derive the geometry from the neighbors, build
   a table, run $q$ particle slots beginning at offset $0,q,2q,\ldots$,
   and erase the table and geometry. For each block index, compare
   the selected offset to that public index and swap the corresponding
   ranks into a clean window, with zero extension. Undo the swaps
   after the walk. Use the degree to mask all positions outside the
   wedge. Block selection depends only on the immutable clock data.
3. On the last tick apply the inverse wedge and peak conversion.
   Gather the same blank edge windows by their unchanged addresses,
   write the two new differences and erase the neighbors. Reverse
   routing and perform the indicated move over V, if any. No
   repositioning occurs between two useful ticks of the same cell.
4. Up to $B$ forward H moves fit on the last tick of a line. A gap
   of $g$ edges consumes $\lfloor\max(0,g-1)/B\rfloor$ additional
   ticks. The last active line exits by the separate suffix walk.

Each tick has a full entry, walk, exit and move budget. To bypass a
conversion, swap only enabled operands into separate work registers
using the corresponding first/last predicates. Supply the empty
shape to each vertex port otherwise, zero lengths, zero bit, degree
zero and zero rank list. The empty shape is the fixed toggle $n-1$,
which can be represented by XOR with its public code at the ports.
The empty turn has zero strips and phase $+1$. For entry, return
the two cleared windows before continuing. For exit recover the
new differences from fresh windows. This permits an idle conversion
while a different cell's neighbors and wedge are live. An inactive
move uses a zero-length window and hence preserves the vertex. On
a rewind-only tick or the empty suffix of the clock every particle
has its live predicate off, including the reflections and output swap.

## 3. A uniform bound from the areas

Fix one **original** V column of height $A$ in its seed, before
cutting into bands. In band $r\le A$ its contribution has length
$\ell_r=\min(r,A-r+1)$. In each opposite chunk it meets at most the
first $z_r$ rows, where
$$
 z_r=\min(w,r-1)\quad\text{or}\quad z_r=\min(w,2r-1)
$$
in the two regions respectively. Thus there are at most
$m\sum_{r\le A}z_r$ entries for this column, bounded by $2mA$ and
$4mA$ respectively. Sum over columns of total height $n$ on each
V axis. For a tighter bound maximize the entry count divided by
$A$ before multiplying by $n$ and rounding down. Only powers of
two need be checked for entries.

To count useful ticks let
$f_r=\lfloor(\min(\ell_r,K)-1)/q\rfloor$. For an opposite
shape with nonzero rows $u_i$, the exact contribution is
$$
 \sum_{r\le A}\sum_{i\le z_r,\ u_i>0}
    \left(1+\min\{f_r,\lfloor(u_i-1)/q\rfloor\}\right).
$$
The first terms cost at most $\sum z_r$. Each additional group
$(i,j)$ of $q$ boxes in row $i$, starting after its first box,
earns the number of rectangles $[1,z_r]\times[1,f_r]$ covering
that point. Relax the row and partition constraints and take the
largest multiplicities of at most $E$ different points.

Always $E=\lfloor w/q\rfloor$ suffices. When $q$ is at least the
band count, one may instead use
$$
 E=\min\{\lfloor w/q\rfloor,\lceil(w-z_{\rm last})/q\rceil\}.
$$
Indeed in a fractional relaxation a missing first box among the
first $z_{\rm last}$ rows pays at least one, and a fraction costing
one box of any extra point pays at most one. Fill missing first
boxes, discarding fractional extras as necessary. Round the last
remaining fraction **up**. The independent original bound still
applies. Rounding down after reserving the first boxes is unsafe.

The sum of the largest $E$ multiplicities is
$\sum_{j\ge1}\min(E,\#\{\text{points covered at least }j\text{ times}\})$.
All but the last rectangle are nested. Start with the last rectangle
$(x,y)$ and sweep preceding rectangles $(z,f)$ from large to small.
At each iteration the next coverage area is
$zf+xy-z\min(y,f)$, the union with the current rectangle since
$z\le x$. Replace the current rectangle by $(z,\min(y,f))$, their
intersection. Include the last intersection at the end. This works
also when the final, truncated band is taller than its predecessor.

Multiply the resulting bound for one opposite chunk by $m$.
Add $\sum_{r\le A}\lfloor\max(0,mz_r-1)/B\rfloor$ rewind ticks,
charging the preceding or following V line as in §1. Call this
sum of useful and rewind bounds $P(A)$. The public region duration is
$\lfloor n\max_{1\le A\le w}P(A)/A\rfloor$. Between successive
jumps $A=r+qf_r$ the numerator is constant, so the
[counter](../../../experiments/packed_pulses.py) checks just the
first height of each such interval. The maxima for entries and
ticks need not occur at the same height.

## 4. Decode a tick without a history tape

Use the two lists of at most $n$ occupied runs. Precompute
$\lceil\min(u,K)/q\rceil$ per run, so the smaller of the two
block counts gives the paired duration. A scan over H per V
gives $a,c$, useful ticks, then the next gap. Prefix sums on V
give the starting and ending clocks and number of preceding cells.
If $s=\operatorname{bitlength}(n)+2$, a line has at most $n$
useful ticks, since each duration is bounded by its H length.
Hence the clock and hit prefixes fit $2s$ bits, including rewind
ticks. One V record uses $13s$ bits for two cuts, two clocks,
duration, gap, hit prefix, block count and bank start and length.
An H record uses $3s$ for block count and bank start and length.
Padded V records can have empty clock intervals and H padding
can have zero length. The two lists thus take at most $16sn$ bits,
plus scalar totals. They can be recomputed from the seed shapes
to clear them after the walk.

For public tick $t$ select the V record containing it. Subtract
its starting clock. Scan H to accumulate durations in $[a,c)$.
The enclosing interval gives the current row $i$, offset, first
and last predicates, and hit ordinal $\mathrm{base}+i-a$. At or
after the last useful tick of the line take the corresponding
$B$-edge slice of the decreasing gap indices, clipped at the
next cut. Beyond the final clock return a blank. Uncompute the
entire description from the unchanged directory after the tick.
No routing decision has to be recovered from a changed vertex.

The [tests](../../../tests/test_packed_pulses.py) compare this
decoder with an event-by-event path, probing ticks in reverse order.
They replay every pair of two-chunk partitions through width four
and random ragged inputs. Additional checks enumerate the coverage
bound through area fourteen and test both rounding and final-band
counterexamples. This is a reference for the control schedule.
It does not emit the entire controlled QFT.
