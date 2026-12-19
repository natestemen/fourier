# Streaming a Young frontier with one stored vertex

The [frontier circuit](../../../experiments/stream_frontier.py) replaces
the materialized vertex array of the [open-cell schedule](open-cell-cost.md)
with one vertex and two compact arrays of differences. The arrays are
addressed by the unchanged seed shapes, including when the ordering and
actual run lengths are quantum data. It costs
$$
 \boxed{4nd+2K(d+1)\text{ persistent shape qubits}}
$$
for $d=\operatorname{bitlength}(2n)$ and
$K=1+\lfloor(\sqrt{1+8n}-1)/2\rfloor$.
This is an alternative implementation of
[moving the frontier](../induction/local-circuits.md#moving-the-frontier)
with explicit bounded-arity gate charges. Pending hits, temporary work,
the launch, signed words, and the rest of the QFT have separate costs.

## 1. Two records per actual seed position

Keep the [Maya changes](open-cell-cost.md#1-fixed-layout-and-coordinates)
of just the current vertex $P$. A vertex $A$ is the decreasing set of
sites $t$ with $B_A(t)\ne B_A(t+1)$, padded to $2K$ slots of a live
bit and a $d$-bit site. An edge with adjacent vertices $A,B$ stores the
symmetric difference $A\triangle B$ in strictly decreasing order. Each
site $t$ uses the **single** word $t+1$, reserving zero for padding.
The largest possible site is $2n-1$, so this code fits $d$ bits. No
orientation is needed to recover either endpoint.

Adding or deleting a box at row $i$, column $j$ exchanges the two Maya
occupancies at $q-1,q$ where $q=n+j-i$. Consequently just the two sites
$q-2,q$ can change, dropping a negative site. The intervening site
$q-1$ sees both changes and is unaltered. A strip on a run of full
seed length $\ell$ has at most $\ell$ boxes, including after hits.
Two vertices also have at most $4K$ sites in their symmetric difference.
Thus allocate two $d$-bit words per **seed position** and use just
the first $\min(\ell,2K)$ such pairs, with all excess words zero.
Only the current number of boxes depends on the middle label being
mixed. Neither the allocated length nor the address depends on it.

On each axis every label of every saved chunk belongs to exactly one
run. Store all runs in seed order in a bank of $n$ pairs. Blanks for
a public run of length zero cost no bank positions. In particular one
does not have to sum the worst-case capacities of the rows or columns.
The same two banks serve both regions, with a fresh layout after
[returning to the ordinary cut](../routing/slab-free.md#2-one-switch-in-the-full-grid).
Even though two control sectors can use different placements, every
gate schedule below is independent of the values of the controls.

## 2. Crossing and boundary interfaces

A request gives zero-based start and full length, on separate $d$-bit
words. The [window circuit](#3-moving-a-quantum-window) swaps the
reserved prefix into a clean local list of $4K$ words. It leaves its
routing in place through the use. Only the read-only start and length
determine this permutation. Reverse it after use, including all
control work. The padded suffix of the local list must be zero on the
ideal output. This holds by the same full-length bound after any
legal update.

* **Move.** Given $A$ and difference $E$, XOR $A\triangle E$ into a
  fresh vertex $B$. XOR $B\triangle E$ into $A$, clearing it. Return
  $E$ and exchange the public names of the two vertex registers.
* **Turn.** For the incoming order $A,P,B$ gather both edges at once,
  one on each axis. Reconstruct $A,B$ from $P$ and their respective
  differences. Then erase **both** gathered differences by recomputing
  them from the three vertices. There is no second copy of $P$ or
  record of a hit. Use the existing open-cell transform taking the
  middle vertex and the pending bit to $P'$ and a zero bit. Keep
  $A,B$ unchanged. The first incoming run now follows the second.
  Write $P'\triangle B$ into its list and $A\triangle P'$ into the
  other list. Erase $B,A$ from $P'$ and these new lists before
  reversing the two permutations. The two independent bank operations
  commute, and neither bank needs to be addressed while the cell acts.
* **One boundary edge.** In frontier order start with the current
  vertex $A$ and the ordinary old boxes of this run. Compute the next
  vertex $B$ by the ordinary box traversal and write $A\triangle B$
  into the gathered blank edge. Unprepare the signed word using $A,B$
  and the existing [boundary conversion](shared-table-cost.md#3-two-boundary-conversions-per-region).
  Erase $A$ from $B$ and the edge. Expansion is this operation's
  adjoint in reverse order. Both exterior endpoints are the empty
  shape. Reverse the order of the old letters when traversing a
  descending edge. A region can start and finish at opposite exterior
  endpoints, since the empty shape has the same single toggle
  $n-1$ at both.

The last procedure need never store intermediate vertices across
runs. To implement the ordinary traversal within the existing
$100000sLK$ scan allowance of the boundary budget, copy $A$ to $B$
and update $B$ as each old box is read. Each site's toggle update
is an involution. Detect equality and the insertion point by a linear
comparison scan. For deletion shift the suffix left by one, and for
insertion shift it right. Select old, neighboring or inserted value
per slot on fresh wires, copy and reverse the scan, then use the same
function on the result to erase the old list. A particular list has
strictly fewer than $2K$ live entries, so there is one spare while the
two toggles of a box are applied. The comparisons, OR of the equality
flags, selectors and copies use fewer than twenty word operations per
visited record per scan. This is the same traversal budget as for the
materialized layout, with the box and sign controls unchanged. Its
local scratch is charged separately from the frontier tape.

For a dynamic schedule, provide the two axis-local starts for a turn
and the appropriate axis-local start for a boundary. A move may
instead take a global start in the concatenated bank of $2n$ pairs.
A zero-length move leaves the vertex unchanged. Setting both lengths
and the hit to zero in a padded turn gives $A=B=P$ and exterior
degree zero, hence an identity turn. This permits a fixed loop
without a controlled version of the entire cell. When the turn is
active its two axes must be in the order expected by the cell.
The controller pays for its own metadata and hit access.
All frontier operations are exact permutations, so the clean
error budget is unchanged. Literal adjoints and telescoping on
ideal inputs justify reuse even in the presence of local leakage.

## 3. Moving a quantum window

Given a public bank of $W$ pairs and a start $a$, take
$c=\min(W,2K)$, $L=2^u$ the next power of two at least $c$.
Write $a=HL+r$ with $0\le r<L$. For each lane $i=0,\ldots,L-1$
select from indices $i+jL$ the row
$$
                         j=H+[i<r].
$$
Each selected record is the first in that lane at or beyond $a$.
Unselected rows can hold arbitrary data. Select by controlled
swaps on a binary tree, low address bit first, omitting nonexistent
right children. Inductively the chosen item in each complete or
partial group goes to its first position whenever its index exists.
This takes exactly $(W-L)_+$ pair swaps across all lanes. If $W<L$,
supply temporary zero records for the unfilled lanes.

Rotate the $L$ leading records left by $r$. The first
$\min(c,\ell)$ records now have indices $a,\ldots,a+\min(c,\ell)-1$
in order. Requests beyond the end in **other** lanes cannot affect
them. Swapping first by powers of two uses
$\sum_{j<u}(L-2^j)=Lu-(L-1)$ controlled pair swaps by decomposing
each shift into cycles. For $i<c$ use $[i<\ell]$ to swap the aligned
record into the local edge. Leave all other lanes alone and restore
everything with the physical adjoint. A swapped-out record is
actually absent from the bank until it is returned.

One pair swap costs $34d$ gates at 15 per exact CCX. A comparison
with a public constant uses at most 23 gates per bit, including
loading its bits. A controlled out-of-place increment takes at most
17 per bit. Including reversal the price is
$$
 G(W)=2\{L[23u+17(d-u)]+23dc+
        34d[(W-L)_++Lu-(L-1)+c]\}.
$$
The temporary count apart from the local edge is at most $6dL$.
The comparison and row-increment work uses at most $2d$ bits per
lane, the length tests another $2d$ each and padding at most $2dL$.
There is no lookup oracle. In particular a dynamically addressed
window still scans the bank, which matters asymptotically.

## 4. Symmetric difference price

Use the [packing switches](open-cell-cost.md#4-prices-for-the-boolean-work)
with forward cost $P(m,w)$ and $J(m)$ switches for records of
width $w$ and power-of-two count $m$. Let $a$ be the next power
of two at least $4K$ when writing a vertex, or $2K$ when writing
an edge. Put $m=2a$, $u=\log_2 m$. Pad both input streams to $a$
records. A vertex becomes one-based via addition of its live bit.
An edge needs only copying. Merge decreasing keys by the odd-even
network of size $M(a,a)$, using 22 gates per comparison bit and 17
per controlled swap bit. Each positive key has multiplicity at
most two. Keep a key exactly when positive and different from
both neighbors. Pack the surviving records by their live-prefix
ranks. Gate the final XORs by the new live bits, decoding vertex
sites with a conditional decrement and writing their live bits too.
Then reverse the entire computation.

Input conversion needs at most $17d$ gates per record. Equality
of neighbors by XOR and an AND chain takes at most $18d$,
positivity at most $17d$, and the two suppressions plus a marker
copy at most 35 gates. With
$$
 F=m(60d+50)+39d M(a,a)+P(m,d+1)
$$
the prices for XOR into a vertex and XOR into an edge are
$$
 V=2(F+2K\cdot20d)+2K(15d+1),\qquad D=2F+4K\cdot15d
$$
respectively, using the corresponding $a$ in each formula.
The scratch bound in either direction is
$$
 S=d M(a,a)+m(12d+4u+24)+3J(m).
$$
The first term saves the comparison carries. Per raw record, input
and output conversion use at most $4d$ wires together, equality and
positivity at most $3d$, and the two masks plus marker three more.
Each prefix update uses $2(u+1)$ bits, plus a zero initial count.
Each packing switch stores three flags.

Thus the dynamic prices in the [counter](../../../experiments/stream_frontier.py)
are
$$
 \begin{aligned}
 \mathrm{cell}&=2G(n)+4(V+D),\\
 \mathrm{move}&=G(2n)+2V,\\
 \mathrm{boundary}&=G(n)+V+D.
 \end{aligned}
$$
The two local edges and two neighbors need $8Kd+4K(d+1)$ wires.
Add the larger of two axis-local gathers and one global gather,
and the larger of the two symmetric-difference tapes. The latter
are used serially. The exposed peak does not require another vertex.
At $n=1{,}250{,}000$ these charges are 6,033,455,832 per cell,
4,545,515,380 per move and 2,479,794,750 per boundary edge. The
frontier scratch ceiling is 9,828,146 bits, independent of the
number of scheduled events.

## 5. Static schedule and examples

For the [static grid](shared-table-cost.md) the chunk ID of each
edge is public, so the bank scan has width $w=\lceil n/m\rceil$
for $m$ chunks. One temporary pair suffices to pad a short chunk.
A turn needs two such temporary pairs if both chunks are short.
Within a chunk, use the row lengths of the saved seed. The H start
is the prefix sum before the row and the length is that row's width.
The V start at zero-based column $j$ in a band is the number of
boxes above it plus $\sum_i\min(\lambda_i,j)$ over band rows, and
its length is $\sum_i[\lambda_i>j]$.

A per-request allowance of $400dw$ gates covers computing and
erasing these two words. Per row compute one comparison to public
$j$ and one selector at costs $23d$ and $18d$. Add the selected
term and comparison flag into their respective accumulators with
two [modular adders](direct-clifford-cost.md#one-shared-phase-gradient)
at $34d$ each. Uncompute that row's comparison, selector and
temporary copies. The forward cost fits $200d$ per row, including
the H case. Two accumulators, comparison constants and carries,
the selected word and adder padding fit $16d$ temporary bits per
request. In each of the three prices replace every $G$ by
$G(w)+400dw$. Add $32d$ scratch for two address computations
and $4d$ for short chunks.

For the exact move count use
[column order](../routing/slab-free.md#5-routing-variable-schedules-with-ordinary-gates)
in each ragged region. Let $R$ denote the number of row plus column
runs in either region and $C$ the total number of cells. Each
column has a public number $z$ of incident cells. It costs $z-1$
backward moves over the column edge if nonempty, or one forward
move if empty. Row-edge travel telescopes to the row count plus
the number of cells. Thus the two regions together cost
$2C+2m h_{\rm last}$ moves, since only the first region's final
band of H columns has no crossing. Here $h_{\rm last}$ is its row
capacity per chunk. Include $4R$ boundary uses and $4(d+1)$ for
constructing and erasing the empty endpoints.

| $n$ | Chunks | Old shape bits | Streamed shape bits | Added scratch ceiling | Larger hit table | Extra gates |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 2 | 3,228,120 | 45,080 | 151,167 | 28,460 | $2.32\times10^{12}$ |
| 100,000 | 7 | 5,094,729,882 | 7,216,986 | 1,979,070 | 16,935,821 | $2.97\times10^{16}$ |
| 250,000 | 8 | 21,208,444,600 | 19,028,280 | 4,215,671 | 52,668,288 | $2.10\times10^{17}$ |
| 1,000,000 | 11 | 186,643,769,312 | 84,062,216 | 9,414,921 | 331,812,492 | $3.60\times10^{18}$ |
| 1,250,000 | 12 | 272,713,845,606 | 110,072,726 | 9,828,938 | 458,524,656 | $5.56\times10^{18}$ |

The last row reduces persistent shape storage by a factor of 2,478
at an overhead of about 0.20% of the earlier grid ceiling. The
larger hit table is now bigger than the shape data. These are local
charges only. In particular, updating the frontier does not remove
the arithmetic histories of the other components. The finite scans
are intended for finite prices, and the asymptotic construction
retains the [offline routing](../routing/slab-free.md#5-routing-variable-schedules-with-ordinary-gates)
for variable layouts.

The [tests](../../../tests/test_stream_frontier.py) simulate literal
X, CX and CCX networks for dirty destination words, duplicate
coordinates, unaligned intervals and updates. A two-mode turn
mixes a coherent hit with a no-hit branch, and an asymmetric turn
followed by a move checks that the edge banks follow their runs.
The tests also enumerate small public column schedules independently
and compare emitted gate and wire counts against the ceilings.
