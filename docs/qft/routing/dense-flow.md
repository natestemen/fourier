# A moving reference for dense open grids

A V strip can be stored as a prefix of rows with exceptions. Its prefix
grows with the number of H runs it has crossed. An H strip can be stored
by its occupied rows, with the entire length at one row costing one
record. A conserved sum of cut slacks bounds both lists on **every**
frontier, including superpositions of intermediate paths.

Take $p,q\le K$ vertical and horizontal runs of the
[open signed grid](open-window.md#1-an-exact-change-of-the-two-boundary-bases)
with southwest and northeast endpoints $R,S$, and final lengths
$h_i,k_j$. Fix $Q\ge\ell(R)$, put $t_j=Q+j$, $L=Q+q$, and assume
$L,S_1+p=O(K)$. Use one-based indices. Define
$$
 \Delta_a=\sum_i\min(h_i,a)-\sum_{r\le a}(R_r-S_r)
                 -\sum_{j:t_j\le a} k_j,\qquad 0\le a\le L.
 \tag{1}
$$

**Circuit bound.** Given a public cap $\sum_{a=0}^L\Delta_a\le B$,
the full signed transform in either direction costs
$$
 \boxed{\ \widetilde O(K^2+K^{3/2}\sqrt B)\ \text{Clifford+T gates},
          \qquad \widetilde O(K^2)\ \text{live qubits}.\ }     \tag{2}
$$
Tildes hide powers of $\log((K+2)/\epsilon)$ for clean operator
error $\epsilon$, including synthesis and erasure. The layout of
the runs and cells is public. The margins and endpoints can be
coherent. One can always cap $B$ by $O(K^3)$ for these frames.
For empty endpoints and $Q=0$, (1) is a Gale–Ryser slack in the
given column order. The order matters, and sorting the margins
for free is unnecessary. Section 4 gives dense, half-filled open
examples with every interior slack positive and $B=O(K)$. The
bound remains cubic on half-regular closed grids.

## 1. Nonnegative slack along a cut

Follow the frontier from $R$ to $S$, subtracting V increments
$v_{ir}\in\{0,1\}$ in row $r$ and adding H increments $w_{jr}\ge0$.
The order within each family is fixed. Let $c_i$ count the H runs
preceding V run $i$ on this frontier. Its unprocessed cells are
exactly $j>c_i$. Since each horizontal strip adds at most one new
row, run $i$ uses rows at most $Q+c_i$ and H run $j$ uses rows at
most $t_j$. Define the length-$L$ binary word $u_i$ by concatenating

* the rows $v_{ir}$ up through $Q+c_i$, and
* the unprocessed hit bits of row $i$, one at each $t_j>Q+c_i$.

This is a bookkeeping word. Pending bits stay on their original
wires. It has $h_i$ ones since a consumed hit increases the V
length by one. Each H length plus its pending column sum is $k_j$.
Consequently
$$
 \Delta_a=\sum_i\left(\min(h_i,a)-\sum_{r\le a}u_{ir}\right)
          +\sum_{j:t_j>a}\sum_{r\le a}w_{jr}.                \tag{3}
$$
Indeed $\sum_i v_{ir}-\sum_j w_{jr}=R_r-S_r$, and an H run
with $t_j\le a$ lies wholly in that prefix. All summands in (3)
are nonnegative, and $\Delta_0=\Delta_L=0$.

Summing the V contribution over $a$ charges a zero at $r\le h_i$
by $h_i-r$ and a one at $r>h_i$ by $r-h_i$. If there are $m_i$
such ones, there are also $m_i$ such zeros. The minimum total cost
is $m_i^2$ by placing them closest to the threshold. The H charge is
$\sum_{j,r}(t_j-r)w_{jr}$. If H run $j$ uses $n_j$ distinct rows
strictly before $t_j$, it costs at least $n_j(n_j+1)/2$. Thus
$$
 \sum_i 2m_i\le2\sqrt{pB},\qquad
 \sum_j |\operatorname{supp} w_j|\le q+\sqrt{2qB}.           \tag{4}
$$
Store each $v_i$ as a prefix of length $\min(h_i,Q+c_i)$ and
its signed exceptions on those $Q+c_i$ rows. Store each $w_j$ as
nonzero row and length pairs. These canonical records take
$O(M)$ slots for $M=K+\lceil\sqrt{KB}\rceil$, separately from
the dense table of unprocessed hits. In particular there is no
assumption that the old V and H strips avoid one another.

## 2. A simultaneous layer with few occupied modes

Process cells by increasing $i+j$ from the northwest. On one
antidiagonal each participating V,H pair is adjacent and disjoint
from the other pairs. Only its own public hit wire is read. Write
$X,Y$ for the two unchanged neighbors in path order, $v,w$ for
its incoming increments, $z$ for its hit. With outgoing increments
$v',w'$, the invariant data of the collapsed pair are
$$
 \delta=Y-X=w-v=w'-v',\qquad a=|v|+z=|v'|.
$$
Here $|v|$ denotes the number of selected rows. Compute $\delta$
as constant intervals by merging the endpoints of the prefix,
exceptions and H rows. Together with all untouched increments
these data encode a path from $R$ to $S$ using $O(M)$ interval
additions. All layer neighbors occur as versions of this path.

As in the [open cell circuit](../induction/local-circuits.md#one-open-cell)
use $x_r=Y_r+1-r$ for $1\le r\le L+1$ and $y_r=X_r-r$ for
$1\le r\le L$, padding partitions by zeros. Extra bottom ties
cancel. The forced set $F$ consists of the rows with $\delta_r=-1$,
where $x_r=y_r$. Remove these ties and the blocked ties
$y_r=x_{r+1}$. The active input is the subset $P$ of selected
$y$ outside $F$, followed by the star if $z=1$. Its invariant degree
satisfies
$$
 d=a-|F|\le 1+|\operatorname{supp} w|.                       \tag{5}
$$
In fact $v_r=1$ outside $F$ requires $w_r\ge1$. The total degree of
the entire layer is $O(M)$ by (4), even when its **unoccupied**
free lists have quadratic total size.

Use the following reversible implementation.

1. Replace each pair and bit by its invariant data and $P$ in row
   addresses. The inverse takes the union of $F$ with finite selected
   rows to recover $v$, adds $\delta$ to recover $w$, and reads the bit
   from star membership. All operations are interval refinements,
   coalescing, and sorted joins. Long constant selected intervals
   are retained as intervals. Expand only the unforced selections,
   by joining public ranks against prefix lengths. Use the inverse
   to erase the original pair and bit before mixing.
2. Convert occupied addresses to coordinates by point queries on the
   collapsed path. Recover addresses by binary search on the strictly
   decreasing raw lists. Use increasing content order, star last, and
   apply $(-1)^{[P<F]}$ where the exponent counts pairs of contents
   with the first strictly smaller. Each finite selection counts
   forced rows of smaller row index by interval prefix sums.
3. Sort the cells by decreasing invariant $d$ with public ties. For
   rank $\nu$ use $\min(L+1,\lfloor C M/\nu\rfloor)$ particle slots
   with any fixed sufficiently large $C$, by (4) and (5). Gather the
   selected coordinates by sorting on destination slot and local
   position. Apply the [signed permutation circuits](../compiler/exterior-wedge-compiler.md)
   on these slots and the [one-particle walks](../compiler/exterior-resources.md#4-coherent-one-particle-walk)
   between them. A slot holds a coordinate or star using $O(\log K)$
   bits even when its cell has degree one. The number of available
   modes never sets the number of particle slots. Section 3 supplies
   the walk's mass and membership queries.
4. Undo the routing by the same ranks. For output subset $P'$ of
   free $x$ positions apply $(-1)^{[P'<F]}$ and convert to rows.
   Form $v'$ by adjoining $F$ and take $w'=\delta+v'$. Encode using
   the new public frontier and clear the invariants and subset by
   the reverse description from $v',w'$. A zero length on either
   axis has $d=0$ and preserves the two increments.

All intermediate representations of the edge lists on ideal
branches fit $O(M)$ records. For example the new exception list
comes from subtracting a prefix from a union of intervals, expanding
only the nonzero differences. Its size follows from (3) on the
new frontier. Use fixed capacities, masked defaults on malformed
inputs and reversible compute, copy and reverse for each Boolean
map. No history of ranks depending on an individual consumed bit
is retained across the walk. The remaining invariants, including
the collapsed path, are recoverable from either side.

## 3. Querying large interlacing lists without expanding them

### Path versions

Construct a dyadic tree on **row indices** for the coordinates
$\lambda_r-r$ of the successive collapsed path vertices $\lambda$.
Include row $L+1$. Start with $R$ and split each interval addition
into $O(\log(K+2))$ dyadic nodes, keyed by its version. At each
node $I$ the cumulative local shift $\ell_I(t)$ at time $t$ is a
piecewise constant integer, computed by a sorted prefix sum. Store
at that node the moments up to degree $b$ of all its coordinates,
including local and descendant shifts and excluding strict ancestor
shifts. Here $b$ will be polylogarithmic.

Build these records from leaves to root. A node needs one initial
record and a new one only where its local shift or a child's record
changes. At those times join the two child moment vectors and
the local shift by sorted predecessor queries. Add the child moments
and translate by $\ell_I(t)$ using the binomial formula. A local
shift event contributes records only at its node and ancestors,
so there are $O(K+M\log^2(K+2))$ records in total. Sums and
translations use exact integers with polynomially many bits in
$b+\log(K+2)$, since even a sum of absolute shifts is polynomial
in $K$. This construction works if several events share a time.

A query of node $I$ at version $t$ joins its last record with the
local shifts of its strict ancestors at $t$ and applies one final
translation. This supplies point values and sums of powers on any
contiguous rank interval by dyadic decomposition. For a **coordinate**
interval first find the two rank boundaries by binary search with
batched point queries, then read that rank interval. Use the first
$L$ rows for $y$ and all $L+1$ rows for $x$, adding one for $x$
and translating both lists into a common unsigned range. The
searches refer to complete versions, where coordinates are strictly
decreasing. Thus $\widetilde O(M)$ requests in superposition cost
$\widetilde O(M)$ gates for a batch, including the tree, using a
[sort, scan and reverse](five-thirds-audit.md#1-a-lookup-circuit-whose-inverse-works-on-failure-branches)
at each search round. The same data answer repeated requests.
There is no unit-cost random lookup.

### Both residue measures from raw lists

With ties still present set
$$
 f(z)=\frac{\prod_y(z-y)}{\prod_x(z-x)},\qquad
 c=\sum_y y-\sum_x x .
$$
The first moments give $c$. Exact cancellation and the
[star partial fractions](../compiler/exterior-resources.md#1-interface-and-bounds)
give, over surviving finite coordinates,
$$
 f(z)=\sum_x\frac{\alpha_x^2}{z-x},\qquad
 z+c-1/f(z)=\sum_y\frac{\beta_y^2}{z-y}.                    \tag{6}
$$
The star is separate. A half-integer cut $s$ reads either measure
by integrating the real part of the corresponding expression at
$s+\mathrm i u$ over $0<u<\infty$ and dividing by $\pi$. The result
is the mass to its left minus half the total mass. Subtract two
cuts to get an interval, including a singleton for membership.
In particular a cancelled tie has zero mass.

For clarity, take $b_0=O(\log(K+2))$ coordinate bits. Positive
masses lie between $2^{-2b_0}$ and $2^{2b_0}$ by strict interlacing,
so both total masses are at most $H=(L+1)2^{2b_0}$. For absolute
error $\eta$ use the [finite quadrature](../induction/skew-short-chains.md#3-reading-conditional-masses-for-all-prefixes-at-once)
with this $H$ and distance cap $2^{b_0}+1$. In detail, truncate at
powers of two below $\eta/(64H)$ and above
$64H(2^{b_0}+1)/\eta$, split dyadic panels into 32 equal pieces
and integrate the equally spaced interpolant of degree
$O(\log((K+2)/\eta))$ on each. On a panel $[v,2v]$ the midpoint
expansion of each reciprocal has ratio at most $1/64$ on a piece.
The interpolation norm at degree $m$ is at most $(2e)^m$, so the
integrated remainder decays geometrically. These bounds apply
directly to both sums in (6).

Evaluate the log product at each sample from the two raw lists.
Split dyadic coordinate intervals of width $w$ and center $u_0$
until singleton or $|s-u_0|\ge2w$. Only constantly many intervals
split per depth. The upper half-plane logarithm at a source $x$
has expansion
$$
 \log(z-x)=\log(z-u_0)
  -\sum_{r=1}^b\frac{(x-u_0)^r}{r(z-u_0)^r}+O(4^{-b})
$$
on an accepted nonsingleton interval. Center its exact moments by
binomial translation. Singletons use direct evaluation. Subtract
the two log sums and exponentiate with either sign. Throughout the
quadrature $|f|\le2H$ and $|1/f|\le |z+c|+2H$ by (6) and
half-integer separation. Both are polynomial in $(K+2)/\eta$.
Thus cancellation in $z+c-1/f$ costs only logarithmically many
guard bits for absolute accuracy. The summed absolute quadrature
weights are also polynomial by the interpolation bound. Taking
$b$ and the working precision sufficiently large powers of
$\log((K+2)/\eta)$ suffices by the same range reduction and series
estimates as in the linked quadrature proof.

### Walk and total resources

Take $\eta<2^{-2b_0}u/32$ for a small relative tolerance $u$.
Threshold at $2^{-2b_0}/2$ to obtain exact empty groups and exact
raw membership. The two child masses in a binary launch can be
approximated separately, since only their ratio enters the angle.
Use the matched box masses for the acceptance flag, and the usual
separate star descriptor. With $u$ inverse polynomial in
$(K+2)/\epsilon$, the [rotation and reflection error estimates](../compiler/exterior-resources.md#probability-rotations-and-synthesis)
apply. In particular retain the raw source on misses, use disjoint
failure flags, exclude each target from the controls of its rotation,
and erase the arithmetic even on nonzero signal inputs. The
arithmetic order for one answer is fixed independently of the other
requests. Only exact queries are shared. Simultaneous lookups and
uncomputation therefore implement the product of the private
launches. Use one reflection per particle.

Each layer has $O(M\log(K+2))$ allocated slots. Uniform coordinate
width gives polylogarithmically many walk and binary sampling rounds.
Each round costs $\widetilde O(M)$ including all searches, quadrature,
arithmetic and synthesis. A polynomial upper bound on the number
of physical rotations and ideal particle calls suffices to divide
the error by telescoping, including the inverse wedges on their ideal
images. Initial and final conversion to full row arrays uses
$\widetilde O(K^2)$ gates once at each end. Reuse the temporary
space across the $O(K)$ layers. This gives (2).

## 4. Scope and a dense family

Let $K$ be a positive multiple of four, $s=K/4$, $p=q=Q=K$ and
$$
 R=((K+s)^K),\qquad S=(s+1,s^{2K-1}).
$$
Use two V runs of length $K+j$ for each odd $1\le j<K$, in any
order. Write $C_j=\#\{i:h_i-K\ge j\}$ and start with $k_j=s+C_j$.
For each odd $j<K-1$ move one unit from $k_j$ to $k_{j+1}$, and
increase $k_K$ by one. Then $\Delta_a=1$ for $1\le a\le K$,
$\Delta_{K+j}=1+[j\text{ odd and }j<K-1]$ for $1\le j<K$,
and $\Delta_{2K}=0$. Thus $B\le 3K$ despite positive slack at
every interior threshold.

Take $\kappa=(s^K)$. The old V strips each add a full height-$K$
column. The old H strips each append a row of length $s$, with
the last also adding a box to the top row. Start the matching
with a prefix of $j$ ones in each row of length $K+j$. For each
perturbed odd $j$, choose either one of its two rows and move
its last hit one column to the right. These give $2^{K/2-1}$
legal inputs. The matching and its complement each have $K^2/2$
hits, so the [overlap defect](defect-routing.md#1-a-conserved-nonnegative-count)
in either orientation is at least $K^2/2$. All margins are
$\Theta(K)$. Bound (2) covers the entire sector.

For closed grids with $p=q=K$ even, $Q=0$ and every margin $K/2$,
$\Delta_a=K\min(a,K-a)/2$ and $B=K^3/8$. This cost cannot be
removed by separately reordering the runs. There are at least
$2^{K^2/4}$ legal matchings, by independent choices of the two
permutation matrices on disjoint $2$-by-$2$ tiles. In contrast,
when $B=O(K)$ even the pending hits differ in $O(K)$ positions
from the prescribed prefixes by (4). All labels, including the
endpoints and margins, then need only $O(K\log(K+2))$ bits.
Any encoding of the half-regular family through these low-slack
sectors needs substantial additional registers or many factors.
This is a limitation of this representation and gives no general
QFT lower bound.
