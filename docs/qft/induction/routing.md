# Routing a controlled permutation through a skew Young word

The purpose of this reduction is to implement the controlled skew action
needed for carrier extraction without a scan of the ambient tableau at
each recursive call. It uses fixed permutations of adjacent panels and
a reversible Beneš network. It works for arbitrary inner shapes. In
particular it does not need a width estimate for an old prefix.

## 1. Statement and dependencies

Use the real Young orthogonal convention. Let $F(n)$ cost the full
symmetric-group QFT through size $n$. For an interval of $b$ consecutive
labels of a standard tableau of size at most $n$, write $P_n(b)$ for
the cost of
$$
 |g\rangle|\psi\rangle\longmapsto
 |g\rangle\,\rho(g)|\psi\rangle,\qquad g\in S_b .
$$
Here $g(i)$ is the destination of input $i$, with indices starting at
zero. The restriction to the interval is the skew action at fixed
endpoints. Superpositions of endpoints, permutations and exterior
registers are allowed. Let $U_n(b)$ cost the fixed permutation gathering
even positions before odd positions, stably, and $B_n(b)$ the stable
exchange of two specified consecutive panels of total length $b$.
Costs also cover adjoints. We use bounded-arity gates with a public
wiring schedule. Tildes suppress fixed powers of the logarithms of the
ambient size and inverse tolerance.

The local dependencies for routing are the following.

* A mixed horizontal and vertical strip exchange is the **physical
  block permutation** in the normalized signed basis, including its
  phases. In the ribbon description it is a signed exterior power of
  a square interlacing Cauchy matrix on the connected components.
  See [§5 of the two-dimensional argument](two-dimensional.md)
  and the [exchange reference](../../../experiments/strip_exchange.py).
* For a table of $c$ interlacing modes, the exterior action on any
  occupation sector costs $\widetilde O(c+1)$, including coherent
  control of the table and the degree. This uses a common table for
  the particle registers. Paying for a fresh length-$c$ table at
  every particle would give a different recurrence. See
  [§4 of the two-dimensional argument](two-dimensional.md).
* We use the signed skew vector and last-box preparation of
  [the batched-induction note, §2](batched-induction.md), with
  the near-linear interlacing arithmetic of the
  [residue calculation](../compiler/exterior-resources.md#3-integer-moments-for-the-residue-masses).

Section 6 states the additional full-transform recurrence needed to
close the argument. Under these inputs the simultaneous bounds are
$$
 P_n(b),U_n(b),B_n(b)
   =\widetilde O(n^{1/4}b^{3/2}),\qquad
 F(n)=\widetilde O(n^{7/4}).
$$
For short intervals the direct $\widetilde O(b^2)$ bound is also
available. None of the routing steps calls a signed induction grid
on a nonempty initial shape.

## 2. What travels with a run

Keep a standard word as one record per label giving the actual row
and column of its box. The content is their difference, column minus
row. A Young generator needs just its two records. On a swappable pair
it mixes the two orders, and for a forced pair it multiplies by the
appropriate sign. To implement the two-by-two action, sort the pair
into canonical order retaining an order bit, rotate or reflect that
bit, then undo the encoding. Thus there is no need to recover the
shape before each subinterval. A whole tableau can be converted from
row labels by stable grouping and occurrence ranks, and from contents
by ranking occurrences along each diagonal. On a straight shape the
first box on diagonal $d$ is $(1+\max(0,-d),1+\max(0,d))$ and the
boxes on that diagonal occur northwest first. These conversions and
their inverses cost $\widetilde O(n)$ once at a full-word interface.
All recursive actions work directly with box records.

A signed run encodes only the boxes it adds. For a horizontal strip
store the nonempty row intervals with their coordinates. For a
vertical strip store the nonempty column intervals. A horizontal
strip grows only the first row in any equal-length plateau of its
initial shape, including a possible new row. A partition of size at
most $n$ has at most $\sqrt{2n}$ distinct positive lengths. The
transpose gives the vertical case. A run of public length capacity
$H$ therefore needs only
$$
 m(H)=\min(H,1+\lceil\sqrt{2n}\rceil)
$$
records, plus its length. Use a canonical sorted representation and
empty padding. The order of the runs is public at each step, so a
run can keep its own wires through a crossing. The contents of those
wires change. The logical order of the two runs is then reversed.

At fixed run boundaries the signed subspace is a product of
one-dimensional skew factors, one per run. Distinct boundary chains
are orthogonal. Given a word in that subspace, compute its compact
intervals by grouping and apply inverse skew preparation to clear the
word. Conversely prepare the word and erase the intervals by grouping
the resulting records. For a remaining strip $D$ of sign $\sigma$,
the probability of last box $q$ is
$$
  \frac1{|D|}\prod_{p\in D,\ p\ne q}
           \left(1+\frac{\sigma}{q-p}\right).
$$
Here $p,q$ denote contents. The phase for this deletion is
$\sigma^{\#\{p\in D:p>q\}}$. The candidate boxes are chain ends,
and products telescope along each interval. The stated last-box
primitive therefore needs only the run records. No initial shape
is needed. One deletion and its reversible update cost
$\widetilde O(m(H)+1)$, so conversion in either direction costs
$\widetilde O(H\sqrt n)$ for $H\ge1$. For the whole panel, use
prefix sums of actual run lengths and a sorting network to transfer
records between consecutive word positions and padded run slots.
The total length capacity, including empty slots, will be
$\widetilde O(b)$.

### Local cost of a mixed exchange

Suppose the two public capacities are $H,K>0$. The union of the two
changed sets is exactly the skew diagram between the exterior
boundaries. Its mixed decomposition rules out a two-by-two square.
Consequently every content occurs once, and the connected components
are ribbons with consecutive content intervals. Indeed a repeated
diagonal would force a square by skew convexity. In increasing
content order, consecutive contents are horizontal or upward neighbors
within a component. Distinct components have at least one missing
content between them.

Sort the input intervals by their lower contents. Each is a straight
segment with known coordinates and direction. Compare endpoints of
neighboring segments to recover component breaks and the steps between
segments. Internal steps are already given in compressed form.
Thus component endpoints, numbers of upward steps and all changes
of direction take $O(m(H)+m(K))$ records. For vertical first the
targets of upward steps must be vertical, the targets of rightward
steps horizontal, and each component's low endpoint is optional.
For horizontal first the *sources* of these steps are forced with
the same respective types, and the high endpoints are optional.
This follows by inspecting the two boxes of each step in the two
allowed run orders. In either case the number of optional vertical
choices is the vertical length minus the number of upward steps.

Reversibly replace the two runs by the common ribbon data and the
chosen endpoint subset. The inverse splits straight segments at their
ends, assigns the forced step records and optional endpoints, then
sorts and coalesces by row or column. Store the common geometry
canonically, merging straight segments across the old run cuts, so
that it can be erased from the new pair. The two encodings recover
one another without storing the old intermediate shape. The signs
in the mixed formula use counts of ordered pairs of contents from
unions of intervals. Such counts need no quadratic loop. Sort all
interval boundaries, including each upper endpoint plus one, and
prefix-sum the two coverage indicators. On a constant-coverage
segment of length $d$, each included right-hand point counts the
earlier left-hand points, with an additional $\binom d2$ total
when both indicators are set. Only parity is needed.

There are at most $m(H)+m(K)$ components. The signed exterior action
therefore gives the mixed crossing cost
$$
 \widetilde O(m(H)+m(K))
      =\widetilde O\bigl(\min(\sqrt n,H+K)\bigr).
$$
The reverse order uses the adjoint. A zero actual length gives a
masked identity with the logical order changed. The public bound
still pays for its circuit. All sorting, prefix and merge operations
here use only the two local arrays. In particular a new ambient
boundary of cost $\sqrt n$ is **not** loaded at each short crossing.

### Local cost of an equal-sign exchange

Expand the run of smaller **public capacity** into singleton records
with its normalized signed amplitudes. The normalized one-box vector
has coefficient $+1$ for both signs, since the inversion count is
zero and the product is empty. Choosing its sign opposite to the
other run therefore introduces no phase in either direction. Move the
singletons past that run in the order preserving their mutual order.
Each mixed crossing costs $\widetilde O(\sqrt n)$. The composite
permutation carries the original product of character spaces to
the exchanged one by conjugation. Hence the moved singletons lie in
the appropriate signed subspace together and can be compressed with
the inverse conversion. Their internal order may be in superposition.
The cost, including both conversions, is
$$
 \widetilde O\bigl(\sqrt n\min(H,K)\bigr).
$$
Actual lengths only activate slots. No decision about which register
to expand depends on a quantum comparison of the two lengths.

## 3. Fixed adjacent panel exchange

Fix a sufficiently large integer $M$, independent of $n,b$ and the
accuracy. For $b<2M\sqrt n$ use a direct adjacent permutation at
cost $\widetilde O(b^2)=\widetilde O_M(n^{1/4}b^{3/2})$. Otherwise
put $w=\lfloor b/M\rfloor$ and split each panel into consecutive
chunks of size $w$ and at most one shorter final chunk. There are
at most $2M+2$ nonempty chunks, all at fixed public locations.
Set
$$
 r=\left\lceil n^{1/4}\sqrt w\right\rceil .
$$
Here $w\ge\sqrt n$ and $r\le w$.

### Putting a chunk into a chosen character space

For a chunk of size $d\le w$ let $D$ be its restricted representation
on the standard word. With the real Fourier convention
$\sqrt{d_\nu/d!}\,\rho_\nu(g)_{i,j}$ use the isometry
$$
 E_D|\psi\rangle=(F_d\otimes I)
     \frac{1}{\sqrt{d!}}\sum_{g\in S_d}|g\rangle D(g)|\psi\rangle .
$$
Uniform permutation preparation uses independent factorial digits
and reversible order statistics in $\widetilde O(d)$ gates, as in
[the permutation conversion](../../../NEW_METHODS.md#146-an-actual-peripheral-improvement-near-linear-permutation-encoding).
For any isometric copy $J_t$ of $\nu$, real Schur orthogonality gives
$$
 E_D J_t|j\rangle =
  \frac1{\sqrt{d_\nu}}\sum_i|\nu,i,j\rangle J_t|i\rangle .
$$
Save $j$ and a coherent copy of $\nu$, replace $j$ by a standard
tableau $T_0(\nu)$, and apply $E_D^\dagger$. The word now contains
$J_t|T_0(\nu)\rangle$. This operation works in superposition without
finding any $J_t$.

Choose the first panel's seed by filling rows longer than $r$ in
row order, then the remaining columns in column order. The first
part gives at most $\lfloor w/r\rfloor$ horizontal runs and the
second at most $r$ vertical runs. For the second panel transpose
this prescription, starting with long vertical runs. These are
standard tableaux, since every initial segment is a Young diagram.
Generators inside each run act by its assigned sign. In **each**
part give slot $i$ length capacity $\lfloor w/i\rfloor$ by
monotonicity of the lengths, including after the leading rows or
columns are deleted. The seed and run masks can be computed by
sorting and prefix counts in $\widetilde O(w)$ per chunk. For example
list its cells by row, sort the remaining cells by column and row,
and rank the resulting cells within each run. The saved shape
determines all masks and lengths throughout the exchange.

Compress the resulting word into its signed runs. Exchange every
first-panel run with every second-panel run exactly once in a fixed
stable crossing schedule, then expand back to standard words. The
product is the desired block permutation $W$ on the seeded subspace.
For each moved chunk, $W D(g) W^\dagger$ is the action of the same
$g$ on its new interval, since $W$ preserves within-chunk order.
Thus $WJ_t$ is an appropriate copy at the destination, even when the
multiplicities are entangled. Apply extraction there, erase the
exposed seed against $\nu$, restore the saved $j$, clear the saved
shape and invert extraction. This gives $W$ on the original
unrestricted state with clean ancillas. The operations on different
chunks intertwine simultaneously because the disjoint subgroup
actions commute. A spectator does not retain the chunk's old
endpoints, which can change under $W$.

### Summing the public capacities

Per panel there are $O(b/r)$ long slots and $O(br/w)$ remaining
slots, including the padding of shorter chunks. The sum of all
length capacities is $O(b\log(w+1))$ by the harmonic bound.
For opposite-sign pairs sum the length bound $H+K$ over pairs.
For equal signs every pair has a long slot on one side and a
remaining slot on the other. Charge the minimum capacity to the
remaining slot, once for every long slot on the other side. Including
the conversions, the nonrecursive cost is at most
$$
 \widetilde O\left(
     b\sqrt n+\frac{b^2}{r}+\frac{b^2r}{w}
                    +\frac{\sqrt n\,b^2}{r}\right)
   =\widetilde O_M(n^{1/4} b^{3/2}).
$$
The calls to extraction and its inverse add only a constant number
of controlled actions and smaller QFTs per chunk. With envelopes
over shorter lengths, the resulting recurrence is
$$
 B_n(b)\ \le\
 C M\bigl(P_n(\lfloor b/M\rfloor)+F(\lfloor b/M\rfloor)\bigr)
       +\widetilde O_M(n^{1/4}b^{3/2}).                    \tag{1}
$$
The absolute constant $C$ multiplying the recursive terms is
independent of $M$. One can equivalently sum over the actual public
chunk sizes and apply the inductive bounds to each size. No recursive
call is made once per run or once per crossing.

## 4. Reversible routing controls in near-linear size

Pair adjacent input positions and adjacent output positions. When $b$
is odd each side has a final singleton. View a position $i$ as an
edge joining its input pair to the output pair containing $g(i)$.
A full pair must route one incident edge to each of two children,
called upper and lower. A singleton must route upwards. The following
computes the switch settings with a public schedule, including
two-edge components and odd lengths.

If $b$ is odd add one dummy edge with index $b$ and $g(b)=b$,
completing both pairs. Give it the smallest comparison rank, with
all other ranks distinct. This dummy exists only in the control
computation. On the resulting even set of edges define
$$
 s(i)=i\mathbin{\mathrm{xor}}1,\qquad
 t(i)=g^{-1}(g(i)\mathbin{\mathrm{xor}}1),\qquad u=s\circ t .
$$
The two involutions give the other edge at the input and output
vertices respectively. Their alternating components are even cycles,
possibly two parallel edges. The permutation $u$ has exactly two
orbits in each component, the two parity classes of the cycle. Each
of $s$ and $t$ exchanges those classes. Color the class having the
smaller minimum rank **lower**, and the other upper. Concretely, if
$m(i)$ is the minimum rank on the $u$-orbit of $i$, test
$m(i)<m(s(i))$ for the lower color. Both neighbors of the dummy
are upper, so after dropping the dummy both true singletons route
upwards as required.

The minima can be computed simultaneously. Start with $p_i=u(i)$
and $a_i$ the rank of $i$. At each round form fresh arrays
$$
    p'_i=p_{p_i},\qquad a'_i=\min(a_i,a_{p_i}).
$$
After $j$ rounds each minimum covers $2^j$ successive orbit elements,
starting at $i$. Use $\lceil\log_2(b+1)\rceil$ rounds. A lookup round
is one batched sorted join on $O(b)$ records with their return
indices. Here the lookup keys $p_i$ are even a permutation.
Constructing $g^{-1}$ and $t$ uses the same mechanism. Fixed
compare-exchange networks, reversible comparisons on $O(\log b)$
bits and reverse sweeps give $\widetilde O(b)$ gates in total. For
example retain the comparison bits, copy out the desired function
and reverse the computation. No step pays for an indexed read at
each individual edge.

In each actual input pair use one switch to put the upper edge at
the even position. Compute the analogous switches at the output
pairs to send the upper and lower edges to their true destinations.
In each color the true edge $i$ specifies the child mapping
$$
       \lfloor i/2\rfloor\longmapsto\lfloor g(i)/2\rfloor .
$$
The coloring makes these two arrays permutations on
$\lceil b/2\rceil$ and $\lfloor b/2\rfloor$ positions respectively.
Sorting on color and source pair writes them in standard order.
Compute and retain the switches and both child parameters from the
unchanged $g$. At the end reverse the control computation to clear
them. The reversal does not inspect the transformed Young word.

Apply the input switches as controlled adjacent Young generators,
gather even slots first, apply the two child actions on consecutive
intervals, undo the gather and apply the output switches. These are
**representation actions** throughout, including the gathers.
Tracing an edge proves that their product is $\rho(g)$. There are
no dummy boxes in the representation and no gates moving boxes
outside the specified interval. For $b\ge2$ this gives
$$
 P_n(b)\le P_n(\lceil b/2\rceil)+P_n(\lfloor b/2\rfloor)
                      +2U_n(b)+\widetilde O(b).             \tag{2}
$$
At sizes zero and one these actions are identities. The circuit
does not recursively wrap a controlled gate around the children's
circuits. Each child gets its permutation as ordinary input data,
and both child circuits run on every branch.

## 5. A stable gather from fixed exchanges

For $b\ge4$ split at the even length $a=2\lfloor b/4\rfloor$.
Gather each half recursively. The resulting logical order is
$$
    E_1,\ O_1,\ E_2,\ O_2 ,
$$
with the same parity convention in both halves because $a$ is even.
Exchange the adjacent panels $O_1,E_2$. Their total length is
$a/2+\lceil(b-a)/2\rceil=\lceil b/2\rceil$. This proves
$$
 U_n(b)\le U_n(a)+U_n(b-a)+B_n(\lceil b/2\rceil)
                    +\widetilde O(b).                      \tag{3}
$$
For $b<4$ use a fixed adjacent word. The inverse gather uses the
adjoint circuit. All split points in (1)–(3) are public. In
particular the choice of a shorter last chunk or a singleton child
introduces no recursive search over possible lengths.

## 6. Coupled recurrence and precision

For clarity, the extra input from the
[two-dimensional full transform](two-dimensional.md) is
$$
 F(n)\le C M\bigl(P_n(\lfloor n/M\rfloor)
                       +F(\lfloor n/M\rfloor)\bigr)
                 +\widetilde O_M(n^{7/4}) .                \tag{4}
$$
Here and in (1) $C$ may be increased to the larger of two absolute
constants. The root uses chunks $w_0=\lfloor n/M\rfloor$ and the
cutoff $r_0=\lceil n^{1/8}\sqrt{w_0}\rceil$, distinct from the
panel cutoff in §3. To see the accounting in (4), each side has
$O(n/r_0)$ initial runs and $O(nr_0/w_0)$ remaining runs after
grouping. The two same-sign rectangles stream across prefixes of
height or width $O(n/r_0)$ starting at the empty diagram. Their
combined length-dependent cost is $\widetilde O(n^3/r_0^2)$.
A $\sqrt n$ boundary charge per tile and the additive run lengths
cost at most
$$
 \widetilde O\left(
  \sqrt n\,(n/r_0+nr_0/w_0)^2 + n(n/r_0+nr_0/w_0)
 \right).
$$
These terms and the boundary conversions fit
$\widetilde O_M(n^{7/4})$. The two-dimensional argument supplies
the validity of that grid and the extraction count. Routing uses
(4) only for full transforms on straight shapes.

Here is an explicit induction leaving slack for integer splits.
Fix an overall cap $N$ and a common precision parameter $L$.
Bound nonrecursive costs by the displayed powers times $K_M L^D$
for one fixed $D$, increasing $K_M$ as necessary. One can take
$L\ge\log(2N)$, with the accuracy choice below. For $1\le b\le n\le N$
claim the upper bounds
$$
\begin{aligned}
 F(n)&\le A n^{7/4} L^D,\\
 P_n(b)&\le A n^{1/4} b^{3/2} L^D,\\
 U_n(b)&\le \alpha A n^{1/4} b^{3/2} L^D,\\
 B_n(b)&\le (\alpha/2) A n^{1/4} b^{3/2} L^D ,
 \qquad \alpha=1/16 .
\end{aligned}
$$
Induct on $n$, and within $n$ on $b$, proving $B,U,P$ in that
order and then $F(n)$. Smaller QFTs use their own ambient sizes.
For a full transform below the fixed base threshold use the direct
finite-size construction. For any fixed bounded $b$ use adjacent
generators, including reversible sorting of $g$ for the controlled
case. The constants in these bases may depend on $M$.

The recursive terms in (1), in units of
$A n^{1/4} b^{3/2} L^D$, are bounded by
$$
 C M^{-1/2} + C M^{-3/4}(b/n)^{1/4}
        \ \le\ 2C M^{-1/2}.
$$
The same bound applies in (4) in units of $A n^{7/4}L^D$.
Choose $M$ once so this is at most $\alpha/4$. Both splits in
(2) and (3) have the sum of the children's $3/2$ powers at most
$(3/4)b^{3/2}$ beyond an absolute constant threshold, since the
limiting ratio is $1/\sqrt2$. In (1) the additive term can be
absorbed into another $\alpha/4$ by enlarging $A$. In (3) the
exchange term uses at most half the ratio of the $3/2$ powers
because the $B$ bound has half the coefficient of the $U$ bound.
Thus (3) uses at most
$3/4+(1/2)(\lceil b/2\rceil/b)^{3/2}<0.96$
for all sufficiently large $b$. Equation (2) uses at most
$3/4+2\alpha=7/8$. Taking $A$ sufficiently large after $M$ covers
all additive terms and all bounded bases. The argument applies to
the maximum through each length by using the increasing right-hand
side for each actual size.

The recursive coefficients count actual invocations. A sorting
network, a mask calculation or a precision-dependent arithmetic
circuit contributes to an **additive** term. In particular $E_D$
calls a single $P_n(d)$ and a single $F(d)$ and its adjoint calls
their inverses once. The map $E_D$ is used only as a clean isometry
on its prescribed input, with extraction and unextraction always
implemented by those same whole circuits. No accuracy-dependent
amplification surrounds a recursive call.

Finally fix $0<\epsilon\le1$ and, for a large fixed constant $C_0$,
take a common local tolerance
$$
 \tau=\left(\frac{\epsilon}{C_0(N+2)}\right)^{10},
 \qquad L=\left\lceil\log_2(2N/\tau)\right\rceil .
$$
Use the local synthesis bounds at this precision throughout the
recursion, including state preparations, arithmetic and any clean
block-encoding subroutines. Count each local approximation at least
once in the additive work bound, even if its ideal cost is zero.
The induction just proved bounds their total number by
$O_M(N^{7/4}L^D)$. Local implementations must bound vector error
uniformly on their ideal input subspaces, including reference
systems and all workspace. Telescoping the circuit with ideal
prefixes and implemented unitary suffixes then bounds the final
error by $O_M(N^{7/4}L^D)\tau\le\epsilon$ after increasing $C_0$.
The adjoints obey the same comparison on the corresponding ideal
images. This estimate counts leaked and uncleared workspace in the
error. It does not multiply a synthesis overhead once per recursive
level. Thus $L=O(\log((N+2)/\epsilon))$ suffices for the joint
bound.
