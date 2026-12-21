# Extracting a Young index by sorting the hidden tableau

Take a signed word representation $D$ on $N$ positions as in the
[equal-frequency reduction](uniform-words.md). Fix the real Young
basis, writing $|T,z\rangle$ for a vector inside the word space.
$T$ includes its shape. The multiplicity vector $z$ can be unknown,
complex and entangled with a reference. We seek the isometry
$$
   |T,z\rangle\longmapsto |T\rangle |R_{\mathrm{sh}(T)},z\rangle,       \tag{1}
$$
where $R_\lambda$ is row reading. The second register is still a
physical word. Its convention stays internal to the algorithm.

Merely obtaining $T$ can leave a different residual state for
every $T$ in the same copy. Here is a cleanup using an instrument
which may do exactly that. Assume a unitary $M$ with clean input work,
$$
                 M|T,z\rangle|0\rangle=|T\rangle|r_{T,z}\rangle ,
$$
and access to its adjoint. No relation between the output conventions
on different tableaux is assumed. A basis XOR followed by reversing
$M$ gives nondestructive label copying in two calls. This works
even if $M$ destroys the original word.

**Result in the readout model.** Equation (1) costs
$\widetilde O(\sqrt N)$ calls to $M$ or its adjoint and
$\widetilde O(N^{3/2})$ other bounded-arity gates. The number
of parallel exchange rounds is optimal up to logarithms for
the direct overlap method of §4 on a square. This is a
conditional result. Calling even a linear-cost readout separately
in every round would still leave the three-halves budget.

The more useful feature is the **number** of corrections across all
rounds, only $O(N\log^2(2N))$. Each needs two scalar content tests,
independent of the multiplicity convention. Section 5 puts the tests
on the original word wires and reduces all their routing to **one**
physical permutation. A [two-phase correction](cut-phase-pair.md)
replaces the walk below if the angles are computed jointly.
A [short exchange schedule](content-pulses.md)
implements the ordered tests with simultaneous Hamiltonian access.
Their collective bounded-arity compilation remains open.

## 1. A positive block overlap with no multiplicity alignment

In the order of labels of $T$ consider two consecutive lists of
cells $A,B$ of lengths $s,t$. Require every cell of $A$ to be
strictly southwest of every cell of $B$. Write
$$
       \Delta=\min_{y\in B} c(y)-\max_{x\in A}c(x),
             \qquad c(i,j)=j-i .
$$
All cross pairs are incomparable. Let $g$ take $AB$ stably to
$BA$ and let $T'$ have exactly that new order. Put $G=D(g)$.
For the moment hold fixed the boundaries of the full interval
and every entry outside it. The group on the interval preserves
this sector. In particular its cell set is fixed.

Let $P$ test that the sum of the contents in the **first $s$**
places of the interval is $\sum_{x\in A}c(x)$. Let $Q$ test the
corresponding sum for $B$ in the **first $t$** places. The first
target is minimal, the second maximal. A wrong set changes the
sum by at least $\Delta$. Thus these are membership tests for
the two ordered splits with completely arbitrary internal orders.
No member of a repeated copy needs to be identified.

In this sector
$$
        QGP=a J,\quad
        a=\prod_{x\in A,y\in B}
                 \sqrt{1-(c(x)-c(y))^{-2}},                         \tag{2}
$$
where $J$ moves the two ordered lists without changing either
internal order on $P$, and vanishes on its complement. In fact
realize $g$ by $st$ adjacent crossings. To get from $AB$ to $BA$
requires increasing the number of reversed cross pairs by $st$.
Every generator changes that number by at most one. Only the term
swapping the actual cells at every crossing can survive $Q$.
Its coefficient in the Young convention is the positive product
in (2), independent of both orders. This also proves
$JJ^\dagger=Q$. If $\Delta\ge s+t$, then
$$
       a^2\ge 1-st/\Delta^2\ge 3/4 .                             \tag{3}
$$
The circuit never evaluates this product.

## 2. A reflection removes the small leakage

Put $P'=G^\dagger QG$ and $H=P+P'-I$. For any unit vector $u$
in $P$, set $v=G^\dagger Ju$. Then $P'u=av$ and $Pv=au$,
so $Hu=av$, $Hv=au$. Consequently
$$
                    G\,\operatorname{sgn}(H)u=Ju .                 \tag{4}
$$
In particular the sign is **positive**, with no local phase
depending on the unknown copy or even the path. The needed
eigenvalues on the span of $u,v$ are contained in
$\{a,-a\}$. A one-dimensional span works as well.

Here is a direct finite implementation. On an extra bit define
$S$ to select $2P-I$ or $2P'-I$ and $W=(X\otimes I)S$ with
$X$ the bit flip. Initialize the selector in $|+\rangle$. Then
$$
           (W+W^\dagger)/2=X\otimes H .
$$
The real part acts as $H$ on this selector state. Its sign
returns the selector to $|+\rangle$, even though an individual
walk step can entangle it with the word.
Each eigenphase $\phi$ of $W$ on the needed subspace has
$|\cos\phi|\ge\sqrt{3}/2$. Perform $O(\log(1/\eta))$
coherent Hadamard tests with independent ancillas on this same
unitary. On an eigenvector the probability of zero is
$(1+\cos\phi)/2$. Give the majority-one event a minus sign and
uncompute. A binomial tail bound gives clean vector error
$\le\eta$ uniformly on the required spectral subspace, because
the wrong phase contributes at most twice the square root of
the tail probability. The extra bit returns to its initial state
in the ideal operation. No phase estimation at a small angle,
postselection or overlap-dependent circuit is needed in (4).

For disjoint intervals the fixed boundaries give independent
spaces of internal orders. All such $P,P'$ and their selected
walks commute across intervals. Each call to all the $P$ phases
uses one label computation, parallel segmented sums and the
inverse. For all the $P'$ phases first permute every interval
by $g$, test its $Q$ with the appropriate controls and undo
the permutation. This remains valid for a superposition of the
extra bits. The entire layer uses logarithmically many readout
calls. The signed physical permutation of any number of positions
costs $\widetilde O(N)$ by sorting the labels and computing the
parity of the induced order change on each negative name.

## 3. Sorting every standard tableau

After making a nondestructive copy of $T$, compute the controls
below from that copy. The word will pass through the corresponding
standard orders by (4). Sort by row using balanced merge sort
on **position** intervals. After the children have been sorted,
merge their row-sorted lists by binary subdivision of the range
of row numbers. At a row split $r$, the current interval reads
$$
        L_{\le r}\quad L_{>r}\quad R_{\le r}\quad R_{>r}.
$$
Exchange only $A=L_{>r}$ and $B=R_{\le r}$, then recurse
independently on the two resulting row ranges. Skip empty
exchanges. The sorts are stable, hence the final order is row
reading. Each crossing pair was lower and earlier on entry.
Since the current order is standard the earlier cell must be
farther left. Every intermediate order remains standard.

### Cutting one exchange into chunks

Set $c_0$ to the largest column of $A$. Every column of $B$
is strictly greater. Attach distances
$$
       d_A(i,j)=i-r+c_0-j,\qquad d_B(i,j)=r-i+j-c_0 .
$$
They are positive and the gap of a cross pair is the sum of
its two distances. On each list independently, bisect by length
until every chunk has length at most its minimum distance.
Then **every pair of chunks** meets (3). If the lists have
$h,k$ chunks, cross chunk $i$ of the first with chunk $j$ of
the second in round $h-i+j$ (one-based). They are adjacent in
that round and different crossings in the round are disjoint.
The prefix before the crossing consists of the preceding chunks
on both axes and the unchanged earlier entries.

Here $h,k=O(\sqrt b)$ for $b=|A|+|B|$, even for a very
long thin shape. At a bisection depth with maximum interval
length $L\ge2$, each rejected interval contains a cell of
distance less than $L$. There are at most $L$ rows containing
such cells. Within each row they form a contiguous run of
length at most $L$ because the lists were already row sorted.
At that depth all interval lengths before pruning are at least
$L/2$, so each such run meets at most four intervals. The number
of rejected intervals is $O(\min(L,b/L))$. Summing geometrically
above and below $\sqrt b$ bounds the total internal nodes and
thus the leaves. In particular one exchange needs $O(b)$
chunk crossings and $O(\sqrt b)$ rounds.

### Accounting for controls

At each pair of position depth and row depth the exchanges are
disjoint and their total length is at most $N$. Thus there are
$O(N\log^2(2N))$ chunk crossings and at most
$O(\sqrt N\log^2(2N))$ parallel rounds. To stay uniform,
process each depth pair on public arrays of $N$ cells. A
sort by parent interval, row range, child and cell order produces
the two lists. Segmented reductions give the corner, and minima
on the unpruned bisection levels give all final chunks by
prefix scans. The $hk$ tasks of each exchange are enumerated
using a scan of the products and integer division. Their
endpoints and content sums follow by sorted joins to the chunk
lists. The total schedule generation and its reversal cost
$\widetilde O(N)$ gates, without a scan per crossing. Empty
tasks can be padded with identity.

Using $M$ directly still requires the full-length permutation
and test circuits once per parallel round. Scratch for a round
is reusable. All moves and the final row order depend only on
the available copy of $T$. Reversing control generation leaves
(1). On the ideal corrected input to each move, the word has
the specified tableau and the multiplicity never changes.
Divide error by a sufficiently large polynomial in $N$ and the
number of tests, and telescope using ideal inputs and physical
unitary suffixes. This includes errors from both directions of
the readout on their respective ideal images. All tildes hide
powers of $\log((N+2)/\epsilon)$ for clean error $\epsilon$.

## 4. Why a larger directly projected block cannot remove the rounds

Take a $d$-square, $N=d^2$, and allow arbitrary stable relabelings
between standard orders on disjoint consecutive intervals in one
round. Require each relabeling's **direct** overlap with its
target order to be at least $e^{-w}$. By the same all-swap proof
as (2), or [the triangular coefficient](../reductions/endpoint-gauge.md#4-a-direct-signed-orbit-factorization-and-its-normalization),
an interval reversing $I$ pairs has overlap at most
$e^{-I/(8N)}$, since every gap is below $2d$. For an interval
of length $b$ this implies
$$
             I\le\min(b^2,8Nw)\le b\sqrt{8Nw}.
$$
A round can thus reverse at most $N\sqrt{8Nw}$ pairs.
Column to row reading reverses $\binom d2^2$ pairs. Even with
nonmonotone intermediate orders this needs
$\Omega(\sqrt{N/w})$ rounds. For any fixed target order at
least one of row and column reading has at least half that
distance. The bound covers this direct projection strategy,
including inverse-polynomial overlaps. It gives no general
gate bound for extracting a tableau.

## 5. Postponing the physical permutations

For a set $Y$ of original word positions define
$$
               C_Y=\sum_{i<j\in Y} D((ij)).
$$
A transposition here is the **signed group action**, including
equal negative letters crossed on the way. The joint eigenvalues
of $C_{[j]}-C_{[j-1]}$ are the successive contents. In a current
virtual order let $X$ be the set before a crossing and let
$A,B$ now denote the original position sets of its two chunks.
The two selected projections in (4), pulled back to the original
wires, are just
$$
  P=\mathbf1[C_{X\cup A}-C_X=c(A)],\qquad
  P'=\mathbf1[C_{X\cup B}-C_X=c(B)],                             \tag{5}
$$
where $c(A),c(B)$ are the sums in the planned tableau. This is
conjugation by the permutation accumulated so far. By (4) one
can implement all the sign operations in these coordinates,
then apply **just the final permutation** taking the original
order to row reading. Undo schedule generation from $T$.
This identity does not interchange tests at different times.

Within one rectangle write $Y_{ij}$ for the fixed earlier
positions together with the first $i$ chunks of the first list
and the first $j$ chunks of the second. At crossing $(i,j)$
the two differences are exactly
$$
        C_{Y_{i,j-1}}-C_{Y_{i-1,j-1}},\qquad
        C_{Y_{i-1,j}}-C_{Y_{i-1,j-1}} .
$$
There is no matrix of copy indices in this description. In
particular the list of gates *around* the scalar tests has
quasilinear size. A fresh full-word circuit for every individual
test, or even every parallel round, loses this advantage.

[Small checks](../../../tests/test_tableau_reset.py) verify the
schedules for every standard tableau through nine cells, the
block overlaps and two projectors with nontrivial internal
orders, and the entire reset on physical signed words with
complex copy gauges. The regular-module checks include a full
two-index decode through five letters. The [reference](../../../experiments/tableau_reset.py)
uses dense matrices for the spectral operations. These checks
do not implement them efficiently.
