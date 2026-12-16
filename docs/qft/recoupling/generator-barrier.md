# Can simultaneous content measurements give a quasilinear QFT?

15 December 2026. **A query lower bound for a restricted approach.**
A circuit may choose the next letter coherently, act on either side,
keep all workspace between queries and mix spectral queries with the
actual adjacent transpositions. For clean Young-tableau readout, the
following worst-case costs hold on infinite families of fixed shapes.

| Operations on the representation in one query | Lower bound |
| --- | --- |
| Adjacent transpositions alone | $\Omega(n^2)$ |
| Adjacent transpositions and ordinary normalized JM signals | $\Omega(n^{3/2})$ |
| Adjacent transpositions and stronger JM phases normalized at the width of a square | $\Omega(n^{4/3})$ |
| Indexed JM signals alone, at scales $B$ | $\Omega(n B)$ for the signals in §4 |

The second line even allows phases of shorter consecutive star sums
at their own natural scales. The third line does **not** include those
extra short-interval phases. Section 3 uses a different witness for the
stronger normalization of the full JM elements.

These are **not lower bounds on unrestricted QFT circuits**. Accessing
the representation register as data, changing its encoding, applying
general group permutations at unit cost or using the
[crossed recoupling network](recoupling-tree.md) falls outside this
model. The argument concerns the very first task of coherently reading
one complete Young index, before cleaning the remaining representation
state. It is independent of how many adjacent swaps are needed to move
a permutation far in the regular basis.

## 1. Query model and progress estimate

Fix a real Young orthogonal module $[\lambda]$. In the regular
representation one may take one such factor and include the other
factor with the workspace. All inter-query operations are arbitrary
unitaries on the workspace and act trivially on the chosen factor.
Queries are coherent direct sums on a workspace selector of the listed
operations, their inverses and identity. Thus a single query can address
all indices in superposition. A product of queries on several indices is
charged for its constituent operations. There is no charge for computing
the selector. We use
$$
 s_i=(i\ i+1),\quad J_i=\sum_{j<i}(ij),\quad
 S_i=\sum_{j\ne i}(ij).
$$
All permutations denote their matrices. In a Young tableau $T$, $J_i$
has eigenvalue $c_i(T)$, the column minus the row of box $i$.
For $z=c_{i+1}(T)-c_i(T)$, the adjacent generator has coefficient
$1/z$ on $T$ and $\sqrt{1-1/z^2}$ on the swapped tableau. When the
swap is forbidden, $|z|=1$ and the second coefficient vanishes.

The ordinary signals are bounded-time phases $\exp(itJ_i/(i-1))$,
$|t|\le1$, and the canonical signal reflections
$$
 \begin{pmatrix}L&\sqrt{I-L^2}\\ \sqrt{I-L^2}&-L\end{pmatrix},
 \qquad L=J_i/(i-1).
$$
Set $L=0$ at $i=1$. The bound also allows denominators larger than
$i-1$. It does not apply to an arbitrary dilation that leaks additional
information through its other blocks. For the second line of the table
one can also use $\exp(it\sum_{j=u}^{i-1}(ij)/(i-u))$ with $u<i$.

For a Hermitian witness $A$ on the chosen factor, write $D(A)$ for its
diagonal in the Young basis. Suppose $\|[A,Q]\|\le\eta$ for every query
including its workspace. The same estimate holds for their coherent
direct sums. After $q$ queries the Heisenberg change of $A\otimes I$
has norm at most $q\eta$ by telescoping. Compress to the initialized
workspace. Ideal coherent copying $|T\rangle\mapsto|T\rangle|T\rangle$
turns that compression into $D(A)$. Clean operator error $\epsilon$
therefore implies
$$
       q\eta\ \ge\ \|A-D(A)\|-2\epsilon\|A\|.                 \tag{1}
$$
The same order holds if the residual states depend arbitrarily on $T$
while a separate output register contains the correct label coherently.
Indeed compute the label, apply any diagonal sign $Z$ there and uncompute.
This implements $Z$ on the factor with clean error at most $2\epsilon$.
Averaging $Z A Z$ over all diagonal signs gives $D(A)$, so some sign
has $\|[A,Z]\|\ge\|A-D(A)\|$. This version spends $2q$ queries and
loses at most $4\epsilon\|A\|$. In all applications $\epsilon\le 10^{-3}$
suffices. Merely identifying individual basis states with bounded
probability is a different error condition.

## 2. A smooth sum of full stars

Let $s\ge1$, $H=8s$, and take the self-transpose shapes
$$
 \lambda=((H+s)^s,s^H),\qquad \mu=(H^s,s^{H-s}),\qquad
 n=17s^2,\quad m=|\mu|=15s^2.
$$
The two terminal contents of $\lambda$ are $\pm H$. Each $X_i=S_i/H$
is conjugate to $J_n/H$ and has norm one. Let $w=\lceil s^2/128\rceil$,
$a_i=\min(1,\max(0,(i-m)/w))$ and
$$
                    A=\sum_i a_i X_i,\qquad \|A\|\le2s^2.
$$
We first bound every query commutator on the **whole** module.
Covariance of the stars gives
$$
 [A,(ij)]=(a_i-a_j)[X_i,(ij)].                               \tag{2}
$$
For an adjacent generator this has norm at most $2/w$.
For any interval $u\le j<i$, sum (2). The weighted star
$\sum_{j=u}^{i-1}(a_i-a_j)(ij)$ is a nonnegative combination of partial
stars $\sum_{j=u}^v(ij)$ whose coefficients sum to $a_i-a_u$. Each
partial star is conjugate to a JM element on at most $n$ letters and has
norm at most $9s$ by the content bound for subshapes of $\lambda$. Thus
$$
 \left\|\left[A,\frac1{i-u}\sum_{j=u}^{i-1}(ij)\right]\right\|
 \le 18s\frac{a_i-a_u}{i-u}\le 18s/w.
$$
Bounded-time phases obey the same estimate by integrating the commutator.
For the full normalized signal $L$ the commutator vanishes for $i\le m$.
Otherwise $\|L\|\le9s/(15s^2)\le3/5$. For $Y=\sqrt{I-L^2}$,
$Y[A,Y]+[A,Y]Y=-[A,L^2]$. Inverting this equation by integrating
$e^{-tY}(-[A,L^2])e^{-tY}$ from zero to infinity gives
$\|[A,Y]\|\le\|L\|\,\|[A,L]\|/\sqrt{1-\|L\|^2}$. Hence the canonical
signal reflection also has commutator $O(1/s)$.

### Why the witness is far from diagonal

Temporarily replace the ramp by $A_0=\sum_{i>m}X_i$ and fix any Young
prefix ending at $\mu$. The skew tail is two incomparable $s\times s$
squares, one northeast and one southwest. On this subspace
$$
 H A_0=C_{[n]}-C_{[m]}+C_{\{m+1,\ldots,n\}}=C_{\{m+1,\ldots,n\}},
$$
where $C_I$ sums all transpositions in $I$. The first two central
characters are zero because both shapes are self-transpose. The skew
module contains $[(2s)^s]$. Indeed the skew Schur function factors
as $s_{(s^s)}^2$, and the rowwise sum is its highest-weight constituent
with multiplicity one. Its sum of contents is $s^3$. Thus the compressed
$A_0$ has norm at least $s^3/H=s^2/8$.

For its diagonal entries, move a particular tail label $i$ to $n$ by
$s_i,s_{i+1},\ldots,s_{n-1}$, and read the terminal content divided by
$H$. This conjugates $J_n/H$ to $X_i$. For a basis input the terminal
expectation is given exactly by the chain of **squared** Young entries.
At each nontrivial choice the two outcomes have different boxes at the
current position, which no later step revisits. Consequently distinct
histories cannot interfere in the final diagonal expectation.

Track the square of the box at the currently moving position. Its square
can change only when the next box belongs to the other square and the
adjacent step takes its diagonal coefficient. The content gap is at
least $2(H-s+1)>14s$. The squared coefficient is at most $1/(14s)^2$.
There are at most $2s^2$ steps, so the terminal sign differs from the
initial square's sign with probability at most $1/98$. Its expectation
is within $1/49$ of that sign. There are equally many boxes of the two
signs, so every diagonal entry of $A_0$ in this prefix has absolute
value at most $2s^2/49$.

Finally $\|A-A_0\|\le w-1<s^2/128$. Diagonal compression is contractive,
so on the full module
$$
 \|A-D(A)\|\ge s^2(1/8-2/49-2/128)> s^2/16.                \tag{3}
$$
Only this lower estimate needs a particular prefix. Intermediate query
states may leave it. Equations (1)–(3) give $\Omega(s^4)=\Omega(n^2)$
for adjacent queries and $\Omega(s^3)=\Omega(n^{3/2})$ with the extra
ordinary signals. The latter signals already contain distant moves.

## 3. Even a signal at the square's actual width

Take $L=64k^3$, $n=L^2$, $\lambda=(L^L)$ and $d=k^2$, with $k$ a
positive integer. Here a query may be any adjacent transposition or a
phase $\exp(itJ_i/L)$ with $|t|\le1$. More generally, allow a workspace
unitary depending on $i$ and $c_i$ whose operator norm change is
$O(1/L)$ for content changes of two. This includes phases at scale $L$
and canonical reflections with denominator $2L$. For the usual
$i-1$ signals one can select the pairs below only on layers at or after
the central anti-diagonal and impose an additional cutoff on the two
labels, as described at the end of this section.

Fix disjoint pairs of adjacent boxes along anti-diagonals, so their
contents differ by two. A pair $p$ has a joint neighborhood consisting
of all boxes at Manhattan distance at most $2k$ from either member.
Let $g_p(T)$ be the smallest absolute label difference between one member
and any **other** box of this neighborhood, including the other member.
Define
$$
 w_p(T)=\min(1,\max(0,g_p(T)/d-1)),\qquad
 A|T\rangle=\sum_{p:\,T^p\ \mathrm{standard}}w_p(T)|T^p\rangle,
$$
where $T^p$ exchanges the labels of the fixed boxes. Each weight is
invariant under its own exchange. Thus $A$ is self-adjoint with zero
diagonal and norm at most the number of pairs. For a fixed spectral
query only the pair containing label $i$ can contribute to the
commutator, giving norm $O(1/L)$ by the weighted partial permutation.

### Adjacent queries change little

We bound the absolute column sums of $[A,s_i]$. This also bounds its
operator norm because the commutator is skew-adjoint. Let $x,y$ carry
$i,i+1$ in $T$, and write $U$ for the tableau obtained by exchanging
those labels when legal. Each $w_p$ changes by at most $1/d$ between
$T$ and $U$, since every gap changes by at most one.

* For pairs disjoint from $x,y$, the diagonal Young coefficients cancel.
  The exchanged output tableaux occur on both sides or neither. Indeed
  the positions of $i,i+1$ remain $x,y$ after the pair exchange, and
  legality of their adjacent swap depends only on those positions.
  The remaining coefficient is bounded by $|w_p(T)-w_p(U)|$.
* Only constantly many of these weights can change. For a changed
  weight choose the endpoint $T$ or $U$ where it is positive. A pair
  member has label within $2d+2$ of $i$ and is within grid distance
  $2k+2$ of $x$ or $y$. This follows from a gap attaining the smaller
  minimum, since a changed gap must involve $x$ or $y$. For each
  endpoint and center, divide this box in row, column and label space
  into bins of side lengths $k,k,d$. There are $O(1)$ bins. Two positive
  pairs cannot have such members in the same bin. Their grid distance
  would be at most $2k$ and their label gap at most $d$.
* At most two pairs meet $x,y$. A pair containing both has zero weight.
  If one member is hit and either endpoint has positive weight, the
  other queried box is outside the joint neighborhood. Otherwise the
  gap would be one. When either pair exchange is legal, the altered
  positions are still far, so consecutive labels there are incomparable
  and can be swapped. This gives legality at both endpoints. In an
  invalid adjacent step of the original tableau the boxes are immediate
  neighbors, which forces zero weight for every hit pair. In the valid
  case, the two axial distances before and after a legal pair exchange
  have magnitudes greater than $2k$ and differ by at most two. Indeed
  Manhattan distance equals absolute content difference for incomparable
  boxes. Both $1/z$ and $\sqrt{1-1/z^2}$ therefore vary by $O(1/k^2)$.
  Combining this with the weight change costs $O(1/k^2+1/d)$.

This proves $\|[A,s_i]\|=O(1/k^2)$ on **all** tableaux.

### A large simultaneous eigenvalue

Use zero-based row and column coordinates. Fill layers $r+c=h$ in
increasing order. Within each layer sort rows by $(r\bmod 8k,r)$.
In every layer of length at least $L/2$, pair consecutive rows $r,r+1$
within that layer when $r$ is even and $2k\le r\bmod 8k<6k$. This
selects $\Theta(n)$ disjoint pairs. All subsets can be exchanged since
boxes in one layer are incomparable.

Each residue class in a selected layer has at least $4k^2$ boxes. The
selected labels have at least $2d$ positions to both layer ends.
Within a layer, any neighborhood comparison after arbitrary exchanges
uses distinct source rows at distance at most $k+3<8k$. They therefore
lie in distinct residue classes. Within their classes the ranks differ
by at most one, since the rows in a layer form an interval. Their label
gap is at least $4k^2-1\ge2d$. Thus every weight is one everywhere on
this cube. Its uniform superposition has eigenvalue equal to the number
of pairs. Applying (1) yields $\Omega(nk^2)=\Omega(n^{4/3})$.

To include the ordinary signals as well, keep just layers with
$h\ge L-1$ and multiply each weight by a common ramp evaluated at the
smaller of its two labels. Take the ramp zero through $n/4$, one above
$n/3$, and linear in between. All selected labels on the cube exceed
$n/3$. The multiplier changes by $O(1/n)$ for hit pairs only. At any
nonzero weight the affected full JM signal has $i>n/4$, where the
ordinary reflection is uniformly Lipschitz in $c_i/i$. This proves the
same bound for the combined set of queries.

## 4. Filters alone

There is a shorter argument when inter-query operations never mix Young
states and the only queries are indexed functions of a single JM
element. The workspace-only rule of §1 still applies. Begin with a
$b\times b$ square for even $b$ and complete the
shape $((2b)^b)$ by extending two consecutive rows at a time. Append the
first upper box, then $b-1$ pairs consisting of the next upper box and
the current lower box, then the last lower box. Every pair admits both
orders. All choices are independent, at indices above $n/2$, and each
pair has content gap two. Here $n=2b^2$.

Use the unweighted sum of flips on this cube, extended by zero outside
it. Its norm is $b(b-1)/2$ and its diagonal vanishes. If a query selects
one index and its workspace unitary changes by at most $C/B$ on the
two contents, the commutator has norm at most $C/B$. Only one flip
changes the selected signal. Equation (1) gives $\Omega(nB)$ queries.
This includes the ordinary normalized phases and reflections at $B=n$
for large $b$, and phases at $B=\Theta(\sqrt n)$ if the normalization is
tightened on the balanced sector. Access to a simultaneous product of
all $n$ phases for the price of one would change the model.

The [numerical reference](../../../experiments/generator_barrier.py) and
[tests](../../../tests/test_generator_barrier.py) compare the two-square witness
with independent skew class sums, verify the diagonal propagation and
commutator formulas, and check the cube constructions. They test the
representation identities, not an unrestricted circuit lower bound.

## 5. Where the obstruction enters the signed word reduction

The hard copies above occur even in a **single fixed histogram** of
the [balanced word problem](../growth/hook-recursion.md#5-an-equivalence-for-the-unrestricted-young-transform).
Use all positive letters and choose one symbol per row, with
multiplicities equal to the row lengths of the hard straight shape.
The row-reading seed is invariant under this subgroup, so the word
space contains the whole position representation $[\lambda]$ by
the isometry of §2 of that note. For the two-corner shape there are
$9s$ symbols and the maximum multiplicity is $9s$ at $n=17s^2$.
For the square in §3 every multiplicity and the alphabet size equal
$\sqrt n$. Neither hard copy needs a sum over histograms, negative
letters or excess alphabet capacity.

Applying the word transform on this copy explicitly gives the full
position tableau, with the fixed first index. Thus the query bounds
already apply to proposed solvers for this primitive which use only
the indicated position-action queries and workspace operations.
They leave open methods that use the actual letters, including
changing the word encoding or coherently permuting whole blocks.
