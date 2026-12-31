# Separating the partial matching transform from the permutation transform

Let $m\ge k\ge1$. In the [ordinary-trivial sector](mark-current.md#6-the-trivial-ordinary-sector)
of the two-index transform on $S_{m+k}$, retain just the marked-to-marked
edges. A basis state $x$ is a partial matching between two copies of $[k]$.
It represents the uniform unit vector on an orbit of size
$m!(m)_{k-|x|}$, where $(m)_s=m(m-1)\cdots(m-s+1)$.

There are two natural ways to assign a rank to this space.

* On the input, $r=|x|$ counts actual edges. Write $A,B$ for their
  target and source sets. In their increasing orders, the edges encode
  a permutation $g\in S_r$.
* On the output, $r=m+k-\lambda_1$ counts boxes below the first row.
  The two tableaux start with $m$ first-row boxes. Each has $r$ more
  letters in lower rows at positions specified by a size-$r$ mask.
  The remaining first-row boxes have no column comparisons with the
  lower boxes, since $m\ge k$. Thus the two masks are arbitrary. The
  lower tableaux are ordinary standard tableaux of a common shape
  $\alpha\vdash r$.

Call the restricted Fourier transform $T_{m,k}$. Put
$D_k=\bigoplus_{r,A,B}F_r$, with $F_0=1$, interpreting the masks as
above. Define the following unitary on partial matchings.
$$
 W_{m,k}=T_{m,k}^\dagger D_k,\qquad
 T_{m,k}=D_k W_{m,k}^\dagger.                                    \tag{1}
$$
It converts spectral rank into physical edges, with the permutation
inside each mask still in the group basis.

**Results.** The entire restriction of $W$ to complete input matchings
has a clean $\widetilde O(k)$ circuit at $m\ge4k$ by the method here.
A [dyadic scale test](merge-limit.md#3-a-balanced-physical-circuit-with-one-sign-spectator)
extends this to the entire range $m\ge k$. This also
implements a reflection about $\lambda_1=m$ on arbitrary physical
matchings. For $m\ge64k^3$ the **whole** $W$ has a proposed clean
$\widetilde O(k)$ circuit. Here $m$ enters only through arithmetic using
$O(\log(m+1))$ input bits. No register of $m$ ordinary letters is needed.
There is a matching scale obstruction for an absolute-value estimate
in this construction. Both results leave $F_k$ in (1). In particular a
cheap way to separate all ranks at large $m$ gives no improvement in
the exponent of the unrestricted QFT.

At the opposite endpoint $m=0$, [§6](#6-zero-ordinary-letters-and-an-exact-first-row-recursion)
gives an **exact first-row recursion**. The adjoint removes the first
row and returns the permutation basis on the remaining letters. No
size-$k$ transform occurs on the right of that recursion. Pricing the
signed removal and batching many rows are open.

## 1. The highest rank is a joint kernel

For a function $\psi$ on complete matchings define
$$
 (E_{m,k}\psi)(y)=\frac{(-1)^s}{\sqrt{(m)_s}}
          \sum_{g\supseteq y}\psi(g),\qquad s=k-|y|.             \tag{2}
$$
Its image is exactly the spectral rank $k$ subspace. To see this,
on the source side average over $S_{m+1}$ on the ordinary letters
and any one mark $i$. In the sector $\lambda_1=m$ every such average
vanishes by ordinary branching. Conversely the joint kernel is
determined by its values on complete matchings. Write $f(y)$ for
the amplitude **per permutation** in the orbit. If $i$ is missing,
the average-zero equation at the assignment of all other marked
sources reads
$$
      (m-s+1)f(y)+\sum_{j\text{ free target}} f(y+(j,i))=0 .
$$
Indeed $s-1$ ordinary outputs are in use. Induction on $s$ gives (2)
after restoring the orbit factors. The kernel has dimension at most
$k!$, attained by the spectral rank $k$ subspace. The target-side
averages therefore vanish too.

Write $C=E^\dagger E$. For $S\subseteq[k]$ let $P_S$ average right
multiplication over permutations supported on $S$. Directly pairing
the completions in (2) gives
$$
 C=I+\sum_{s=1}^k \frac{(k)_s}{(m)_s}\,
              \mathbb E_{|S|=s} P_S .                            \tag{3}
$$
This is central on $S_k$. The normalized extension has the **positive**
Young orientation,
$$
                 W_{m,k}\big|_{r=k}=E C^{-1/2}.                 \tag{4}
$$
Indeed the complete-to-complete block of $T^\dagger D$ is positive.
At shape $\alpha$ it is $\sqrt{p_\alpha}I$ in $F_k$ coordinates,
with $p_\alpha=m!k!d_{(m,\alpha)}/((m+k)!d_\alpha)$ by the
[ordinary-row normalization](mark-current.md#6-the-trivial-ordinary-sector).
The top block of $E$ is the identity. Uniqueness of the positive
inverse square root now gives (4), and $C$ has eigenvalues
$1/p_\alpha$.

**Circuit.** At $m\ge4k$ put $b_s=(k)_s/(m)_s\le4^{-s}$.
To block encode $E$, choose $s$ with amplitudes proportional to
$\sqrt{b_s}$, choose a uniform $s$-subset of sources, and remove
their edges. Keep the permutation of the removed sources to the
removed targets in sorted coordinates. Project it onto the uniform
permutation by inverse preparation. The missing sets and $s$ are
recoverable from the result. The amplitude on each allowed pair,
including the sign, is
$$
 \frac{(-1)^s\sqrt{b_s}}{\sqrt{\binom{k}s\,s!\,\sum_j b_j}}
       =\frac{(-1)^s}{\sqrt{(m)_s\sum_j b_j}} .
$$
For $C^{-1/2}$ expand $(I+(C-I))^{-1/2}$ by the binomial series.
Equation (3) realizes $C-I$ as a sum of permutations with total
coefficient at most $1/3$. The series has constant absolute sum and
geometric tail. It needs $O(\log(1/\delta))$ factors at error
$\delta$. Uniform subsets and permutations can be made by sorted
routing of uniform permutations, clearing the within-set orderings.
All operations, including inverses, cost $\widetilde O(k)$ gates.
One may truncate the $s$ sums at logarithmic size, using the squared
tail estimate for (2). A constant-normalization block of an isometry
can be made clean as explained in §4. Applied to the full space,
conjugating the complete-input reflection by this implementation
reflects about the spectral top subspace, including initialized work.

A useful check on the scope is the marked Jucys–Murphy action.
The ordinary contribution at mark $i$ is $(m+1)P_i-I$, with $P_i$
the $S_{m+1}$ average above. On (4) it reduces to $-I$.
The remaining terms are precisely the $S_k$ Jucys–Murphy actions
on $\psi$, by equivariance. This proves directly why the kernel
still contains the full Fourier problem.

## 2. Lifting every rank before the tableau correction

Take a column $x=(r,A,B,g)$ and let $h=k-r$. Treat the extra $h$
letters on each side as ordinary, so there are $M=m+h$ ordinary
letters. Apply (2) with $(M,r)$, then express the result in the
finer orbits with only $m$ ordinary letters. For a row $y$ put
$q=|y|$, $z=y\cap(A\times B)$ and $d=r-|z|$. This gives the matrix
$$
 L_{y,x}= [z\subseteq x]\,
   \sqrt{\frac{(m)_{k-q}}{(m+h)_h}}\,
       \frac{(-1)^d}{(m+h)_d}.                                  \tag{5}
$$
The ratio of orbit sizes under refinement is
$m!(m)_{k-q}/(M!(M)_d)$. Its square root times (2) proves (5).
Within each fixed pair of masks the Gram matrix is $C_{M,r}$.
Use $C_*$ for the block diagonal of these Gram matrices.

Geometrically $L C_*^{-1/2}$ first makes $h$ first-row steps followed
by $r$ lower steps. It then **acts** on the two sets of letters by
stable shuffles placing the lower steps at $A,B$. A group action
at a crossing between rows has a diagonal component. Consequently
these columns need a correction to place the steps at exactly the
specified positions in the orthonormal Young basis.

## 3. Correcting the two shuffles without a transform on the edges

On either side move each lower letter in turn to its destination
$u$ in increasing order. It crosses the holes destined for $v>u$
in decreasing order of $v$. Use a common order of all triples
$(\text{side},u,v)$, first one side, then the other. A triple
is active when $u$ is occupied and $v$ a hole on that input side.
At that crossing let $j$ be the ordinal of $u$ in the occupied list
and $t$ the ordinal of $v$ in the hole list, both starting at one.
On $S_r$ let $J_j$ be the sum of transpositions of $j$ with earlier
ordinals acting on that side. Define commuting functions on each
input mask block by
$$
 Z_e=(m+t-J_j)^{-1}\quad\text{at active } e,\qquad
 Z_e=0\quad\text{otherwise},\qquad
 B_*=\prod_e (I-Z_e^2)^{-1/2}.
$$
Let $R_e$ exchange the **final physical** positions $u,v$ on the
indicated side. For a subset $K$ let $R_K$ apply these exchanges in
the common chronological order. Then the exact formula is
$$
 W=\sum_K R_K\, L\, C_*^{-1/2} B_* \prod_{e\in K} Z_e .         \tag{6}
$$
In particular the input masks need never be erased by guessing them
from the final output.

To prove (6), fix lower Young indices temporarily. At a crossing
the first-row box has content $m+t-1$ and the lower box has content
$c_j-1$. The real adjacent generator $s$ has diagonal
$-1/(m+t-c_j)$ and positive off-diagonal
$\sqrt{1-1/(m+t-c_j)^2}$. The desired pure exchange therefore acts
on this path as $(s+Z_e)/\sqrt{1-Z_e^2}$ with $Z_e$ evaluated on
the fixed lower index. This identity holds at every step on the
intended pure path. Expand the resulting product, choosing $Z_e$
instead of $s$ at each skipped crossing $e\in K$. A skipped crossing
is an extra transposition conjugated through the remaining **full**
shuffle. Its two labels land at $u,v$, giving $R_e$. For multiple
skips the corrections apply chronologically. This follows by moving
the extra transpositions successively through the full product,
keeping their relative order. Finally multiplication by $c_j$ in
the lower tableau basis is $J_j$ in the input permutation basis.
This last step allows (6) to be implemented without $F_r$.

## 4. Gate bound with a large implicit ordinary set

Assume $m\ge64k^3$. The following block constructions have constant
normalization. All branch tests refer to the compressed labels.

**Raw lift.** Group the entries of (5) by $d$ deletions from $x$
and $a=q-r+d$ additions, so $k-q=h+d-a$. For valid entries,
$$
 |L_{y,x}|\le (2/\sqrt m)^{a+d}.
$$
Indeed $(m)_h/(m+h)_h\le1$. An increase by $d-a$ in the numerator
length costs at most $m^{d-a}$, and shortening it costs at most
$(2/m)^{a-d}$. Also $(m+h)_d\ge(m/2)^d$.

For fixed $d,a$, give each column $k^{d+2a}$ candidate rows by
choosing deleted edge ordinals and added pairs. Give each row
$k^{a+2d}$ candidate columns in the reverse direction. Require the
chosen lists to be strictly ordered, enforce validity of both
matchings and check the exact set differences and the restriction
in (5). Each valid entry is represented once. The proposal indices
can be recovered from the two matchings. Prepare uniform proposals
from each side, sending invalid ones to orthogonal garbage flags.
Their overlap yields the allowed entries divided by the geometric
mean of the two proposal counts. A controlled amplitude on one side
inserts the signed entry divided by its displayed bound. Thus the
total normalization is at most
$$
 \sum_{d,a\ge0} (2k^{3/2}/\sqrt m)^{d+a}\le (1-1/4)^{-2}.
$$
Truncate both lists at logarithmic length for geometric tail error.

**Shuffle corrections.** Each $J_j/k$ is a block with normalization
one by choosing a uniform ordinal and rejecting those $\ge j$.
Expand $Z_e$ by the geometric series in $J_j/(m+t)$. Its absolute
normalization is at most $b=1/(m-k)$. The masks supply $j,t$ by a
scan and remain unchanged by these transpositions. To implement the
sum over $K$ choose an ordered list of $p$ triples uniformly among
all lists, rejecting repeats and wrong order. There are at most
$k^2$ possible triples, so the cost in normalization for degree $p$
is at most $(k^2b)^p$. The same list supplies $R_K$ after (5).
For $B_*$ expand the positive binomial series at each triple,
retaining only selected nonconstant factors. The absolute sum per
selected triple is at most $b^2/(1-b^2)$. Use the same ordered-list
method. Both geometric ratios are below $1/2$. These bounds hold
on the direct sum over all masks. The factors $C_*^{-1/2}$ use §1.

**Cleanup.** At block error $\delta$ all lists, series degrees and
nesting products have polylogarithmic length. A public geometric
majorant can be used for each series, inserting smaller coefficients
by amplitude rotations. Each update of a selected edge, evaluation
of a mask ordinal, and validity or inverse-proposal check costs at
most $\widetilde O(k)$ by scans or sorts. Ratios of factorials in
(5) use sums of at most $O(k)$ logarithms, with
$O(\log((m+1)(k+1)/\delta))$ guard bits up to constant factors.
No large factorial is stored. Give each primitive an inverse
polynomial share of $\delta$. The constant product of normalizations
can be padded to $1/\sin(\pi/(4j+2))$ for a fixed integer $j$.
Then $j$ rounds of amplitude amplification about clean input and
success produce the ideal isometry with positive orientation.
For approximate blocks the success component changes by $O(\delta)$
by the fixed-degree amplification polynomial. The residual work has
norm $O(\sqrt\delta)$ by unitarity. Use $\delta$ a sufficiently
small constant times the requested squared error. This applies also
to the rectangular isometry (4). All gates have bounded arity.
The resulting cost is $k\,\mathrm{polylog}((m+1)(k+1)/\epsilon)$.

## 5. Where the signs become essential

Write $|L|$ for entrywise absolute value. Take
$r=\lceil k/2\rceil$, $h=k-r$ and the uniform unit vector on
rank $r$. Retain only entries of (5) with $d=0$. In a given column
the sum of squared entries at $q=r+a$ equals $\Pr(H=a)$, where $H$
counts hits between the two sets of $h$ holes under a uniform
permutation on $m+h$ letters. This follows by orbit refinement
with all $r$ edges fixed. Every such row has $\binom{r+a}a$
predecessors with equal coefficients. Consequently
$$
 \|\,|L|\,\|^2 \ \ge\ \mathbb E\binom{r+H}H
   \ \ge\ \max\left(1+\frac{r h^2}{m+h},\;
                          2^{h^2/(m+h)}\right).                 \tag{7}
$$
Indeed $\mathbb E H=h^2/(m+h)$ and
$\binom{r+a}a\ge1+ra,2^a$ for $a\le r$ by Vandermonde's identity.
Use convexity for the exponential. Thus any method paying for the
absolute matrix needs order $k^3$ ordinary letters for constant
normalization, and pays exponentially at $m=4k$. Equation (7) is
specific to taking absolute values in the raw lift.

There is a concrete signed alternative to study. Let $U$ add any
one legal edge with coefficient one. Let $V$ move either endpoint
of any existing edge to an unoccupied **larger** position on the
same side, again with coefficient one. Put $t=m^{-1/2}$. For fixed
$k$ the expansion at infinity is
$$
 \log W=t(U-U^\dagger)+\tfrac12 t^2(V-V^\dagger)+O_k(t^3).      \tag{8}
$$
To verify it, the linear entries of (5) add or delete one edge with
opposite signs. At second order two additions and two deletions
have coefficient one, as in $(U-U^\dagger)^2/2$. Replacing an
edge has coefficient $-1$ in (5). For a replacement sharing one
endpoint the skipped crossing adds $+1$ precisely for a move to the
right. The square term contributes $-1/2$ for shared endpoints and
$-1$ for disjoint replacements. The diagonal contributions of
(5) and (3) are $-h^2/2$ and $-r/2$, where now $h=k-r$ at each rank.
They equal the square term's diagonal. The factor $B_*$ starts at
order four. Subtracting the square term gives (8).

On the uniform rank vectors $U$ has raising coefficients
$(k-r)\sqrt{r+1}$. This already has scale $k^{3/2}$. At linear
$m$ the first term of (8) therefore has norm of order $k$.
For a different target the [signed flow](merge-flow.md) now
gives a closed generator for the polar of (5), with quasilinear
physical cost for $m\ge k^2$. It permits the two marked actions
to choose the equivariant carrier embeddings. For the ordered
tableau target a remaining question is whether the **signed** transport has
a closed generator admitting long-time evolution. The expansion
alone gives no error estimate at that scale. Even a solution for
$W$ there would still need a mechanism coupling different ranks
to avoid the full $F_k$ block in (1).

## 6. Zero ordinary letters and an exact first-row recursion

There is a useful second endpoint of (6). Let $0\le m<k$, retaining
only physical rows $y$ with $k-|y|\le m$. The input of $W$ still
ranges over **all** partial matchings. Interpret $T$ as a unitary
onto valid Young labels only, and let $P$ restrict the output of
$D_k$ to those labels. Then
$$
      W=T^\dagger P D_k,\qquad WW^\dagger=I,\qquad
      W^\dagger W=Q=D_k^\dagger P^\dagger P D_k .                \tag{9}
$$
Formula (6) survives as an exact formula for this coisometry after
the following changes.

1. Keep (5) on the retained rows and use
   $C_{M,r}$ of (3) with its sum stopped at $s=\min(M,r)$,
   $M=m+h$. Every denominator in (5) is defined. In fact at most
   $M$ active sources can connect to the $M$ ordinary targets.
2. On both sides of each input mask block include the commuting
   projection
   $$
       Q=\prod_{\text{both sides},j}[J_j<M]\;
              \prod_{e\text{ active}}[m+t-J_j\ge2] .             \tag{10}
   $$
   At a failed crossing set $Z_e=0$ to avoid singular factors.
   Insert $Q$ on the input of (6). Only its range contributes.

For the first change, take the same orbit refinement as in §2.
At parameter $(M,r)$ the harmonic extension (2) is now defined on
physical orbits only, with $s\le M$. Its Gram calculation still
gives the truncated (3), hence is central and at least $I$. On lower
shapes with $\alpha_1\le M$, the straight lower-path sector exists.
Every vector in it obeys the same average-zero recurrence, so its
values are determined by (2) starting from complete matchings.
Its complete-to-complete coefficient is still $\sqrt{p_\alpha}>0$.
This proves the normalized formula on the stated shapes without
assuming harmonicity of the extension on the excluded ones.

For the second change, the largest lower content is
$\alpha_1-1$, so the first tests in (10) impose the shape condition.
A lower box in the first row of $\alpha$ at column $b$ has content
$b-1$. If it has $a$ extra first-row steps before it, its earliest
crossed hole has ordinal $a+1$. The corresponding inequality in
(10) is exactly $m+a\ge b$. If there is no such hole, the shape
condition suffices. All other lower boxes already follow a box in
this same column, have smaller content, and cross a subset of its
holes. Thus (10) is precisely standardness of both interleavings.
On its range the path proof of (6) applies at every crossing.

There is a simpler form of all the scalar tests and prefactors.
For each side and lower ordinal $j$ put $b_j=m+a_j$, where $a_j$
is the number of holes before that letter. Then
$$
 Q=\prod_{\text{both sides},j}[J_j<b_j],\qquad
 B_*^2\big|_Q=\prod_{\text{both sides},j}
 \frac{(b_j+1-J_j)(M-J_j)}{(b_j-J_j)(M+1-J_j)} .
$$
Indeed the active hole ordinals run from $a_j+1$ to $h$.
The first gives the strongest test, and the product of
$(1-(m+t-J_j)^{-2})^{-1}$ telescopes. Also
$C_*^{-1}|_Q=\prod_j(M-J_j)/(M+1-J_j)$ on **one** side, by
telescoping the hook ratio for $p_\alpha$ down each column.
Thus after the cancellations there is just one local threshold
per remaining ordinal on each side. Evaluating these functions
in the permutation basis remains an operator problem.

At $m=0$ the physical basis consists only of permutations, and $T$
is the unrestricted $F_k$. Equation (9) gives an **exact recursive
operation in the permutation basis**,
$$
              F_k=P\left(\bigoplus_{r,A,B}F_r\right)W_{0,k}^\dagger .
                                                                    \tag{11}
$$
The adjoint peels the entire first row coherently. It emits its
positions on both sides and leaves a permutation register on the
remaining $r$ letters. Every surviving branch has $r<k$ by (10).
The validity test $P$ in (11) only relabels the guaranteed valid
output. No postselection is required.

Equation (11) identifies a different circuit target from the
large-$m$ endpoint. One needs a clean implementation of the
**combined signed sum** with the constraints in (10). Efficient
separate implementations of its spectral projectors have not been
established. Also, paying for a full scan of the remaining letters
at every extracted row would be too expensive. A successful recursion
would need to batch rows or otherwise amortize those costs. The
large-$m$ bound and the fixed-$k$ series give no such estimate.

## Checks

The [dense check](../../../experiments/frame_algebraic.py) constructs
both sides of (6) independently using orbit representatives and
ordinary Young generators on one side, and the extension, mask
Gram matrices and skipped transpositions on the other. The
[tests](../../../tests/test_frame_algebraic.py) compare all columns
including both tableau signs through $k=3,m=4$ and at $k=4,m=0$, verify the top
Gram eigenvalues through $k=4$, the absolute rank gain, and the second-order
signed expansion. These are finite algebraic checks. They do not verify a
compiled circuit or the asymptotic estimates.
