# A candidate near-quadratic symmetric-group QFT by recursive time cuts

Research derivation, 14 December 2026. This is a proposed asymptotic
construction, separate from the current manuscript. It needs independent
review. The accompanying programs check components numerically. They do
not compile the construction or establish priority.

**Claim under review.** In the bounded-arity, no-QRAM model of
[the manuscript](../../../paper.tex), the construction below gives cost
$M\,\mathrm{polylog}(n/\epsilon)$ per order-$M$ induction, hence
$\widetilde O(n^2)$ elementary gates and $\widetilde O(n)$ live
qubits for the full approximate QFT. Here and below logs can use
$N=16(n+1)$, $0<\epsilon<1$, and tildes hide polynomials in
$\log(N/\epsilon)$. We target clean isometry error $O(\epsilon)$
in operator norm, rescaling the tolerance for diamond error.

The starting point is the one-box resolvent update in
[§14.1](../../../NEW_METHODS.md#141-a-one-box-change-has-an-exponentially-accurate-low-rank-correction).
The important change is **which vectors get compressed**. At a time cut
we need only certain columns of the local matrices, together with certain
coordinate vectors. Both sets have nested approximating spaces. There
is no sequence of standalone updates $A_{j+1}A_j^T$ and no need to
cancel transforms across different path slots.

**Related work.** [Rajakumar, Rathore and Zhou, arXiv:2612.17325v1](https://arxiv.org/abs/2612.17325v1)
report a $\widetilde O(n^{5/2})$ construction with near-linear qubits
using oblivious amplification to erase an ancilla. This is an important
comparison for the existing manuscript. In the construction here, the
only amplification is inside a cut, with polylogarithmic normalization
from the grouped Cauchy expansion in §5.

## 1. One induction as a product of swaps

Use the convention of [Bruinsma, Grinko and Ozols, §5 and Appendix B.2.3,
especially (147)–(148)](https://arxiv.org/html/2608.28569v2#A2.SS2.SSS3)
and [the streaming derivation](../../../subcubic-qft-theorem.tex). A tableau is
a word of signed box contents, column minus row, in order of insertion.
Equal contents are ordered northwest to southeast. For a path starting
at the empty shape, occurrence number $j$ of content $c$ is in row
$j+\max(0,-c)$. Conversely the $j$-th occurrence of row $r$ has
content $j-r$. Both conversions use stable sorting, segmented ranks and
unsorting in near-linear cost, including erasure by the inverse.

Fix the endpoint $R$ of size $M-1$ and keep it external. All times and
word offsets below are zero-based. A vertex $v=(t,w)$ has $0\le t<M$
and **a whole current tableau word** $w$ of shape $R$. Let $L_v$ be
the shape of $w[:t]$. The physical vector space at this vertex has one
coordinate for each addable content $x$ of $L_v$. Its other orthonormal
basis is given by the columns of $A_{L_v}$, indexed by a distinct star
and the removable contents $y$. Write

$$
 f_L(z)=\frac{\prod_y(z-y)}{\prod_x(z-x)},\qquad
 A_{x,*}=\alpha_x,\qquad A_{x,y}=\frac{\alpha_x\beta_y}{x-y}.
$$

Here $\alpha_x^2$ is the residue of $f_L$ at $x$ and
$\beta_y^2=-1/f'_L(y)$. These are positive and
$1/N\le\alpha_x\le1$, $1\le\beta_y\le N$ by interlacing
and column normalization (see the residue lemma in the streaming draft).
Star differs from content zero.

Initialize input $(i,P)$ at $(i-1,P)$ in the star column. This is one
controlled preparation on a superposition of vertices. For each outgoing
coordinate $|t,w,x\rangle$ do the following.

* If $x$ is absent from $w[t:]$, this is a terminal coordinate.
* Otherwise let $s-1$ be its first occurrence there. Write
  $w=a\,g\,x\,b$ with $|a|=t$, and set $w'=a\,x\,g\,b$.
  The directed edge swaps the source coordinate with the **whole unit
  vector** $|s,w'\rangle A_{L_{(s,w')}}|x\rangle$.

The moved box is already addable. No intervening box depends on it,
since the old word is valid. The new word is valid, its prefix through
the moved segment is unchanged as a shape, and the moved box is removable
there. Conversely every removable $y$ at $(s,w')$ gives exactly one
incoming edge. Move its last occurrence in $w'[:s]$ to position $s-1$,
using its old position as $t$. Removability precludes a dependent
intervening box. This proves bijectivity even for repeated contents.

For $[l,r)$ split at $m=\lfloor(l+r)/2\rfloor$. Recurse left,
swap **all** edges $l\le t<m\le s<r$, then recurse right. Singletons
do nothing. The crossing sources are distinct coordinates on the left.
The targets are orthonormal on the right, including at a shared
destination. Each edge is processed once. At any vertex all incoming
edges precede all outgoing edges, by induction on the tree. Before an
edge is processed its target component is zero. Initially only star was
present, other arrivals are orthogonal, and no outgoing swap has occurred.
Thus a literal unitary swap transmits the source and clears it. In the
final state all nonterminal coordinates vanish.

To see the Mackey recurrence directly, at a vertex keep the produced
prefix $a=w[:t]$ and the unread input suffix $w[t:]$. A column outputs
$x$. Until the next collision the intervening boxes $g$ are unchanged
detours, each of amplitude $+1$. The new produced prefix is $a x g$,
the unread suffix is $b$, and the next column is $x$. Star at $i-1$
accounts for the initially inactive steps. Induction gives exactly the
streaming amplitudes, including their signs. A terminal coordinate gives
$Q=w[:t]\,x\,w[t:]$ of shape $R+\square_x$. Conversely the endpoint
difference identifies $x$ and its last occurrence in $Q$ identifies $t$.
Deleting it recovers $w$. This is a clean reversible output conversion.
The word **changes** along edges. Freezing the original path would spoil
interference.

For example, let $R=(2,1)$ and $w=(0,1,-1)$. At time one the shape
is $(1)$ and the outgoing coordinate $-1$ meets its next copy at
index two. The edge goes to time three with word $(0,-1,1)$. It
deposits its amplitude in the $-1$ **column** at $(2,1)$, a signed
superposition over the three addable contents $2,0,-2$. For the root
split $[0,2),[2,4)$ this is one crossing swap. The reverse move reads
the last $-1$ before time three and restores the original word.

## 2. What a time interval must retain

Put $h=r-l$. Throughout this node only the $h-1$ records
$D=w[l:r-1]$ can be permuted. The base shape $S$ of $w[:l]$, the
multiset of $D$, and the rest of the word are invariant. Every edge
inside the node has its source coordinate and target column label among
the **marks** (contents of $D$). Given the local slice, a left vertex
uses the first matching occurrence at or after $t$ to recognize a
crossing, and a right vertex uses the last occurrence before $s$ to
recognize its inverse. In both cases restrict the occurrence to the
slice and check the cut. Also check addability or removability, respectively.
The latter tests are available at marked singletons below. Lists of all
eligible labels follow by sorted joins and first/last ranks. Moving one
selected record and reversing the move take $\widetilde O(h)$ gates by
a fixed scan or a permutation network.

Take a public dyadic integer grid $[-H,H)$ with $H$ a power of two
between $2(n+1)$ and $4(n+1)$. Bisect an interval $I$ of width $d$
while its distance (on integer points) to a mark is less than $4d$
and $d>1$. Call unsplit close singletons near and the remaining leaves
far. There are $O(1+h\log N)$ leaves since at each scale only constantly
many cells per mark can split. Generate the tree by sorted joins of
marks with neighboring cells at each public depth. Children in **time**
drop marks, so their spatial partitions coarsen this one.

For the actual $L=L_v$ and each occupied leaf form the frame of the
vectors
$$
  (\alpha_x u_I(x)^j)_{x\in I},\quad
  u_I(x)=2(x-c_I)/d,\qquad 0\le j\le p,
$$
where $c_I$ is the midpoint of the extreme grid points. Use the
positive-diagonal thin QR of the first $k_I=\min(p+1,\#X_I)$
columns, where $X_I$ is the addable support in $I$. Call the direct sum
of these column isometries $Q_v$. Its dimension is
$\widetilde O(h)$ for $p=O(\log(N/\epsilon))$. Every marked
addable coordinate is an exact positive singleton. Every child frame
is a subspace of the parent frame **at the same vertex** because
restricting a polynomial preserves its degree bound and the weights
are identical. At the
root all occupied leaves are singletons for $M>1$, since $f_\varnothing=1/z$
and every added box changes the boundary only at its content and its two
neighbors. $M=1$ is trivial.

A child computation therefore has the following interface. Change basis
on the parent slots to put the child vectors first. Label the complement
as bypass, run the child on its slots, and undo the change of basis
using the **current** vertex. Bypass keeps its vertex unchanged. For
the ideal recursion with approximated columns chosen within each node's
frame, all descendant swaps fix this complement pointwise. Section 5
bounds the error against the original unfurled swaps. This distinction
allows small tails on arbitrary superpositions without intermediate
projections or measurements.

## 3. Moving the summary without reading the distant rows

The node inherits the following data for its **base** $S$.

1. For a near integer $z$, store $o_z=\operatorname{ord}_z f_S$
   exactly and $b_z=\log|\lim_{u\to z}(u-z)^{-o_z}f_S(u)|$.
   At a pole $o_z=-1$ this yields $\alpha_z^2=e^{b_z}$, and at a
   zero $o_z=1$ it yields $\beta_z^2=e^{-b_z}$.
2. For each far interval store the exact addable count and the moments
   $m_j(I)=\sum_{x\in X_I}\alpha_x^2 u_I(x)^j$ through degree $q$.

The root is immediate from $1/z$. To obtain a vertex summary, advance
by the local prefix $w[l:t]$ without dropping marks. For the left child
keep the base. For the right child advance by $w[l:m]$, **including**
the separator at index $m-1$. Then coarsen to the child's marks,
$w[l:m-1]$ or $w[m:r-1]$. For every advance by contents $E$ we have
$$
 H_E(z)=f_{\rm new}(z)/f_S(z)=
 \prod_{c\in E}(1-(z-c)^{-2})^{-1}.
$$
For singleton data add charges $2,-1,-1$ at $c,c-1,c+1$ to the
orders and add their log potentials excluding self to the regular logs.
Repeated marks count with multiplicity. No new near position was far
in the parent. Counts and validity masks are discrete, independent of
floating-point tests.

On a nonempty far interval the support persists. The new measure is the
old one multiplied by $H_E$. Its degree-$D_0$ Taylor polynomial in $u_I$
has uniform error at most $N^8 2^{-D_0}$ and coefficient 1-norm at most
$2N^8$. Indeed choose a resident $x_0$. Since
$H_E(x_0)=\alpha_{\rm new}(x_0)^2/\alpha_S(x_0)^2\le N^2$,
$\sum_{c\in E}|x_0-c|^{-2}\le2\log N$. For $|u_I(z)|\le2$,
$|z-c|\ge(5/8)|x_0-c|\ge5/2$. Summing the absolutely convergent
log series bounds $|\log H_E(z)|\le(128/21)\log N$. Cauchy's
coefficient bound gives the estimates. Empty far cells stay empty.
For coefficients $a_i$ the new moment $j$ is thus approximated by
$\sum_{i=0}^{D_0}a_i m_{i+j}$. To coarsen, apply the binomial theorem
to $u_{\rm coarse}=a+b u_{\rm fine}$ with $|a|+|b|\le1$.
Each moment loses only $D_0$ orders per advance, independent of $j$.
Near singletons turning into far data contribute their updated mass
or zero. This also gives the moments needed before coarsening.

**Batched coefficients.** Computing a separate product over edits for
each leaf would be quadratic. Instead write $q_s$ for the aggregated
integer charges of the edits. At center $C=c_I$ and radius $R_I=d/2$
the constant log coefficient is $\sum q_s\log|C-s|$ and the others are
$$
 b_j=-\frac1j\sum_s q_s (R_I/(s-C))^j.
$$
Obtain all these potentials at once. Double coordinates to an integer
grid, compensating the log by $\log 2$. Use the same first-separated
dyadic interactions as in [the log-potential lemma](../../../subcubic-qft-theorem.tex).
A target and a source interact at the first scale where their boxes
are non-neighbors. Their box indices then differ by $2$ or $3$ in
absolute value. Adjacent distinct singletons are evaluated directly,
and equal points are handled by the self rule. For a source box of center
$A$ we have $|(s-A)/(A-C)|\le1/3$. For an occupied source box
$|R_I/(A-C)|\le1$ by far separation and the preceding inequality.
Expand $ (1+u)^{-j}$ at zero with $u=(s-A)/(A-C)$. After $P$ terms
the absolute tail is bounded by $3\,2^j(2/3)^P$ from the binomial
coefficients. The log expansion is easier. Thus
$P=O(W+D_0+\log N)$ suffices for absolute error $2^{-W}$ after
summing the $O(n)$ absolute charge. At each scale form signed source
power sums by segmented scans and broadcast to the constantly many
neighbor-offset requests per target by sorting. Coincident targets
and empty boxes require no special memory oracle. This is
$\widetilde O(h)$ bit cost for polylogarithmic orders and precision.

Exponentiate the truncated log by $a_0=e^{b_0}$ and
$j a_j=\sum_{i=1}^j i b_i a_{j-i}$. In the truncated polynomial
algebra a log coefficient error of 1-norm $e$ changes the jet by at
most $2N^8(\exp(e)-1)$ in 1-norm. With dyadic $b_i$ of common
denominator $B$ and rounded $a_0$, the denominator of $a_j$ divides
$\operatorname{den}(a_0)B^j j!$. Thus this recurrence can use exact
rational intermediates of polylogarithmic bit length before rounding.
Power sums with integer coordinates have the same bit property. Round
local contributions before summing unrelated denominators. Logs by
range reduction and the atanh series, and exponentials by argument
halving and Taylor expansion, have polynomial bit cost here. The true
regular logs also have magnitude $O(\log N)$. This follows at poles
and zeros from the residue bounds and at other integers from the partial fractions of
$f$ and $1/f$ (linear polynomial part and residues $-\beta_y^2$).

## 4. Implementing a frame change

All required matrix entries are contractions of moment tables. Write
$H_I$ for the weighted monomial matrix of §2, $G_I=H_I^T H_I$ for its
Hankel Gram matrix and $R_I$ for the positive upper Cholesky factor,
so $Q_I=H_I R_I^{-1}$. For a fine leaf $I$ inside a coarse leaf $J$,
the overlap is
$$
 Q_I^T Q_J=R_I^{-T}
   \left[\sum_{x\in X_I}\alpha_x^2 u_I(x)^a u_J(x)^b\right]_{a,b}
   R_J^{-1}.
$$
The sum is over $x\in I$ for each pair of degrees. Substitute the
affine expression for $u_J$. This uses only degrees through $2p$, even
when a leaf has fewer than $p+1$ points. Each fine leaf contributes to
one coarse leaf. Use vertex moments computed on the parent grid and
coarsen them directly for this calculation. No list of all $x$ is needed.

For clarity, a tall block with $d$ rows and at most $p+1$ orthonormal
columns can be reduced to leading coordinate columns in
$O(d\,\mathrm{poly}(p,\log(N/\epsilon)))$ gates. Work down the columns,
using a Householder reflection on the remaining rows for each column.
Choose the target sign opposite the computed leading entry, then correct
the sign. The difference vector has norm at least one in exact arithmetic
and is bounded away from zero even if a small entry gets the wrong sign.
Update the remaining classical columns by dot products and axpy operations.
A reflection about a stored normalized vector uses state preparation,
a basis phase, and inverse preparation. After sorting slots by group,
all groups can be done by common scans, or by the following fixed
schedule. Round each group length up to a power of two (at most twice
the total storage), pack equal capacities together, and use a public
array of capacity $O(K/2^j)$ groups for each size $2^j$ if there are
$K$ total slots. This costs $O(K\log K)$ padded slots and permits
publicly indexed rotations for every group and tree prefix. Sorting
permutations act on the quantum slot label by conditional exchanges of
two public basis indices, at polylog cost each. Unused vectors can be
assigned any orthogonal completion. The inverse uses the same controls
on the returning vertex. The child and bypass labels are disjoint, with
the parent bypass index retained only in the bypass sector.

**Numerical conditioning.** For $k=k_I$, select $k$ distinct points.
Their normalized separation is at least $1/N$. The Lagrange coefficient
1-norm per interpolating polynomial is at most $(2N)^{k-1}$, so
$\sigma_{\min}(H_I)\ge[N\sqrt{k}(2N)^{k-1}]^{-1}$. The largest
singular value is at most $\sqrt k$. This bound holds for every leading
submatrix of the Gram construction. In particular the inverse factors
and reciprocal pivots cost at most $O((p+1)\log N)$ bits in magnitude.
There is no rank decision by numerical threshold.

Here is one conservative way to choose precision, also covering the
vector contractions below. Compute the small Cholesky factors, triangular
solves and products by ordinary scalar algorithms. At exact inputs all
intermediates and reciprocal nonzero divisors are bounded by
$2^{O((p+1)\log N)}$ by the preceding bounds, the triangular formulas
and positivity of the pivots. On a neighborhood keeping the radicands
and denominators above half their lower bounds, one operation amplifies
absolute errors by at most $2^{O((p+1)\log N)}$. A chain of
$O((p+1)^3)$ such operations thus loses at most $O((p+1)^4\log N)$
bits, including enough margin to stay in that neighborhood by induction.
Long reductions use additions, so incur only the logarithm of their
length in guard bits. Householder stages use bounded-away-from-zero
divisors and at most $p+1$ successive vector updates. Even allowing a
polynomial in $N(p+1)$ error factor per stage costs only
$O((p+1)\log(N(p+1)))$ further bits. Compare with the exact completion
using the same chosen signs. Exact overlaps can equally be formed
through rational LDL factors and scalar square roots.

For loading vectors of norm at most one, use a private padding entry
and round the main vector to dyadics, scaling down or clipping the
residual mass at zero and normalizing if needed. A vector error $\xi$
changes the padded unit vector by $O(\sqrt{\xi})$. Use exact dyadic
squared-mass trees, fixed angle zero on zero-mass branches and a sign
phase. Nonzero masses then have inverse at most exponential in the word
length, so angle computation via square roots and range-reduced
arctangent needs only polynomial bit cost (as in the streaming draft).
This avoids dividing by a possibly tiny monomial norm.

## 5. Applying all the crossing columns in near-linear cost

Fix a destination vertex on the right. Let $Y$ be its eligible removable
contents, as found in §2, and $C=A_L[:,Y]$. The following construction
is controlled by the destination vertex. We want a unitary sending clean
column labels to (approximately) the columns of $C$ in folded coordinates.
We never synthesize a dense $h$-by-$h$ transformation.

**Rectangles.** Pair addable points $x$ with selected $y$ at the first
dyadic scale where they are in non-neighbor boxes $B,F$ of equal width
$d$. Their signed index difference $j$ is in $\{\pm2,\pm3\}$ and
their parents are neighbors. Leftover adjacent singletons are treated
exactly with $j=\pm1$. These cases partition the pairs. For one fixed
scale and offset, distinct allowed rectangles are disjoint on **both**
sides. Every occupied spatial leaf for $x$ lies wholly in the applicable
$B$ because a far leaf is already non-neighbor to the box containing
the mark $y$ at the leaf scale, and a singleton cannot straddle a boundary. Thus
the list of occupied row boxes can be obtained by grouping leaves at
each scale, ignoring leaves coarser than that scale. No such ignored
leaf contributes an interaction at that scale. The target list comes
from grouping $Y$. Pair by sorted joins with the parent-neighbor test.

For $u=u_B(x)$ and $v=u_F(y)$ use
$$
 (x-y)^{-1}\ \simeq\ (jd)^{-1}
   \sum_{a+b\le p} \binom{a+b}{a}
           \frac{(-1)^a u^a v^b}{(2j)^{a+b}} .
$$
The relative remainder has magnitude at most $2^{-p-1}$ by the geometric
series. On singleton pairs take just degree zero. Call the resulting
matrix $\widehat C$. Its columns lie **exactly** in the node frame.
Because the true columns have unit norm,
$\|\widehat C-C\|\le\sqrt{|Y|}\,2^{-p-1}=:\eta$ by Frobenius norm.
The direct sum over vertices takes the maximum of these errors.
For $\eta<1/4$, the polar column isometry $C_*$ of $\widehat C$
has $\|C_*-C\|\le2\eta$ by singular value perturbation. It is used
only for comparison. Empty selections need no operation.

**Normalization.** Put $a_B=\|\alpha_B\|_2$, $b_F=\|\beta_F\|_2$
on the selected sets. Since the rectangle has constant sign, pairing
the exact submatrix with the normalized positive weight vectors gives
$$
 1\ge\|A_{B,F}\|\ge a_B b_F/((|j|+1)d).
$$
Consequently $a_B b_F/(|j|d)\le 3/2$ for separated pairs and the
adjacent singleton bound is one. Each Taylor term is a scalar of
magnitude at most two times an outer product of contractions
$$
  Q_v^T(\mathbf1_B\alpha u^a)/a_B,\qquad
  (\mathbf1_F\beta v^b)/b_F .
$$
The left vector is computed by the same moment and triangular formula as
in §4, replacing one monomial by the affine power $u_B^a$, and the
right one directly from the near logs. Nonempty masses satisfy
$a_B\ge1/N$ and $b_F\ge1$. The scalar includes the signed binomial
coefficient. Its stated bound uses $\binom{a+b}{a}\le2^{a+b}$.

For each scale, offset and degree pair, prepare the two padded vectors
controlled by the common rectangle index. Use distinct failure labels
so only the intended outer product survives. Equivalently, inverse
prepare on the column side to project to the rectangle index, multiply
by the scalar divided by two via a flagged rotation, then prepare on
the row side. Only the all-success block is used, with separate flags
for all failures. Unmatched inputs map to failure. The grouping is
reversible since the box and local index label the original slot on
each side. The vectors over all rectangles in one term use only
$\widetilde O(h)$ slots by disjointness. The public grouping and
preparation schedule of §4 therefore costs $\widetilde O(h)$ per term.
Combine these block encodings with a uniform superposition and its
inverse over a public list of $J=O((p+1)^2\log N)$ terms, zero-padding
unused terms. This implements $Q_v^T\widehat C/(2J)$ between the clean
column and clean folded-output sectors. Both sectors can be embedded in
the same padded space, with separate tags. All coefficient computations
depend on the preserved vertex and node controls and are reversed.
No cost proportional to the number of vertices or a free table query
is present.

**Amplification and cleanup.** Choose $b=\lceil \pi(2J)/4\rceil$ and
$\nu=\csc(\pi/(4b+2))\ge2J$, and attenuate the block by $2J/\nu$.
Use $b$ rounds of two-projector oblivious amplification with reflections
about the clean input columns and the clean output sector, including
all local signal work. In the singular two-plane for singular value
$\sigma$ of $\widehat C$, the success coefficient becomes
$\sin((2b+1)\arcsin(\sigma/\nu))$ with the usual positive sign, and the
failure norm is the absolute cosine. This follows by composing the two
reflections in the plane spanned by the prepared right singular vector
and its normalized output projection. The angle is $\pi/2$ at one and
has bounded derivative on $[3/4,5/4]$ independent of $J$. Thus the
resulting unitary $U$ maps the clean selected columns within $O(\eta)$
of $Q_v^T C_*$ with zero work, in **isometry norm including failure**.
Finite arithmetic errors can be included by applying the same argument
to the realized success block scaled by $\nu$. If this differs by
$\delta$ from $Q_v^T\widehat C$, its singular values differ from one
by at most $\eta+\delta$. Its polar factor is within $2(\eta+\delta)$
of $Q_v^T C_*$ by comparing each matrix to its polar factor and using
the triangle inequality. Choose per-term errors smaller by the
polylogarithmic normalization. No synthesis of the polar itself occurs.

Extend $U$ by identity on the left. Apply $U^\dagger$, exchange each
source singleton with its clean destination **column label** by the
wire bijection of §1, then apply $U$. Test all local scratch for zero
in this exchange, leaving dirty complements alone. The outer $U$ must
also run on dirty right-side work so that the completion cancels. The
middle transposition can be computed in both directions on disjoint
tagged domains, with predicates and temporary labels uncomputed. All
work for the vertex-dependent preparation has been reversed inside the
unitary, or is part of its local signal space. Only the invariant node
summary persists across the exchange. In particular no stored sorted
permutation of the old path is carried across an edge.

For source and target isometries $E,F$ on a common edge index, the
simultaneous swap is $I-(E-F)(E-F)^\dagger$. Changing $F$ by operator
error $\gamma$ changes the swap by at most $2\sqrt2\gamma$ for
orthogonal source and target sectors. This proves the required bound
on arbitrary input vectors, even on nonempty receiving channels. It
also justifies using arbitrary completions of the rectangular operations.

## 6. Composition, precision and gate accounting

Here is the execution schedule, with an implicit control that the vertex
belongs to this node and has no bypass tag. The input at a node is a
slot in its frame plus the current vertex, with the invariant base
summary available. Leaf nodes return immediately.

    visit(l,r):
        m = floor((l+r)/2)
        enter_and_return(l,m)
        do the conjugated crossing swap at m
        enter_and_return(m,r)

    enter_and_return(a,b):
        on the child time sector:
            compute the child base summary, erasing its calculation history
            fold the parent slots into child slots plus tagged bypass
            visit(a,b) on the child slots only
            undo the fold on the returning slots, including bypass
            erase the child base summary

For a fold, compute the vertex-dependent controls, apply the change
of basis without changing the vertex, and reverse the calculation.
Recompute on return. Only base summaries persist. Each is a deterministic
function of the parent summary, sorted child marks with multiplicity,
and the edits **before** the child, all invariant during that visit.
Use canonical sorting and deterministic rounding, so erasure is exact
even if the word has changed. Rebuild the right child after the crossing.
The root summary similarly depends only on the endpoint multiset.
The control for producing and erasing a child summary tests the parent
active sector and the child's time range. The child's own bypass tag
has been erased before the final test. A single depth tag suffices to
disable all descendants on an inactive complement. Time, slot, and tag
labels occupy polylogarithmically many bits. Ancestor summaries, bypass
indices on inactive branches, word positions outside the interval and
the other tableau are spectators. No step checks all ancestor work for
zero. The comparisons and reflections of §5 check only local work.

For the exact comparison circuit take the polar columns in §5 at **each**
cut. Every such swap acts inside its node frame. In the full coordinate
space it fixes the complementary subspace. By nesting, the product
below that node does also. Conjugating its child implementation by
the change of basis in §4 therefore implements precisely that product
on the parent frame and returns bypass coherently. This proves the
comparison claim by recursion, without assuming that the separately
approximated cuts still leave the internal channels exactly empty.
Compare their product with the true swaps by telescoping, each with
error $O(\sqrt N\,2^{-p})$. Only the true product needs the terminal
promise. Apply the same unitary extension of the output conversion in
both computations. The erroneous part, including any nonterminal
component or dirty ancilla, is charged in full. Predicate failures
outside a promise can be given safe defaults in reversible computations
(for example, replace invalid divisors by one). No estimate uses their behavior.

For one explicit asymptotic choice set $\tau=(\epsilon/N)^{10}$ and
$p=\lceil\log_2(\sqrt N/\tau)\rceil+2$. Aim at $O(\tau)$ per fold
and cut including all controls. To make the precision dependence clear,
write $L=\lceil\log_2(N/\epsilon)\rceil$.

* Absolute moment and regular-log error $2^{-B}$ with $B=C L^6$ suffices
  for §4 and §5 for a sufficiently large universal $C$. The small-matrix
  bound in §4 loses $O(L^5)$ bits. Dot products, permutations, the
  polylogarithmic amplification and the polynomial number of vector
  components and operations lose at most polynomial factors in $N,L$,
  even allowing a square root in padding. Compute local scalar arithmetic
  at increased precision as in §4. Round only at fixed public steps.
* For a root-to-vertex path there are at most
  $d_*=\lceil\log_2(n+1)\rceil+2$ advances including the final local
  evaluation. One advance amplifies previous moment errors by at most
  $2N^8$ per leaf before coarsening. Coarsening sums at most $O(N)$
  leaves with coefficient 1-norm at most one per leaf. Near logs add,
  and converting to masses has polynomial sensitivity. Consequently
  the error recurrence can be bounded by
  $e_{j+1}\le N^{O(1)}(e_j+2^{-D_0}+2^{-W})$
  if the new jet and scalar errors summed per leaf are at most $2^{-W}$.
  Use $W=D_0=B+C' L^2$ for a sufficiently large constant $C'$.
  Compute jet inputs with $O(\log(N(D_0+1)))$ extra bits and use the
  coefficient 1-norm bound of §3. Start with
  $q=2p+d_*D_0$, dropping $D_0$ degrees per level and on the final
  advance. The high degrees are only raw moments. No Gram matrix has
  dimension larger than $p+1$. This avoids a circular requirement on
  the number of moments and the working precision.
* Following the manuscript, use Boolean reversible networks,
  signed basis permutations and controlled real rotations
  to inverse-polynomial-in-$N/\epsilon$ accuracy. A classical angle
  register controls binary rotations, with polylogarithmic overhead
  from fixed-gate synthesis (controlled rotations may be decomposed
  using paired single-qubit rotations and CNOTs). Keep relative signs
  and the phase of the amplification reflections. Choose synthesis
  error at most $\tau$ divided by a public upper bound on the number
  of elementary rotations in one node. This affects only logarithmic
  factors. Reversing a compiled subroutine uses its literal adjoint.
  Use a hybrid with ideal prefixes and physical suffixes, so no
  behavior on previously leaked workspace is assumed.

The tree has $O(M)$ nodes and the sum of their lengths at each depth
is $M$. All local operations, including summary computation and its
reverse, are $\widetilde O(h)$ per node. A reversible implementation
may keep the entire local classical history until it copies its answer
and reverses that history. It never reverses a recursive child visit
to erase classical data. Thus
$$
 T(h)\le T(\lfloor h/2\rfloor)+T(\lceil h/2\rceil)
       +h\,\mathrm{polylog}(N/\epsilon),\qquad T(1)=O(1).
$$
The solution is $\widetilde O(M)$, with at most $\widetilde O(M)$
live local work along the recursion stack. Root star preparation
uses the singleton masses of the vertex, a probability tree, and reverse
computation. Endpoint comparison and output conversion can use full
length-$M$ scans, sorts and inverse conversions **once** at each outer
boundary. In particular the new right tableau appends the content of
the endpoint difference. The old endpoint can be erased by undoing
that addition. The usual insertion-index permutation encoding and its
inverse also fit the total bound, even with quadratic scans.

Summing over $M=1,\dots,n$ gives the proposed $\widetilde O(n^2)$
gate count and $\widetilde O(n)$ live qubits. There are $O(n^2)$
node and boundary errors, giving $O(n^2\tau)$ clean error (increase
the fixed safety constant if needed). The estimates are on isometries,
so tensoring with a reference does not change them, and channel error
is at most twice the clean error. The restricted lower bounds in the
[optimality audit](../../../qft-optimality-audit.tex) charge separate fresh
local transforms or separate amplified induction blocks. This algorithm
does neither. It does not establish optimality of the quadratic exponent.

## 7. Checks and remaining review

Run from the repository root in the configured environment.

    .venv/bin/python -m pytest -q tests/test_window_ports.py tests/test_induction_swaps.py tests/test_window_moments.py tests/test_folded_crossing.py
    .venv/bin/python experiments/folded_crossing.py

* [Window ports](../../../experiments/window_ports.py) checks the local path
  bijections in row coordinates, including arbitrary cuts, activation,
  detours and inactive states.
* [Balanced swaps](../../../experiments/induction_swaps.py) checks the entire
  physical direct sum in content coordinates against independent Young
  representation matrices. Through $M=8$ the 45 blocks contain 2,619
  input columns. The maximum absolute entry discrepancy was below
  $2.3\,10^{-16}$ and every internal residual had Frobenius norm below
  $1.5\,10^{-15}$. Reversing the cut order on $R=(2)$ gives residual
  norm above $0.9$ despite preserving norms.
* [Summary transport](../../../experiments/window_moments.py) uses high-precision
  explicit edit sums and Gram contractions, checking near orders, repeated
  contents, far moments, different descriptions of the same vertex, and
  selected columns. On a 128-row staircase the fine and coarse frames
  have 98 and 84 slots out of 128. The recovered overlap agrees with
  direct weighted QR to within $10^{-12}$.
* [Folded rectangles](../../../experiments/folded_crossing.py) enumerates
  interactions, checks coverage, and uses an independent dense QR and
  two-plane singular-value reference. On a 1,024-row staircase with
  two central poles, degree 20 used 625 of 1,025 slots, with operator
  error below $10^{-8}$ before amplification. This example measures
  approximation quality, not a practical gate advantage.
* The same reference composes the approximate swaps for $R=(3,2,1)$
  on **all 112 input columns**, using an abstract unitary dilation
  with separate failure directions. The Frobenius error including
  both internal and failure components falls from above $0.8$ at
  degree zero to below $1.3\,10^{-11}$ at degree 18. This checks
  propagation of approximation errors without postselection.
* For a full $S_6$ check, compose the approximate inductions with
  right-tableau extension, keeping earlier leakage in disjoint frozen
  sectors. Compare all 720 columns against independent direct Young
  representation matrices. For clean matrix difference $D$ and
  accumulated failure Gram matrix $G$, the reported clean-isometry
  error is $\sqrt{\|D^\dagger D+G\|_2}$. Forming $G$ directly avoids
  subtracting nearly equal success probabilities.

| Expansion degree | Full $S_6$ operator error including leakage |
| ---: | ---: |
| 0 | 0.39281 |
| 12 | $1.53\times10^{-6}$ |
| 24 | $1.18\times10^{-11}$ |

The small full-transform test exercises the swap schedule, signed
rectangle expansion, two-plane amplification formula and outer
composition. Its spatial leaves are tiny. The larger staircase checks
exercise actual dimension reduction separately. None of these errors
is interval-certified.

The central uncompiled parts are the reversible batched jet calculation,
the controlled grouped vector loaders, and their composition including
all failure sectors. The numerical programs deliberately use dense or
explicit classical references. They cannot certify the asymptotic
argument. The most useful independent review would check the restriction
to local controls at each time cut, the conditioning and precision
recurrence, and the cost of the rectangular block encoding. The current
paper and its finite-gate prototype are unchanged.
