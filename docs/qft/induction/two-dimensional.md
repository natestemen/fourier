# Two-dimensional batching for the symmetric-group QFT

Research derivation, 14 December 2026. For one fixed choice of run
signs, the proposed cost for the full transform is
**$\widetilde O(n^{7/4})$ gates**. The grid alone, with
direct subgroup actions, gives a simpler $\widetilde O(n^{11/6})$
candidate. Neither estimate reaches $5/3$. Section 7 isolates two
remaining costs. The [band refinement](../routing/band-grid.md) addresses
both by changing signs as the sweep proceeds. The estimates need
independent review, particularly the coherent implementation and
simultaneous recursion. The numerical
references check the exact algebra on small inputs.

The idea is to choose the **image and domain** tableau indices of
subgroup representations together. This turns the input permutation
into a signed contingency table. Each cell consumes a table entry and
an old interior shape, and emits a new shape. Opposite characters
produce a determinant. Equal characters use a short signed stream,
placed early enough on one axis to have a small boundary.

We use arbitrary connectivity, bounded-arity gates, clean workspace,
and no unit-cost indexed memory. Tildes absorb fixed powers of
$\log(n+1)+\log(1/\epsilon)$ for final isometry error $\epsilon$.
This is a gate estimate. No near-linear space bound is asserted here.
The algebra uses [signed induction, §§1–2 and 4](batched-induction.md),
the [exterior window](exterior-lemma.md) and the real orthogonal
Young convention. The proposed quadratic time-cut recurrence is not
a prerequisite.

## 1. Choose both subgroup indices coherently

Write $d_\lambda$ for the degree and use the convention
$$
 \langle\lambda,P,Q|F_n|g\rangle
 =\sqrt{d_\lambda/n!}\,\rho_\lambda(g)_{P,Q}.
$$
The commuting actions $g\mapsto ag$ and $g\mapsto gb^{-1}$ intertwine
with $\rho_\lambda(a)$ on $P$ and $\rho_\lambda(b)$ on $Q$. Split
each axis into consecutive public blocks of size at most $b$. For a
block of size $w$ and its action $D$, prepare
$$
 E_D|\psi\rangle=(F_w\otimes I)
     \frac1{\sqrt{w!}}\sum_{g\in S_w}|g\rangle D(g)|\psi\rangle .
$$
On a copy $J_t$ of irrep $\nu$, Schur orthogonality gives
$$
 E_D J_t|j\rangle
 = d_\nu^{-1/2}\sum_i|\nu,i,j\rangle J_t|i\rangle .
$$
Save $\nu,j$, insert a prescribed standard tableau $T_0(\nu)$ in
place of $j$, and run $E_D^\dagger$. This leaves $J_t|T_0(\nu)\rangle$
in the original representation. At the far end, extract there, erase
$T_0$ against the exposed shape, put $j$ back, erase the saved shape
and invert extraction. The intertwining identity works on every copy,
including entangled multiplicities. All block actions commute, so both
axes may be seeded at once. No shape is measured. On permutations the
controlled group operations are sorted compositions. The more expensive
action on a skew interval of the Fourier output is accounted for in §6.

Call the trivial character H and the alternating character V. Choose
an integer $L$ between $\sqrt b$ and $b$. In each image block fill the
rows of $\nu$ longer than $L$ first, then the remaining parts of its
columns, each from the top. These are H runs followed by V runs. For
each domain block do the same on $\nu^\top$ and transpose back, giving
V followed by H. Every prefix is a diagram and every adjacent generator
within a run acts by the indicated character. The seed need not be the
normalized signed-chain vector with a chosen overall phase. Compression
and expansion use the same gauge, so any such phase is retained.

In either prescription reserve $\lfloor b/(L+1)\rfloor$ long slots
and $L$ remaining slots. Give slot $i$ in each list public capacity
$\lfloor b/i\rfloor$ since each list is nonincreasing. The second list
can contain runs longer than $L$. Its **count** is bounded by $L$.
Use masked empty runs and compute lengths from saved shapes by sorting
cell records. The sum of capacities per block is $O(b\log(b+1))$.

Stably gather all image H runs first and all domain V runs first, even
across blocks. Do this on the input by literal permutation composition
$g\mapsto p_Lg p_R^{-1}$, preserving every internal order. On output
undo these permutations **before** expanding the signed chains, by the
adjacent mixed exchanges in §5. The logical swap schedule depends only
on public slot types. Reversing it merely by relabeling intermediate
shapes gives the wrong transform.

## 2. The two bases and the sweep

Let image runs have lengths $h_i$ and signs $\tau_i$, and domain runs
lengths $k_j$ and signs $\sigma_j$. The table $C_{ij}$ counts images of
domain run $j$ in image run $i$. At an opposite-sign intersection
$C_{ij}\le1$, since a simultaneous transposition inside the cell fixes
a permutation and would negate its coefficient. This condition is
sufficient too. The stabilizer is a product of these diagonal symmetric
groups, on which the product character is then trivial.

Choose the representative increasing in every domain run, with values
in each image run allotted in increasing order of domain run. The
normalized signed orbit has positive coefficient there. Sorting each
domain run by image yields an arbitrary permutation in that run.
Within each image run the resulting list is a shuffle of increasing
cell lists. These data and $C$ are bijective with the original
permutation. Multiply by the product of the corresponding characters
to remove the signs. The orbit size is
$$
             \prod_j k_j!\prod_i\frac{h_i!}{\prod_j C_{ij}!}.
$$
Thus conditional on $C$ the remaining registers are independent
uniform permutations and shuffles. To erase a uniform shuffle, append
uniform permutations within its cells, compose to a uniform permutation
of the run and erase that. The inverse decomposition recovers both
the shuffle and within-cell permutations by stable ranks.

All conversions can use sorted joins, segmented prefix counts and the
[permutation encoding, §14.6](../../../NEW_METHODS.md). For variable group sizes
one can concatenate the groups, assign each its consecutive value range
and prepare independently the local factorial digits. At position $t$
within a group beginning after $a$ entries use global rank $a+i_t$
with $1\le i_t\le t$. The fixed-size decoder therefore acts on a direct
sum of group permutations. Empty intervals require no digit. Inversion
parity can be read from the ranks. This costs near-linear gates in
$n$ plus the padded table size, including uncomputation. No copy of
the input table is needed after the conversion.

On the output each axis is a chain from the empty shape to the same
final shape. Its successive differences are horizontal strips for H
and vertical strips for V. In the ordinary tableau basis a strip of
sign $\tau$ has normalized amplitudes on legal content words
$$
 v_\tau(c_1,\ldots,c_d)=
 \tau^{\operatorname{inv}(c)}
 \sqrt{\frac1{d!}\prod_{i<j}(1+\tau/(c_j-c_i))}.
$$
We use the uniqueness, normalization and preparation proved in
[§2 of the batch note](batched-induction.md). In particular signs
are relative to **increasing content**.

Sweep domain columns in order. Within a column sweep image rows in
order. The four shapes of a cell and their absolute sizes are
$$
 \begin{array}{c|cc}
 & j-1 & j\\ \hline
 i-1&\kappa\ (r)&S\ (r+c)\\
 i  &R\ (r+a)&T\ (N)
 \end{array}
 \quad
 s=C_{ij},\quad h=a+s,\quad k=c+s,\quad N=r+a+c+s .
$$
The top and left axes are empty. The vertical edges $R/\kappa,T/S$
carry sign $\tau_i=\tau$ and the horizontal edges $S/\kappa,T/R$
sign $\sigma_j=\sigma$. Here $h\le h_i$ and $k\le k_j$ are partial
run totals. With $R,S,h,k$ fixed, replace $(\kappa,s)$ by $T$
unitarily. Compute $h,k$ on entry and erase them on exit as
$|T|-|S|,|T|-|R|$. The next row still has its old neighbor $R$.
Save the bottom endpoint as the next domain boundary, sharing any
duplicate endpoint by a reversible copy or cancellation. Only the
moving boundary and completed outer edges survive.

To see why this is the full restriction, factor the signed orbit by
its last domain run. The new letters are stars. In each image run
interleave its $a$ old letters with its $s$ stars with amplitude
$\tau^{\#\{\text{star before old}\}}/\sqrt{\binom hs}$. Among the
stars themselves use the signed domain assignment. This follows
from the orbit bijection, or by dividing the orbit sizes at consecutive
columns. The canonical old letters precede stars in that row.
The whole column is now exactly one signed induction of the previous
transform. Partial path amplitudes factor at the row boundaries
by the signed stream. The next section shows why each boundary
may be compressed without retaining any of the interior paths.

## 3. The cell identity and its mirror

The uncompressed input at the cell consists of a skew word of
$R/\kappa$ and its interleaving with $s$ stars. In the output it is a
skew word of $T/S$. The signed stream is reversible at fixed exterior
data $R,S,h,k$. To see its equivariance under permutations of the
last $h$ positions, split the full induction just before the window.
For each $a$ the prefix intertwiner acts on the first $r+c$ positions,
with $c$ stars, and is invertible onto its full signed output. A swap
inside the window either swaps two old labels by their Young generator,
interchanges a star and a letter, or acts on two stars by $\sigma$.
These operations commute through the prefix transformation, which
does not see the window order. The whole induction intertwines the
image action, so cancellation gives equivariance of the remaining
window. The prefix length $r+c=|S|$ is fixed even when $s$ varies.
This argument allows an arbitrary prefix word of shape $S$, for which
the window circuit is identical.

The $\tau$-eigenspace on input has one vector for every legal
$(\kappa,s)$. Its stars-last component is $v_\tau(R/\kappa)/\sqrt{\binom hs}$.
The other placements are forced by the adjacent swaps. Existence
requires $\tau=\sigma$ or $s\le1$. On output there is exactly one
vector $v_\tau(T/S)$ per legal $T$. Equivariance in both directions
proves the desired unitary compression.

There is a useful explicit formula. Suppress any common standard
prefix of shape $\kappa$, and let $w_{a,c}$ take the ordered groups
$[A,C,\text{stars}]$ of sizes $a,c,s$ to $[C,A,\text{stars}]$,
preserving internal orders. The entry is
$$
 \boxed{
 \sqrt{\frac{d_T d_\kappa}{d_R d_S}
       \frac{\binom hs\binom{r+c}c}{\binom Nk}}\,
 \langle v_\sigma(S/\kappa),v_\tau(T/S)|
 \rho_T(w_{a,c})|v_\tau(R/\kappa),v_\sigma(T/R)\rangle .}
 \tag{1}
$$
Indeed use the global signed induction coefficient first with the
stars-last placement. The representative moves the first $c$ inserted
positions through the old $a$, then acts by the prefix representative
on the first $r+c$ letters. Resolve the intermediate restriction at
$S$. On contracting with the inverse prefix induction, the prefix
signed component is $v_\sigma(S/\kappa)$. Equivalently sum against
all prefix placement and tableau columns using their orthogonality.
The ratio of the two induction normalizations is
$\sqrt{d_T d_\kappa\binom{r+c}c/(d_R d_S\binom Nk)}$.
Projection on the signed output makes the $\binom hs$ terms identical
after their character signs, giving the remaining square root. This
is an identity of intertwiners and needs no division by a possibly
zero tableau entry.

The scalar's combinatorial part under the root is
$h!k!|R|!|S|!/(s!a!c!r!N!)$. Exchanging $R,S$ and simultaneously
$h,k$ and $\tau,\sigma$ preserves it. The permutation in the overlap
is inverted with bra and ket interchanged. Reality therefore gives
the **same** amplitude with the same source and target labels.
This mirror allows either stream orientation.

For equal signs choose the side of smaller public capacity $H$ or
$K$. Expand the input signed word and signed shuffle, stream that
side, then compress its output word. A uniform shuffle can be prepared
as in §2. Only one side is expanded. With $D$ bounding the number of
rows for H–H or columns for V–V, the cost is
$$
 \widetilde O\bigl(\sqrt n+(1+\min(H,K))(1+D)\bigr).
 \tag{2}
$$
Convert the boundary once from compact runs to the bounded list,
using the transpose for V–V. Every legal prefix is contained in an
endpoint. Interlacing lists, last-box distributions and all signs
then use $O(1+D)$ entries per step as in the batch note. Conversion
back includes erasing redundant representations. Compact plateau
lists always allow $D=O(\sqrt n)$ as a fallback. If either length
vanishes, mask the mixing circuit but **still update the vertex**.
For $h=0$ we have $s=0,\kappa=R,T=S$. For $k=0$ we have
$s=0,\kappa=S,T=R$. In either case XORing the two fixed neighbor
encodings into the middle register maps the old shape to the new
one with coefficient one. Test the disjunction once, then clear
$h,k$ as in §2. This also applies to the opposite-sign case.

## 4. Opposite characters and the cost of an exterior power

Mirror as needed to put V on the image side and H on the domain
side. Write $x_i=S_i+1-i$, $y_i=R_i-i$, padding to one more $x$
than $y$. The [exterior lemma](exterior-lemma.md) proves that
the cell is a minor of an interlacing matrix. The selected inputs
are the contents of $R/\kappa$ and a last star if $s=1$. The outputs
are those of $T/S$. Finite labels are increasing. Same-index ties
$x_i=y_i$ are forced matching wires and $y_i=x_{i+1}$ are blocked.
Delete both types, accounting for the two cofactor signs of the
forced wires. The remaining free lists $X,Y$ strictly interlace.
A free $y_i$ needs $S_i\ge R_i>S_{i+1}$, hence a descent of $S$.
There are $O(\sqrt n)$ free labels. The possibly much longer forced
and blocked lists are intervals on the common refinement of the
plateaus of $R,S$. Use endpoints and prefix lengths for ranks, signs
and reconstruction. Selected bits on the free list plus the fixed
ties recover the old or new shape. This gives a reversible encoding
with $O(\sqrt n)$ records even when a strip itself is very long.

Here are details of the gate estimate used here and for exchanges.
Use a public cap $K$ on modes for either the interlacing problem or
the square one in §5. Let
$$
 f(z)=\frac{\prod_{y\in Y}(z-y)}{\prod_{x\in X}(z-x)},\quad
 \alpha_x^2=\operatorname{res}_x f,\qquad
 \beta_y^2=-1/f'(y),\qquad
 A_{xy}=\frac{\alpha_x\beta_y}{x-y}.
$$
Take positive roots. In the rectangular-list case include
$A_{x*}=\alpha_x$. Partial fractions of $f$ at the zeros give
orthonormal ordinary columns, orthogonal also to the star, whose
squared norm is one when present. For square lists the polynomial
part is the constant one, which cancels in the differences.

**Shared transform.** On increasing $v$-subsets the matrix of
$\bigwedge^v A$ is $\det A[Q,P]$. Antisymmetrize the selected
labels in $v$ particle slots, apply $A^{\otimes v}$, then invert
antisymmetrization. Use a uniform permutation of the occupied slots,
apply its parity and erase the permutation by ranking the distinct
resulting labels. Reverse on output. This uses the variable-size
permutation conversion in §2. The degree is a preserved control
and inactive slots are masked. The only nontrivial cost is applying
up to $K$ copies of the **same** matrix, including when the node
data are in superposition.

**One-particle block encoding.** Compute the residues once, in
$\widetilde O(K)$ gates, using the signed log-potential algorithm of
[the residue calculation](../compiler/exterior-resources.md#3-integer-moments-for-the-residue-masses). Interlacing and
integer gaps keep the nonzero products polynomially bounded above and
below. For example on either side of a pole, pairing successive
distances in their alternating order puts the ratio between inverse
diameter and diameter by telescoping, with at most a constant number
of unpaired factors. The same argument applies at a zero. Both types
of lists therefore need only logarithmic precision plus guard bits
for the desired accuracy.

Use the disjoint rectangles of [§5 of the cut note](time-cuts.md),
here with ordinary coordinate vectors. Group integer contents at the
coarsest dyadic scale at which the two boxes $B,F$ are non-neighbors.
Their parents are neighbors, so their index difference is
$j\in\{\pm2,\pm3\}$. Adjacent singletons are handled exactly. At a
fixed scale and offset the pairs are disjoint on each side. For box
width $d$ let $u,v'$ be centered coordinates scaled to $[-1,1]$,
so $x-y=d(j+(u-v')/2)$. Expand
$$
 \frac1{x-y}\simeq\frac1{jd}
 \sum_{a+b\le p}\binom{a+b}a\frac{(-1)^a u^a(v')^b}{(2j)^{a+b}}.
$$
The relative remainder is at most $2^{-p-1}$, hence the operator
error at most $\sqrt K\,2^{-p-1}$ by Frobenius norm. The star is
one additional rank-one term. Put $a_B=\|\alpha_B\|_2$ and
$b_F=\|\beta_F\|_2$. Testing the constant-sign submatrix against the
normalized weight vectors gives
$$
 1\ge\|A_{B,F}\|\ge a_B b_F/((|j|+1)d).
$$
Thus after dividing each local vector by its weight norm the scalar
in each term has modulus at most two. Use inverse preparation of the
column vector, a flagged scalar rotation divided by two, and row
preparation, with separate failure flags for unmatched indices and
unused norms. Local vectors of norm below one are padded. Grouping
a coordinate into a rectangle and local offset is a bijection on
its matched slots. Combining the terms uniformly and reversing that
choice gives clean block $\widehat A/(2J)$ for
$J=O((p+1)^2\log(n+1))$ public terms.

For completeness choose $t=\lceil\pi(2J)/4\rceil$ and attenuate to
normalization $\nu=\csc(\pi/(4t+2))$. The two clean-sector reflections
in $t$ rounds of oblivious amplification give success amplitude
$\sin((2t+1)\arcsin(z/\nu))$ at singular value $z$ of $\widehat A$.
The angle equals $\pi/2$ at one with bounded derivative near one.
Thus the failure norm and error from the polar unitary are of the
order of the truncation error, as is the distance of that unitary
from $A$. This is an isometry estimate including scratch. It uses
only local reflections, with no recursive QFT inside amplification.

**Sharing access without free memory.** Precompute for every term
the coordinate permutations, matched-box indices, scalar rotations
and binary trees of preparation angles. In a term each coordinate
occurs at most once on either side. Empty children are masked, and
the trees can use dyadic coordinate prefixes, storing only nonempty
nodes and their ancestors. The total padded table size is
$\widetilde O(K)$. An angle tree can equally prepare the original
positive weights and compute monomial powers by a separate flagged
rotation, avoiding division by tiny monomial norms. Absolute errors
in nonnegative squared masses induce at worst square-root errors in
the prepared amplitudes. The nonempty original masses have inverse
polynomial lower bounds.

At a query layer append one address for every public particle slot,
masking the suffix beyond $v$. Key the addresses by
term, side, box and prefix where applicable. Sort queries with the
table, propagate each value and route the result payloads back to
the original query order using the saved sort decisions. XOR into
**separate, unsorted** answer wires and reverse all work, including
the payload routing. Use default values for
absent keys even on failure branches. This clean batched lookup works
on entangled superpositions by linearity and costs
$\widetilde O(K+v)$ per layer. The same construction implements
inverse queries and coordinate conversions. All particles execute
the same public sequence of polylogarithmically many layers. The
reflections test each particle's own signal registers separately.
The common table is controlled only by the preserved exterior data
and is uncomputed at the end. Thus sharing does implement the tensor
product, including the inverses on its failure subspaces. Taking
the one-particle error smaller by the public particle capacity bounds
the product error by telescoping. This gives
$\widetilde O(K+1)$ gates for the exterior action, and
$\widetilde O(\sqrt n)$ for the full opposite-sign cell.

The [coherence audit, §§1–2](../routing/five-thirds-audit.md) supplies a
bounded-arity lookup circuit and an equivalent two-preparation
construction with explicit failure tags. Only the read-only tables
are shared. Each particle requires its own term superposition.

## 5. Exchanging two adjacent signed runs

This step implements an actual permutation of labels on the Fourier
side. Fix outer endpoints $\kappa,T$ and exchange a V run of length
$h$ followed by H of length $k$. Write $R$ for the V-first midpoint
and $S$ for the H-first midpoint. The exchange coefficient is the
overlap in (1) with $s=0$, **without** the positive prefactor.
The same Young block permutation in (1) preserves both internal
orders. Here the exterior endpoints are fixed and the midpoints vary,
so the exterior window lemma alone is insufficient.

The skew shape $T/\kappa$ has no square of four boxes. In any such
square the left box of each row could be in V, but the right box
must then be in H, leaving two H boxes in a column. Its connected
components are ribbons with consecutive contents $[L_j,U_j]$, read
from southwest to northeast by right and up steps. Distinct intervals
are separated by at least one missing content, by skew convexity.
Order them increasingly. Let $P_0$ be the contents of targets of
up steps and $Q_0$ those of their sources. For V first, an up target
must be V and a right target H. For H first the corresponding sources
must be V and H. These conditions suffice, since they impose precisely
the row and column order and strip conditions at every adjacency.
Consequently the two vertical sets have the form
$$
 P=P_0\cup L_J,\qquad Q=Q_0\cup U_I,\qquad
 |I|=|J|=v=h-|P_0|.
$$
Here $L_J$ and $U_I$ select endpoints of components. Put
$y'_j=L_j$, $x'_i=U_i+1$. These strictly interlace in the order
$y'_1<x'_1<y'_2<x'_2<\cdots$. Let $B$ be the **square** matrix
of §4 on these lists. For sets write $[A<C]=\#\{(a,c):a<c\}$,
with $a\in A,c\in C$. The exchange is
$$
 \boxed{(-1)^{\binom h2-\binom v2+[Q_0<P_0]+[Q_0<L_J]+[U_I<P_0]}
              \det B[I,J].}                                      \tag{3}
$$

**Proof of the magnitude.** Use the lists $X=(S_i+1-i)$ and
$Y=(R_i-i)$ of §4 *before* removing ties, with the same zero padding
for all midpoints. The square of the ordinary-column minor in (1)
is, by the Cauchy determinant and cancellation of the residue factors,
$$
 \frac{\displaystyle
 \prod_{q\in Q,\,y\in Y\setminus P}|q-y|
 \prod_{p\in P,\,x\in X\setminus Q}|p-x|}
 {\displaystyle
 \prod_{q\in Q,\,x\in X\setminus Q}|q-x|
 \prod_{p\in P,\,y\in Y\setminus P}|p-y|}.                    \tag{4}
$$
This formula remains valid by separating the ties infinitesimally.
Both copies of a forced tie are selected and both copies of a blocked
tie unselected, so no displayed cross difference vanishes.

In an unselected output row the node is $T_i+1-i$, and in an
unselected input row it is $\kappa_i-i$. Thus $X\setminus Q$
is a fixed list together with $U_i+1$ for $i\notin I$, and
$Y\setminus P$ is a fixed list together with $L_j-1$ for $j\notin J$.
Indeed in a selected vertical row the box is the last box of $T$
or the first beyond $\kappa$, respectively. The denominator in (4)
separates by $I$ and $J$. In the numerator complete the two products
over unchosen optional indices to products over all indices and
divide out the chosen indices. The only factors jointly depending
on $I,J$ are
$$
                  \prod_{i\in I,j\in J}|U_i+1-L_j|^{-2}.
$$
All the completed optional factors are nonzero by the gaps between
components. The positive prefactor removed from (1) also separates
since the sizes are fixed. The same mixed product occurs in
$|\det B[I,J]|^2$ by Cauchy's formula. Hence the magnitudes differ
only by positive row and column scalings.

**Proof of the signs and normalization.** For increasing row and
column lists the sign of a size-$h$ Cauchy minor is
$(-1)^{\binom h2+[Q<P]}$. At a selected tie the row approaches
from above, preserving the strict comparison convention. The
optional comparisons $U_i<L_j$ coincide with $U_i+1<L_j$.
Subtracting the sign exponent of the size-$v$ minor gives (3).
These signs split into one row phase and one column phase. Both
the signed compound and the physical exchange are orthogonal, the
latter because the block permutation conjugates the two subgroup
actions. If $O=DUE$ with $O,U$ orthogonal and $D,E$ positive
diagonal then $D^2U=UE^{-2}$. On every nonzero entry this forces
the scaling to be one. This completes the proof, including empty
and full exterior degrees.

Store a horizontal strip by its nonempty row intervals with absolute
box coordinates, and a vertical one by column intervals. Each has
at most $1+\sqrt{2n}$ records by the plateau bound, also at most its
length. Merge the two interval lists by content to obtain the common
ribbons and their straight segments. The comparisons in (3) are
prefix counts on these intervals, with $\binom d2$ strict pairs
within a length-$d$ overlap. Both encodings are reversible given the
chosen endpoints. Thus (3) uses only
$\widetilde O(\min(\sqrt n,H+K))$ gates for positive public capacities
$H,K$. No ambient shape lookup is needed. The reverse uses the
adjoint. For equal characters expand the shorter run into singletons,
treat each singleton as the opposite sign, exchange them preserving
their mutual order and recompress. This costs
$\widetilde O(\sqrt n\min(H,K))$. The [routing note, §2](routing.md)
details how these small encodings are maintained on arbitrary skew
intervals.

## 6. A fixed choice of signs gives a subquadratic schedule

Put $p_0=O(n/L)$ for the number of long slots on either axis,
$q_0=O(nL/b)$ for the other slots, counting public padding. Assume
$b\le n$ and $L\ge\sqrt b$ up to rounding. The capacities per
axis sum to $\widetilde O(n)$. The H–H rectangle lies entirely
in the first $p_0$ image rows of the **grid**. Starting from the
empty shape, each H step adds at most one row to the diagram,
so all those shapes have height at most $p_0$. Likewise the V–V
rectangle has width at most $p_0$ by the first domain columns.
These bounds explain the stable gathering in §1. In each equal-sign
rectangle the sum of minimum capacities is at most $p_0$ times
the capacity sum on the other axis. Thus (2) contributes
$\widetilde O(np_0^2)$ in addition to a boundary charge
$\widetilde O(\sqrt n)$ per cell. Opposite cells and the exchanges
to undo gathering also fit the boundary charge. Expanding the outer
chains costs $\widetilde O(n\sqrt n)$.

Writing $P_n(b)$ for the controlled action on a skew interval of
length at most $b$, the resulting recurrence, with absolute constants
on all recursive calls, is
$$
 F(n)\le O(n/b)\bigl(F(b)+P_n(b)\bigr)
 +\widetilde O\left(n^3/L^2+n^{5/2}L^2/b^2+n^{3/2}\right).    \tag{5}
$$
The right-hand side allows integer rounding and size envelopes.
With a direct $P_n(b)=\widetilde O(b^2)$ via adjacent switches,
$b\asymp n^{5/6},L\asymp n^{7/12}$ give $11/6$. The recursive
$F(b)$ term has strictly smaller exponent after substitution, so
the constant number of calls per block is harmless.

Alternatively set $b=\lfloor n/M\rfloor$ for a sufficiently large
fixed $M$, and $L=\lceil n^{1/8}\sqrt b\rceil$. Then both displayed
grid terms are $O_M(n^{7/4})$. The [fixed-seed routing argument](routing.md)
gives $P_n(b)=\widetilde O(n^{1/4} b^{3/2})$ jointly with (5).
Its §6 gives the coefficient slack and the uniform precision choice.
All orientation and shape operations here are additive work. There
is no polylogarithmic multiplier on the number of recursive calls.

## 7. Why change the signs again?

At $L=n^s$ and $b=n^\beta$, the two grid terms in (5) have powers
$3-2s$ and $5/2+2s-2\beta\ge1/2+2s$. The minimum of their maximum
is $7/4$. At the tempting $s=2/3,\beta=1$ the latter reaches $11/6$.
[An explicit family](../routing/grid-obstruction.md) has this large a sum
of free-list lengths on a legal history. This diagnoses one accounting
strategy. It gives no general circuit lower bound.

The [band construction](../routing/band-grid.md) changes the orientation
of an entire subgroup on a partially processed grid. It replaces
both costs in (5) and also changes the routing recursion. Sections
1–5 here supply its primitives. It has no dependence on the
$7/4$ optimization.

## 8. Checks

[The signed-grid reference](../../../experiments/double_pieri.py) and
[its tests](../../../tests/test_double_pieri.py) compare all choices of
characters on four margin schedules through size six with a direct
Fourier matrix. The [same-sign tests](../../../tests/test_signed_tile.py)
check (1), the mirror and leakage through size seven.
[Exterior tests](../../../tests/test_exterior_window.py) cover 3,712 columns
in both insertion conventions. [Exchange tests](../../../tests/test_strip_exchange.py)
compare (3) to direct skew Young action on 932 small blocks
(1,081 columns) and additional long ribbons. The
[regrouping tests](../../../tests/test_reordered_grid.py) reconstruct every
column on six full schedules through $S_5$, including the undoing
of the exchanges and the saved indices. The largest observed entry
error on these schedules was below $7\times10^{-16}$.

[Panel swaps](../../../tests/test_panel_swap.py) include the 61 paths of
$(4,3,2)/(2,1)$ and a check that omitting alternating phases fails.
[Routing controls](../../../tests/test_young_routing.py) trace labels through
all permutations through size eight and larger examples. These are
finite checks of identities and schedules. They do not implement
the shared coherent lookup, amplification or the complete recursive
circuit in elementary gates.
