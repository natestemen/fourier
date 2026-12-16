# Turning an open signed rectangle into one skew block exchange

15 December 2026. Research derivation for the
[open growth rectangle](../routing/band-grid.md). This gives an exact
factorization in a stable limit. It uses a **closed transform of the
pending bits**, two diagonal signs, and **one physical permutation**
on a larger skew Young representation. Its two extra sets of
tableau labels fit together in a single skew shape. The internal
growth histories disappear from the statement of the transform.

The larger tableau has very long nearly full vertical strips.
A new circuit would have to exploit their compact description.
Expanding that tableau into a word, or implementing the block
exchange by all its individual ribbon crossings, gives no exponent
improvement. Section 6 explains why the closed transforms can
nevertheless fit the recursive budget.

## 1. Statement

Take $p$ vertical runs of lengths $h_i$ and $q$ horizontal runs of
lengths $k_j$, indexed from one, with spectator positions already
removed. At the southwest and northeast vertices fix shapes $R,S$.
A path runs from southwest to northeast. In the growth grid it
removes vertical strips, in run order $p,\ldots,1$, and adds
horizontal strips in order $1,\ldots,q$. Initially all the removals
come first. Its valley is $\kappa$. The pending bit matrix $C$
has row and column sums $a_i,b_j$. The old strips have lengths
$h_i-a_i,k_j-b_j$. The output has all the additions first and the
full strip lengths. Call this open unitary $G$.

Choose a large integer $d$ and put $D=d+q$. Pad $S$ with zero rows.
Use the ordinary skew shape
$$
                (S+(p^D))/R .
$$
In this shape start with vertical **additions** of sizes
$D-h_p,\ldots,D-h_1$, followed by horizontal additions of sizes
$k_1,\ldots,k_q$. Call the physical block permutation moving all the
horizontal letters before all the vertical letters, preserving order
within each block, $B_D$. Use the usual normalized signed skew basis
on each run on both sides. This is a single matrix of a symmetric
group element in a skew representation. The order convention is
important because the vertical runs appear in reverse.

Define $J_{\rm in}$ as follows.

1. Simultaneously reverse both axes of $C$ and apply the
   [closed signed transform](../induction/two-dimensional.md) to it, with
   reversed margins and V,H characters respectively. Keep the two
   resulting chains of a common shape. The first grows by the
   reversed row totals, the second by the reversed column totals.
2. Encode the old chains and these two chains in the single skew
   chain by the map in §2. Give this chain the phase
   $$
       (-1)^{\sum_i a_i(h_i-1)+\nu_{\rm in}}.
   $$
   Here $\nu$ sums the **one-based physical row numbers** of every
   unoccupied row of every vertical strip in the lifted chain.
   Each vertical strip has just $h_i$ such vacancies.

$J_{\rm out}$ encodes the outgoing growth path by the same lift
with empty auxiliary shapes. Its phase is $(-1)^{\nu_{\rm out}}$.
Both maps are unitary changes of coordinates on the indicated
sectors. Then
$$
              \boxed{G=\lim_{d\to\infty}
                  J_{\rm out}^\dagger B_D J_{\rm in}.}       \tag{1}
$$
The matrix on the right is in the fixed, original boundary
coordinates. The finite-height identity without a limit is in
general false.

## 2. Complementary paths

At a grid vertex $(i,j)$, including index zero, let
$u=p-i,\ v=q-j$. Write $K$ for the ordinary growth shape there,
and let $Z$ be a second shape in the $u$-wide, $v$-high rectangle.
The second shape belongs to a growth grid running in reverse, on
the future hits. Lift the vertex to the following partition of
at most $D$ rows
$$
 \Phi_{ij}(K,Z)=
 \left(K_1+u,\ldots,K_{D-v}+u,\
              u-Z_v,\ldots,u-Z_1\right).                    \tag{2}
$$
Thus the lower portion is a rotated rectangle complement.
Pad $K,Z$ by zeros as needed. Take $d$ larger than all physical
sizes in the original problem. The initial $Z$ path starts empty,
grows by the first chain from the closed transform, then shrinks
by traversing the second chain backwards. The final $Z$ path is
identically empty.

For an upward edge $u$ increases by one. The vertical additions
of the lifted strip occupy precisely the complement of the removed
boxes of $K$ in the upper rows and the complement of the added
boxes of $Z$ in the lower rows. Their vacancy counts sum to $h_i$.
For a rightward edge $v$ decreases by one. The horizontal additions
in columns greater than $u$ are those of $K$ shifted by $u$.
Those in columns at most $u$ are the rotated removals of $Z$.
Their sizes sum to $k_j$. The separation by columns handles even
a row intersecting both portions.

Conversely a lifted shape at $(i,j)$ has its first $D-v$ rows of
length at least $u$. Indeed the final outer partition contains
$(p^D)$, and removing the remaining $i$ vertical and $v$ horizontal
strips backwards leaves at least this rectangle by interlacing.
The bottom $v$ rows have lengths at most $u$ because $R$ has at
most $d$ rows, and only $j$ horizontal and $u$ vertical strips
have been added. Thus (2) is invertible. The strip conditions give
the two component paths by taking the indicated complementary
row and column differences. On the initial frontier the lower
paths have arbitrary common final shape with the required margins.
The closed signed transform is onto those pairs. The inverse at
the last frontier has no remaining lower path.

Equivalently the dimension identity is the skew dual Cauchy identity
$$
 \sum_T s_{T/R}(x)s_{T'/S'}(y)
 =\prod_{i,j}(1+y_i x_j)
       \sum_\kappa s_{S/\kappa}(x)s_{R'/\kappa'}(y).
$$
The factorization needs the operator and its phases in addition to
this counting identity.

## 3. The sign of a complementary ribbon minor

We first convert the physical [ribbon exchange](../induction/two-dimensional.md)
to a minor on the *vacant* rows. Write $A,E$ for the smaller
and larger exterior partitions at a crossing. Before any shift,
put
$$
         x_m=E_m+1-m,\qquad y_m=A_m+1-m,\qquad 1\le m\le D.
$$
They interlace as $x_1\ge y_1\ge x_2\ge\cdots\ge y_D$.
A tie $x_m=y_m$ is an empty row with compulsory vacancy on both
sides. A tie $y_m=x_{m+1}$ is a vertical contact. It forces
occupation at row $m$ before exchange and row $m+1$ after it.
Delete both kinds of ties to obtain the free square Cauchy matrix
$L$. Restore each empty row as a $+1$ wire at the tied coordinate,
giving $\widehat L$. Coordinates are in increasing order. Let
$P,Q$ denote the input and output vacancy sets, specified by
the corresponding $y$ and $x$ labels. The physical matrix element is
$$
     (-1)^{\nu(P)+\nu(Q)}\det\widehat L[Q,P].                 \tag{3}
$$

Here is a sign check using the actual ribbon phases. Let $W$ be
the set of vertical contacts, $c=|W|$, $f$ the free dimension,
and $z$ the number of optional occupied sites. Write $I,J$ for
the occupied free output and input labels. The up-step sources
and targets are $W-1,W$ in physical contents, and the optional
high and low contents are $I-1,J$. With $[A<B]$ counting ordered
pairs satisfying the inequality, the exponent in the ribbon formula is
$$
 \binom{c+z}{2}-\binom z2+[W-1<W]+[I-1<W]+[W-1<J]
       \equiv c(z+1)+[I<W]+[W<J]\pmod2.
$$
At a contact there is one more free $y$ below it than free $x$.
Thus using all free labels in the last two counts gives $c(f-1)$.
Passing instead to free vacancies $Q_0,P_0$ reduces the exponent
to $[W<Q_0]+[W<P_0]$ modulo two, since both have size $f-z$.

The free Cauchy matrix has determinant $+1$ by strict interlacing
and the Cauchy determinant sign. Jacobi's complementary minor
identity adds the sums of the free ranks of $P_0,Q_0$. Restoring
the compulsory vacancy wires adds the counts of those wires below
the free vacancies, by cofactor expansion. The combined exponents
are precisely the ranks in the complete $D$-row lists. Counting
from the physical top instead of the bottom leaves their combined
parity unchanged. Compulsory vacancies occur twice at the same
row. This proves (3), including the case of zero free modes.

## 4. A ribbon splits into two star cells

At cell $(i,j)$ use the local growth notation
$$
 \begin{array}{cc}
   K & S_0\\ R_0 & T
 \end{array}
 \qquad
 \begin{array}{cc}
   \Theta & \Gamma\\ \Lambda & \Delta
 \end{array}
$$
for the upper and lower shapes respectively. The second grid
runs in reverse, so its **forward** growth cell has old corner
$\Delta$, neighbors $\Gamma,\Lambda$ in the V,H directions,
and new corner $\Theta$. The lifted panel exchanges the NW
vertex for the SE vertex with SW and NE fixed.

Apply (3) with $A=\Phi_{i,j-1}(R_0,\Lambda)$ and
$E=\Phi_{i-1,j}(S_0,\Gamma)$. Subtract $u+1$ from both lists.
The upper $x$ and $y$ coordinates are exactly
$$
           X_m=(S_0)_m+1-m,\qquad Y_m=(R_0)_m-m
$$
on $d+j$ and $d+j-1$ rows. In the remaining rows the coordinates
are $-D-Y'_t$ and $-D-X'_t$ respectively, with $t=D+1-m$ and
$$
           X'_t=\Lambda_t+1-t,\qquad Y'_t=\Gamma_t-t .
$$
These lists have $v+1$ and $v$ entries before cancellation.
The extra upper zero padding is a string of vertical contacts
and cancels out. The two sets of free labels separate by distance
$D+O(1)$ at fixed original data.

Write $[U\ \alpha]$ and $[V\ \beta]$ for the usual two
[star interlacing matrices](../induction/exterior-lemma.md), with finite
columns first and positive star columns last. For now omit all
ties. Order lower labels first and reverse their reflected order
on both sides, so they are increasing in the primed coordinates.
The square matrix tends to
$$
          \begin{pmatrix}
            V^{\mathsf T} & 0\\
            \alpha\beta^{\mathsf T} & U
          \end{pmatrix}.                                     \tag{4}
$$
To check this, use the square Cauchy form
$\ell_{xy}=a_x b_y/(x-y)$, with
$a_x^2=\prod_{y}|x-y|/\prod_{z\ne x}|x-z|$ over the opposite
and same lists, and the analogous expression for $b_y^2$.
The upper lists have one more $x$ than $y$, the lower lists
one more $y$ than $x$. The distant factors in $a_x,b_y$ thus
contribute $\sqrt D,1/\sqrt D$ above and $1/\sqrt D,\sqrt D$
below. Same-group denominators give the finite Cauchy blocks,
with reflection and transposition cancelling the two sign
changes below. In the lower-to-upper channel the numerator
contributes $D$ and the denominator is $D+O(1)$. The opposite
channel tends to zero. Restoring the empty-row wires gives
the same formula with the forced coordinates of each star cell
and zero star weights on those wires.

Suppose that, before crossing, the upper vertical edge has $a$
vacancies and the lower vertical edge $b+s$. After crossing
they have $a+s,b$. These counts include any compulsory vacancies.
By the zero block and the rank-one off-diagonal block, every
nonzero minor has $s=0$ or $1$. This is exactly a pending bit.
In either case $a+b+s=h_i$. Let the finite upper selections be
$P,Q$ and the lower selections in the reversed growth direction
$P',Q'$. In (4) the row order is $P',Q$ and the column order
$Q',P$. For $s=0$ the minor is a product. For $s=1$ it is the
product of the determinant with $\beta^{\mathsf T}$ appended
as the last lower row and the determinant with $\alpha$ inserted
as the first upper column. Moving $\alpha$ last contributes
$(-1)^{sa}$. Reversing the lower orders used to form (4)
contributes $(-1)^{\binom{b+s}2+\binom b2}=(-1)^{sb}$.
Together these give
$$
                          (-1)^{s(h_i-1)} .
$$
Consequently, up to the displayed signs, the limiting lifted
crossing performs the **inverse lower star cell**, exposing one
bit, followed by the **forward upper star cell** consuming it.
The formula includes both possible bit values with no
postselection. All phases use the stars-last signed convention.

## 5. Cancellation over the entire square and finite height

Factor the physical block exchange into the chosen order of
ribbon crossings for the proof. The vacancy phases in (3)
telescope along every V run. The remaining bit phase multiplies
to $(-1)^{\sum_i a_i(h_i-1)}$. In the lower diagram the
crossing order is a reverse linear extension of the reversed
closed grid. Its inverse cells undo exactly the closed transform
in $J_{\rm in}$. More explicitly, after keeping the exposed
bits temporarily, an upper cell only needs its bit and the
upper frontier. It commutes past all later lower inverse cells
on the other bits and lower frontier. Thus all the lower
inverses can be collected before all the upper cells. The
phases depending on individual bits can be collected there
too, where their product is known from the original margins.
This proves (1) by unitary cancellation. No invocation of an
unbounded success projection or multiplication by the number
of internal histories is involved.

Here is a conservative operator error bound. Let
$m=2+|R|+|S|+p+q+\sum h_i+\sum k_j$. All uncancelled coordinates
in a group, after its translation or reflection, are $O(m)$
and there are $O(m)$ of them. Each distant factor divided by
its leading power is $1+O(m/D)$, so for $D$ above a sufficiently
large constant times $m^2$ the nonzero limiting entries change
by relative $O(m^2/D)$. The vanishing block has entries
$O(m^2/D^2)$. Indeed the two residual finite-column weights
are $O(m)$ each by normalization of their Cauchy columns and
the fact that the squared star weights sum to one. Forced
wires are exact. Bounding spectral error by dimension times
maximum entry error gives $O(m^3/D)$. Exterior lifting on the
vacancies costs another factor at most $m$ by telescoping the
tensor power. The whole operator error is therefore at most
$O(pq\,m^4/D)$ by the unitary hybrid over the cells, uniformly
over all legal controls. A polynomial height in $m$ and inverse
error suffices. The **bit length** of that height is logarithmic.
The number of letters in the literal skew word need not be.

## 6. What a fast implementation still needs

For a balanced square with $p,q=O(r)$ and total actual size
$O(r^2)$, the lifted **boundary** fits in $\widetilde O(r^2)$:
record the $h_i$ missing row indices in each V step and the
$k_j$ actual boxes of each H step. Their unions and complements
can be recovered by sorted joins using the row and column splits
in §2. No scan of $D$ rows is required for the lift or the
diagonal phases. The horizontal records include the shifted
upper boxes and the rotated reverse-grid boxes below. The
vertical records similarly concatenate the upper and reflected
lower row lists. The outer shape is stored by $S,p,D$.
The input and output recodings are reversible using these
same formulas.

The closed transform acts only on the hits. For fixed margins
of total $t$, prepare the normalized signed permutation orbit of
that matrix, apply $F(t)$ and compress both signed output paths,
as in [the signed-grid construction](../induction/two-dimensional.md).
Margins are recovered from the output lengths. One must avoid
paying for a width-$w$ Fourier call for each of $O(M^2)$ band
pairs. Within a whole **oriented class-pair** of the band schedule
the following grouping addresses this issue.

* First compress the two entire incident class edges and all the
  still-internal hit tables together, keeping exterior assignments
  fixed. This uses one signed shuffle per run, ordered old first
  and then by partner position. The factorization of that shuffle
  in [§3 of the grid note](../routing/band-grid.md) is identical to
  feeding the pairs successively. Future incidences enter earlier
  pairs only through their margins. All closed transforms may
  therefore be applied before processing this class-pair. The
  inverse shuffles on the outer boundary are applied at the end.
* Use classes $2^{l-1}<t\le 2^l$, with the zero branch inactive.
  At most $2n/2^l$ tables need a transform of that cap, since their
  hits are disjoint. Use either that many slots or the public
  number of pairs, whichever is smaller. Truncate the last cap
  at $w$. Compact by stable sorting. Restore the placement and
  uncompute all bin controls from output chain lengths **before**
  the lifted exchanges. The reversed order on each hit table is
  a convention for $J_{\rm in}$ and does not reverse any external
  assignment.
* With a common top-level logarithmic factor and a trial induction
  $F(t)\le A t^\rho$, $\rho>1$, the total cost of these child
  calls is at most $O_\rho(A n w^{\rho-1})$ per class-pair.
  This is geometric slack $O_\rho(M^{1-\rho})$ at full scale.
  The constant does not grow with $M$. A separate direct-sum
  call for every possible exact $t$ would lose this estimate.
  The orbit shuffles and strip conversions can be arranged by
  padded caps as well. For a transform of cap $T$ group its
  nonempty runs by dyadic length $H$ using $O(T/H)$ slots per
  scale and side. The [batched conversion](../induction/skew-calendar.md)
  then costs $\widetilde O(T^{5/4})$. Ordinary scans of the
  original tables and their run headers are charged separately
  at the public class-pair sizes.

This argument applies to a fixed orientation stage with a
disjoint set of pending hits. An application inside a virtual
routing recursion must establish the corresponding cap and
call counts for that recursion separately.

What remains is a subcubic implementation of **one skew block
permutation on this compressed signed sector**, with cost depending
on the vacancy counts and only polylogarithmically on $D$. The
ordinary tableau action on all $pD-\sum h_i+\sum k_j$ letters
does not have that property. The case $R=S=\varnothing$ also
shows why the closed transform should be charged explicitly.
In that case the desired grid itself is a closed signed transform.

## 7. Checks

The [dense calculation](../../../experiments/square_duality.py) constructs
the lifted skew chains independently of the original open
grid. It evaluates ordinary finite-height ribbon exchanges, or
takes the leading powers in the individual square-Cauchy residues
without applying the two-star identity. The [tests](../../../tests/test_square_duality.py)
cover all columns of a nonempty $3\times3$ example of dimension
82, asymmetric rectangles, empty and masked runs, unequal
margins and three sweep schedules. The $3\times3$ limiting
calculation has maximum entry discrepancy below $5\cdot10^{-16}$
in the reference run. Dropping the signs fails. In a 19-dimensional
$2\times2$ example the finite-height operator errors for
$d=8,32,128$ are about $0.2581,0.0746,0.0195$, respectively.

    .venv/bin/python -m pytest -q tests/test_square_duality.py
