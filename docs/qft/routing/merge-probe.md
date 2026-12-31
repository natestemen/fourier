# A two-column test for different endpoint bases

Return to the [ten channels](merge-algebra.md) on four margins
$(2,1)$. The earlier eigenvalue test requires the **same** basis
at both ends. Here the two bases can differ, can depend on $g$,
and can independently mix every degeneracy of their respective
reference operators. There is an obstruction at **large** coupling
on the final gate. It comes from examining just two columns.

Write $J(g)$ for the [central cell](merge-fusion.md) in ordinary
corner coordinates, $H$ for the hit, $K$ for the transposition sum,
and $K_0$ for its equal-hit part. Let $X$ be the ordinary
[crossed transform](../recoupling/square-recoupling.md), so
$X K X^\dagger$ is diagonal in total-shape coordinates. Define
$A$ to be the joint decomposition by $(H,K_0)$, and $B$ the
decomposition by the eigenvalues of $X K X^\dagger$. Allow
$$
 \mathcal E_{L,R}=
 \left\{ D_L \Pi_L^\dagger (\textstyle\bigwedge^2 U)\Pi_R D_R \right\}.
$$
Here $U$ is any unitary on five sites, $\Pi_L,\Pi_R$ are arbitrary
bijections between ten channel labels and ten site pairs, and
$D_L,D_R$ are arbitrary unitaries within the blocks of $L,R$.
In particular all independent phases are free. At the low end
$B$ even allows mixing distinct total shapes of equal content.

**Results.** With $e_6=8\binom{7}2e^{-\pi g}$, the
[large-coupling comparison](merge-six.md) implies
$$
 \boxed{\operatorname{dist}_{\mathrm{op}}(J(g),\mathcal E_{A,A})
       \ \ge\ 1/20-24e_6 .}                                       \tag{1}
$$
This is greater than $0.0359$ at $g=4$ and $0.0493$ at $g=5$.
For the mixed endpoint convention we also obtain
$$
 \operatorname{dist}_{\mathrm{op}}(X,\mathcal E_{B,A})\ge 1/20,
 \qquad XJ(g)\notin\mathcal E_{B,A}
 \quad\text{outside a discrete set of real }g.                  \tag{2}
$$
There is no uniform lower bound in the second statement as $g$
grows. Changing the output coordinates by the whole crossed
transform is a substantive operation.

This test leaves open different isometries into larger spaces,
mixing of nondegenerate reference channels, and products of
several such transforms. Even [padding with empty sites](#5-does-padding-the-two-particle-code-help)
forces a spectator in the limit. The [marked-cell circuit](merge-marked.md)
gets around this restriction using the ordinary crossed transform
and separate corrections on the copy spaces. There is no exponent
bound here on the unrestricted QFT.

## 1. Which two columns matter?

Use zero-based indices ordered by hit
$(0,1,1,1,1,2,2,2,2,3)$, then by equal-hit energy
$(0,-2,0,0,2,-2,0,0,2,0)$. The only two-dimensional blocks of
$A$ are $(2,3)$ and $(6,7)$. In a choice of these bases the two
unit vectors at $K$-eigenvalues $5,-5$ are
$$
 \begin{split}
 p&=(6,5,-3,-3,9,5,3,3,9,6)^\mathsf{T}/\sqrt{320},\\
 q&=(-6,9,-3,-3,5,-9,-3,-3,-5,6)^\mathsf{T}/\sqrt{320}.
 \end{split}                                                     \tag{3}
$$
They are the two singleton columns of $X^\dagger$ at shapes
$(4,2)$ and $(2,2,1,1)$. To check these entries, send the three
unnormalized neighbors of the first extreme in the
[active summand](merge-algebra.md#2-an-eight-dimensional-active-summand)
to $\tfrac32(e_1,-e_2-e_3,e_4)$, and those of the other to
$\tfrac32(e_5,e_6+e_7,e_8)$. The two antisymmetric differences
are killed by $K$. The displayed vectors then solve the two
simple eigenvalue equations. The [tests](../../../tests/test_merge_probe.py)
verify this construction in rational arithmetic and compare
it with a separate crossed coefficient calculation.

In ordinary corner coordinates all four local input couplings
have multiplicity one. The [six-coupling comparison](merge-six.md)
therefore gives two distinct input columns of $J(g)$ within
$24e_6$ in **joint operator norm** of $p,q$, up to column phases.
Indeed in the $XJ$ coordinates the two singleton total shapes
can only receive a phase after the limiting permutation of
channels. A common change of corner coordinates by an $A$-rotation
is harmless on the **output** of this comparison.

Both selected inputs must be singleton $A$-blocks whenever
$24e_6<1/20$. To see this, the two ordinary corner lines at
$(H,K_0)=(1,0)$ differ by interchanging the shapes $(2)$ and
$(1,1)$ of the two off-diagonal corners. Inversion of the
permutation exchanges the lines. At $(2,0)$ the two diagonal
corners differ in the same way. Exchange both halves and
invert to exchange those lines. These symmetries preserve
$H,K$ and hence $J$. On multiplicity coordinates they act
after the corresponding permutation of the four identical
external factors has been removed. Each simple $K$-eigenline
is preserved, so the two amplitudes in each such doublet have
equal moduli, at most $1/\sqrt 2$, in either row of $XJ$ under
consideration. This excludes concentration on one coordinate
of a doublet. For $24e_6\ge1/20$ the bound in (1) is vacuous.

It now suffices for both quantitative claims to bound the
distance of the two-column isometry $(p,q)$, after an arbitrary
$A$-rotation and labeling, from two distinct columns of an
exterior square. Independent column phases do not affect the
following two tests. They can be absorbed into the single-site
phases of the two distinct pairs.

## 2. Two perpendicular planes or two planes sharing a line

Write $x,y$ for the transformed columns in site-pair coordinates.
For a vector $z$ on these coordinates, consider every quadruple
$i<j<k<l$ and form
$$
      a=|z_{ij}z_{kl}|,\quad b=|z_{ik}z_{jl}|,\quad
      c=|z_{il}z_{jk}|.
$$
Let $D(z)$ be the maximum of zero and $2\max(a,b,c)-a-b-c$ over
the quadruples. Any simple bivector has $D(z)=0$ by the
Plücker relation. On the unit ball $D$ is 1-Lipschitz.
Indeed take absolute values of coordinates first, a contraction.
Each signed sum of three products on the six distinct entries has
gradient of norm at most one there.

* **Shared site.** Any linear combination of the two ideal columns
  is simple, since it has a common factor. Test $D(ax+by)$ for
  normalized coefficients proportional to
  $(1,0),(0,1),(1,\pm1),(2,\pm1),(1,\pm2)$.
* **Disjoint sites.** Both columns are simple. In addition for
  the occupation projector $N_i$ onto pairs containing site $i$,
  $\langle x,N_i y\rangle$ vanishes on the ideal pair. Indeed
  $N_i$ is the sum of one-site projectors on the two particles
  and can change only one occupied orbital in the underlying
  orthonormal orbital basis. The magnitude of this off-diagonal
  entry is bounded by the distance of the pair from an ideal one.
  Subtract $I/2$ from $N_i$ and telescope the two isometries,
  paying twice the norm $1/2$.

Take the maximum over the tests in each case and then the smaller
of the two maxima. This is a lower bound in operator norm. All
tests are unaffected by a common diagonal rephasing of $x,y$.

## 3. A certificate over all rotations

On each doublet in (3) the two columns are proportional.
After a common diagonal rephasing the possible doublet entries
are exactly the two real rotations
$$
 f(t)=3\left(\frac{1+2t-t^2}{1+t^2},
             \frac{1-2t-t^2}{1+t^2}\right).
$$
In the raw numerators of (3) use $-f(t)$ for both entries on
the first doublet and $f(u),-f(u)$ for the second. Allowing
interchange of the labels covers all possibilities for
$t,u\in[0,\sqrt 2-1]$. We certify the larger square $[0,1/2]^2$.
The two-column isometry is Lipschitz with constant
$12/\sqrt{320}<216/320$ in the maximum parameter distance.
Indeed the two input directions $(1,1),(1,-1)$ are orthogonal
and $\|f'(t)\|\le 2\sqrt{18}$.

The [integer verifier](../../../experiments/merge_probe.py)
visits $10!/5!=30240$ labelings, modulo site permutations.
For each next channel choose just the smallest edge of each
orbit of the pointwise stabilizer of earlier choices. At a
square of radius $1/w$ in the maximum norm evaluate §2 at its
rational midpoint. If the lower bound is at least
$(16+216/w)/320$, the entire square has distance at least
$16/320$. Otherwise bisect both coordinates for that assignment.
The table gives the counts of assignment-square pairs visited.

| $w$ | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|---:|
| Pairs | 30240 | 63344 | 23520 | 4304 | 1424 | 384 |

Nothing remains at the last level. All arithmetic is integral
after clearing the factors $320$, the two rational denominators
squared and the coefficient normalizations $1,2,5$. Without
doublet rotations, $t=u=0$ gives the simpler lower bound
$18/320$. This proves the quantitative claims by the triangle
inequality.

## 4. Projective slopes at finite coupling

For the second part of (2) use the two rows
$\sqrt{320}(p,q)^\mathsf T J(g)$ on corner coordinates.
Regard each of their ten columns as a vector $r_a\in\mathbb C^2$.
Only their directions and inner products at each coordinate
will be used. The two doubled pairs still have equal vectors
within each pair since the two antisymmetric differences are
stationary under $J(g)$. A doublet rotation simply distributes
one vector over two coordinates with squared scale factors
summing to two. The two low-side phases have no effect on
vanishing of the identities below.

**Disjoint case.** For a fixed labeling, write $n_a\in\{0,1\}^5$
for the incidence vector of the edge assigned to channel $a$.
Before doublet rotations put
$$
    b(g)=\sum_a n_a\,\overline{(r_a)_1}(r_a)_2 .
$$
The occupation test requires $b(g)$ to lie in the fixed complex
span of $n_2-n_3,n_6-n_7$. Rotation can only change the two
coefficients in this span. At $g=0$ none of the labelings pass
even this relaxation. One can check by the Gram determinant of
the two differences and $b(0)$, dropping the second difference
if the two are proportional. By [real analyticity](merge-algebra.md#3-a-spectral-test-on-the-final-gate)
each labeling can pass only on a discrete set.

**Shared case.** Outside a discrete set the directions of the
eight distinct vectors are all different, by the first-order
calculation below. The two ideal rows would be $u\wedge v$ and
$u\wedge w$. At most two edges can vanish after the rotations,
since only the two doubled pairs can be split. If $u_i=0$ then
$(v_i,w_i)$ must be nonzero, or four edges vanish. At most
two vertices can have $u_i=0$ because all edges between them
vanish. This leaves at least three parallel nonzero edges at
$i$, impossible. Thus all $u_i$ are nonzero. The edge directions
are the directions of differences between the five points
$$
                       z_i=(v_i/u_i,w_i/u_i).
$$
If two points coincide, edges from them to each of the three
remaining points form three disjoint pairs of parallel nonzero
edges. A third coincident point would give three zero edges.
This contradicts the bound of two repeated pairs. Hence no
edge vanishes, and all direction tests are independent of the
splitting amplitudes.

Write $[a,b]=\det(r_a,r_b)$. For any $i<j<k<l$ with edges
$a=ij,b=ik,c=il,d=jk,e=kl,f=jl$, these directions must satisfy
$$
          [a,d][b,e][c,f]=[b,d][c,e][a,f].                       \tag{4}
$$
Indeed write $z_j-z_i=\alpha r_a$, $z_k-z_i=\beta r_b$,
$z_l-z_i=\chi r_c$. Taking the determinant of the first two
differences against $r_d$ yields $\alpha[a,d]=\beta[b,d]$.
Cycle the other two relations and multiply. Every edge enters
each side once, so all nonzero scalings cancel.

To check (4) exactly at first order, write $P=\sqrt{320}p$,
$Q=\sqrt{320}q$ and $L_{ij}=-4\operatorname{sgn}(H_i-H_j)K_{ij}$.
The real parts of the derivatives of the two rows at zero are
$\tfrac\pi8 P^\mathsf{T} L,\tfrac\pi8 Q^\mathsf{T} L$ by the
[linear response formula](merge-algebra.md#3-a-spectral-test-on-the-final-gate).
All entries at zero are real. Thus for each polynomial identity
one can use constant and linear coefficients of integer rows
$P^\mathsf{T}(I+tL),Q^\mathsf{T}(I+tL)$ to test its constant
value and real derivative. Only the two doubled pairs have
both coefficients of their determinant zero. Of the 30240
labelings, 288 satisfy (4) at zero on all five quadruples.
None of these pass the derivative tests on all five. Analyticity
therefore proves (2).

The obstruction concerns the two-orbital description even
after free endpoint rotations within the stated blocks. The
[marked-box construction](../marks/box-balanced.md) for the
ordinary crossed transform uses extra intermediate labels and
projections. This suggests allowing those extra labels at
both ends of the scattering problem.

## 5. Does padding the two-particle code help?

One can add empty sites and encode the ten labels at each end
as any ten distinct site pairs. Allow different input and output
codes, with arbitrary $A$-rotations as in (1). Require clean
output, charging leakage from the chosen pairs in operator norm.

**Padding test.** In an exact large-$g$ limit, the six singleton
columns below must all be supported on the same star of at least
eight edges. In particular any sequence of these circuits with
at most ten sites has error bounded away from zero as $g$ grows.
The same conclusion holds with arbitrarily many sites if the
output code has maximum degree at most seven. A star is a
spectator orbital and a one-particle space on its leaves.

Here an exact limit means the code implements a limit point of
$J(g)$ along $g\to\infty$. For fixed size, compactness gives the
error assertion once exact limits are excluded. Even with
unbounded padding, at most twenty sites occur in each code.
Restrict the matrix of $U$ to those rows and columns and pass to
a limit of these contractions. A contraction admits a finite
unitary dilation by completing its columns to an orthonormal
frame with extra rows. Its exterior square has the same selected
minors. If the selected submatrix is unitary, leakage is zero.
Thus the compactness argument also applies with unbounded padding.

### Six columns of the limiting gate

Besides the simple $K$-eigenvalues $\pm5$, four more total shapes
have multiplicity one. They are $(4,1,1),(3,3)$ and their
transposes. The comparison used in §1 applies individually to
all six shapes. The symmetry argument in §1 extends because both
inversion and half exchange preserve each total shape, so each
of these lines is invariant. Thus six distinct singleton inputs
go to the six corresponding columns of $X^\dagger$ up to phases.
A common output $A$-rotation remains free.

The following are their squared amplitudes summed in the eight
$A$-blocks from §1, **before** any split of the two doublets.
The two doublet entries are the third and sixth.

| Shape | Divide by | Numerators in block order |
|---|---:|---|
| $(4,2)$ | 320 | 36, 25, 18, 81, 25, 18, 81, 36 |
| $(4,1,1)$ | 32 | 4, 1, 2, 9, 1, 2, 9, 4 |
| $(3,3)$ | 64 | 4, 1, 18, 9, 1, 18, 9, 4 |

Transpose reverses each row. To reproduce the table exactly,
take the identity permutation and project on the chosen
standard lines of the two position groups as in the
[permutation calculation](merge-algebra.md#2-an-eight-dimensional-active-summand).
On the identity this also projects the corresponding value
lines. Separate the eigenvalues of $K$ by polynomial
projections. At $\pm3$ resolve the remaining two shapes with
the sum of all three-cycles. Its eigenvalues are $4,-8$ since
the sum of squares of Jucys–Murphy elements equals that class
sum plus $15I$. Project onto hit and then onto $K_0$ at
$-2,0,2$. Dividing each resulting squared norm by the original
total-shape projection norm gives the table. The
[certificate](../../../experiments/merge_probe.py) uses integer
vectors and rational ratios.

Every one of these six columns is orthogonal to both dark
lines, since its $K$-eigenvalue is nonzero. Their restrictions
to each doublet are therefore parallel. Splitting a doublet
multiplies that entry in all rows by the same two nonnegative
weights summing to one. In particular all six columns have
exactly the same nonzero edge support $F$, with 8, 9 or 10
edges. Moreover the entrywise squared ratios of any two
columns on $F$ **cannot** consist of a reciprocal pair of
numbers. A split only repeats ratios from the table. Direct
division of the fifteen pairs of rows gives either at least
three distinct values or two whose product differs from one.

### Restricting the support graph

The nonzero edges of a simple bivector form a complete
multipartite graph after removing isolated sites. Indeed for
$u\wedge v$, delete zero coordinate pairs $(u_i,v_i)$, then
group the remaining pairs by projective direction. A minor
is nonzero exactly between distinct groups. If $F$ uses at
most five vertices, the two tests of §§2–3 still apply.
Include zero coordinates on absent edges and complete to all
ten pairs on five sites. The disjoint occupation test and the
shared Plücker test depend only on the nonzero coordinates.

For more than five vertices the possible lists of part sizes
are
$$
 (1,8),(1,9),(1,10),\quad (1,1,4),\quad
 (2,4),(2,5),\quad (3,3).
$$
This finite list follows from $8\le\sum_{i<j}n_i n_j\le10$
and $\sum n_i\le11$, since the support is connected.

In the **full** ten-edge output code, all edges of $F$ have
the same unordered pair of endpoint degrees. Indeed the
unitary maps the input code projector to the output projector.
Partial trace in antisymmetric tensor coordinates gives half
the diagonal matrix of degrees at each end, conjugated by $U$.
Each nonzero single-particle entry preserves degree, hence a
nonzero minor preserves the degree pair. Apply this to one
of the six input edges. This excludes $(1,1,4)$ immediately.
One spare edge leaves a vertex of degree two, whereas the two
singleton parts are adjacent and both have degree at least five.

For $(2,t)$ with $t=4,5$, each of the six planes is the sum
of a line on the two sites and a line on the $t$ sites. This
follows by choosing the two directions of the multipartite
graph as a basis. Any two planes are spanned by pairs from the
same orthonormal list of orbitals. Their projectors commute,
so their lines on each part are either equal or orthogonal.
Two of the six must share the line on the $t$ sites. Their
two-site lines are then orthogonal. The squared magnitudes
of two orthogonal unit vectors in two coordinates are
interchanged, so the entrywise squared ratios of these columns
consist of a reciprocal pair. This contradicts the table.

For $(3,3)$ the two magnitude arrays of $p,q$ are positive
rank-one three-by-three matrices. Thus their ratio is also
rank one. Its values $5/9,1,9/5$ have counts $2,5,2$.
Taking logarithms gives an additive array of row plus column
labels. Neither side can be constant since the counts are
not multiples of three. Each side therefore has exactly two
values, since $a$ distinct real row values and $b$ column
values yield at least $a+b-1$ distinct sums. The extreme
counts force multiplicities $(2,1)$ and $(1,2)$ up to exchange.
Thus the ratio array has a two-by-two constant middle block,
beside a two-by-one extreme block and above a one-by-two
opposite extreme block after reordering. In $p$ the entries on
each extreme block have the same magnitude by the table.
Rank one forces all four middle entries to have equal magnitude.
This is impossible. Among the five ratio-one positions the
raw squared weights are $36,36,18,z,18-z$ with $0<z<18$.

Only stars remain. Their at least eight leaves must have equal
degree in the output code and thus degree one, since at most
two extra edges are available. With at most ten sites, an
eight-leaf star leaves at most one unused site and cannot
accommodate two more edges. A nine-leaf star has no unused
site. This proves the padding test. It motivates encodings
where a channel is a superposition of pairs, or a circuit with
more than one layer and a change of coordinates between layers.
