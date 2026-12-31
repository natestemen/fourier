# All marked types at balance with any fixed number of holes

Take the [signed flow](merge-flow.md) at $p=k$, in the
parity-twisted partial-matching coordinates. Let $H$ be any
fixed nonnegative integer.

**Proposed bound.** The columns for $0\le h\le H$ initially
unmatched sources have a clean circuit costing
$\widetilde O_H(k)$ gates. This includes all compatible marked
types, both carriers, coherent superpositions of the input
ranks, and every output rank. The signs are those of the same
degree polar. A circuit for the inverse on its image follows by
taking the adjoint. The bound includes conversion back to the
physical permutation. No shape labels are supplied.

The [one-hole construction](merge-angular.md) needed to correct
a pair of swaps choosing a common edge in a random subset.
For more holes, coincident choices can form many different
patterns. We eliminate all their corrections by **polynomial
interpolation in the reciprocal size of the subset with holes**.
A separate content product gives the normalization for arbitrary
added strips, including those with some boxes on the first row
and others below it. This extends the [first-row construction](merge-holes.md).
It does not extend the uniform cost bound to $H$ growing with $k$.

## 1. Two triangular systems

Set $n=k-h$, $z=k+h$. Use bounded-size synthesis for $k\le 10H+10$.
In the proof, let $\lambda\vdash n$ be the internal permutation
type and let $\alpha,\beta\vdash k$ be the two marked types.
Both add horizontal strips of size $h$ to $\lambda$. All shapes
are after parity twist. Write $U_h$ for the desired columns,
$P_{<h}=\sum_{j<h}U_jU_j^\dagger$, and
$$
 D_{h,l}(y,x)=\mathbf1_{y\subseteq x,\ |y|=n-l}/\sqrt{(n)_l},
 \qquad E_h=\sum_{l=0}^n(-1)^lD_{h,l}
$$
on $|x|=n$, with falling products $(n)_l$. The levels $l$ of the
sum are in orthogonal output registers determined by the output
matching itself. These are the columns of $Z^{-\mathsf T}$ by
Boolean inversion of the incidence matrix at $p=k$.
By [reverse triangularity](merge-holes.md#1-a-second-triangular-factorization),
$$
            (I-P_{<h})E_h=U_h F_h,\qquad
             F_h=(B_n^\dagger B_n)^{-1/2}.                    \tag{1}
$$
Here $B_n$ is the forward degree-$n$ projected block in the
signed flow. Its Gram is scalar at $\lambda,\alpha,\beta$.

Use $c(x)$ for the content of a box. We claim the exact formula
$$
 \begin{aligned}
 g(\rho,\lambda)&=\frac{\prod_{x\in\rho/\lambda}(z-c(x))}{(z)_h},\\
 F_h&=\sqrt{\frac{(k)_h}{(z)_h}\,
     \frac{C_{z,n}(\lambda)}{g(\alpha,\lambda)g(\beta,\lambda)}},
 \qquad C_{z,n}(\lambda)=\prod_{i\ge1}
                              \frac{z+i}{z+i-\lambda_i}.
 \end{aligned}                                                  \tag{2}
$$
Indeed, at fixed masks the forward incidence column is
$\sqrt{(z)_h/(k)_h}$ times the normalized coarse completion,
and its highest-rank projection contributes $C_{z,n}^{-1/2}$
by the [complete matching formula](frame-algebraic.md#1-the-highest-rank-is-a-joint-kernel).
The remaining map on each side is the mask intertwiner $J$ of
[the degree construction](merge-flow.md#3-why-the-copy-signs-really-can-be-matched).
Thus it remains to prove that $J^\dagger J$ acts by $g$.

## 2. Gram of the mask intertwiner

The domain of $J$ is the induction of $[\lambda]$ on $n$
occupied slots and the trivial representation on the $h$ holes.
At a fixed mask it puts the holes first after the $k$ unmarked
slots, giving a symmetric prefix of size $z$, then appends the
straight lower tableau $\lambda$. Other masks use actual
permutations of marked slots.

Take two masks differing by $d$ replacements. Transport between
them by exchanging $d$ holes with $d$ occupied slots. The overlap
on the latter slots is
$$
                  \frac{(-1)^d}{\binom zd}\,P_{\rm sym},       \tag{3}
$$
where $P_{\rm sym}$ averages their permutations. Indeed the
exchange intertwines their permutations with permutations of
the chosen holes, which are trivial on the fixed prefix.
Arrange the $d$ occupied slots first in the suffix. Only the
straight symmetric prefix $(d)$ of that suffix can contribute,
so every later tableau step is a spectator. The remaining
matrix element is between two copies of the two-row line
$(z,d)$ with a symmetric prefix of length $z$. For completeness,
its spherical value $a_j$ at distance $j$ on the $d$-subsets
has $a_0=1$. Summing over extensions of a $(d-1)$-subset
annihilates the line by Pieri, so
$(j+1)a_j+(z-j)a_{j+1}=0$. This proves (3). Equivalently
the block between masks sums over the $d!$ bijections between
the vacated and acquired slots with coefficient $(-1)^d/(z)_d$.

Now order the occupied slots before the holes in the **domain**.
Write $J_{n+i}=\sum_{a<n+i}(a,n+i)$ for the ordinary
Jucys–Murphy elements in these coordinates. The operator
$$
                    \prod_{i=1}^h(z-J_{n+i})/(z)_h             \tag{4}
$$
with the denominator applied once gives precisely these blocks
by right multiplication on the induced module. This is well
defined because the numerator is symmetric in the last $h$
JM elements and commutes with both subgroups. Equivalently it
is the quotient of the two central content products at sizes
$k$ and $n$, whose denominators are invertible for this $z$.

Here is a direct count. The product expansion inserts a hole
label either as a singleton with factor $z$ or after an earlier
letter with factor $-1$. Each resulting permutation has at most
one old letter in each cycle and is obtained once. For the
specified mask change and bijection, fix the $d$ directed links
from moved old letters to the holes replacing them, using the
convention of images of the old slots. Start with the $d$
two-cycles on those pairs, of weight $(-1)^d$. Insert each
remaining hole either as a singleton or after one of the
already present holes. Insertion after an old letter would
change a prescribed image. Summing over insertions therefore
gives $(z-d)_{h-d}$. This count uses the freedom to order
the hole labels differently, or equivalently to delete them
in reverse order while preserving the prescribed links.
All other old letters are fixed. After division by $(z)_h$
the coefficient agrees with (3). Taking the joint JM
eigenvalues in (4) now gives exactly $g(\rho,\lambda)$.

## 3. Centering all holes at once

On the left marked action use the
[dyadic subset test](merge-limit.md#3-a-balanced-physical-circuit-with-one-sign-spectator)
with parameters $k,k$ to estimate $k/(k+1-\alpha_1)$.
Let $s\in[1,k]$ be a good estimate within fixed factors.
Since $h\le H$, both $n/(n+1-\lambda_1)$ and
$C_{z,n}(\lambda)$ are $\Theta_H(s)$. For the latter use the
first-row factor in (2) and bound the log of the remaining
product by $2n/z$. All estimates below concern the entire
good sector for this $s$.

On either axis at internal size $w$ use the following multiplier
in the induced coordinates, with occupied positions first.
$$
             W_w=\prod_{i=1}^h
            \left(1+s^{-1/2}-\frac{J_{w+i}}{w+h}\right).        \tag{5}
$$
The same induced-module convention as in (4) is used.
For an addition in the first row of the global input,
$1-c(x)/z=\Theta_H(1/s)$ and the factor of $W_n$
is $\Theta_H(1/\sqrt s)$. For an addition below the first row
both are bounded above and below by constants, since a second
row has length at most $k/2$. Thus by (2)
$$
       (I-P_{<h})E_h W_{n,L} W_{n,R}
       \quad\text{has singular values }\Theta_H(\sqrt s)
       \quad\text{and polar }U_h .                              \tag{6}
$$
All factors on the right of $U_h$ are positive and commute.
There is no shape-dependent rotation left to implement.

Only retain $l\le l_*=\min(n,\lceil C_H s\log((k+2)/\eta)\rceil)$.
Indeed, distinguishing the original holes among the output holes
on both sides gives the complete-input deletion on $n$ letters,
whose level squared norms are bounded by the
[exponential subset tail](merge-limit.md#3-a-balanced-physical-circuit-with-one-sign-spectator)
at the above scale. Forgetting the two distinctions costs at
most $\binom{h+l}h$ in norm and (5) has norm at most $3^h$.
Thus $C_H$ can absorb any fixed polynomial loss for a target
absolute error $\eta$. We need a block of each retained
$D_{h,l} W_{n,L} W_{n,R}$ at **polylogarithmic** normalization.
Using the crude distinction bound at large $l$ would fail.

## 4. A shared buffer and exact extrapolation

Write $m=n-l$. Choose $w=l+b\le n$. In a block encoding, let
$[V]_w$ mean the following operation on a matching of size $n$.

1. Select $w$ of the edges uniformly in superposition, retaining
   the other $n-w$ edges as an unchanged exterior. On each side
   the complement of this exterior gives a local alphabet of size
   $w+h$.
2. Apply $V$ on this local matching of $w$ edges, yielding $b$
   edges. Output those edges together with the exterior.
3. Unprepare the selection as a uniform choice of $b$ edges
   from the $m$ surviving edges. These and the new holes give the
   same local alphabets. No history of the initial holes remains.

These operations use reversible sorts and subset preparations.
Write $D^w_{h,l}$ for the deletion of §1 on the local alphabets,
with denominator $\sqrt{(w)_l}$. Then $[D^w_{h,l}]_w=D_{h,l}$.
Indeed each fixed deletion has $\binom mb$ possible buffers,
and $\binom mb/\binom nw=(w)_l/(n)_l$.

**Interpolation identity.** The operator
$$
 T(w)=\left[D^w_{h,l} W_{w,L} W_{w,R}\right]_w                 \tag{7}
$$
agrees on the indicated integers with a matrix polynomial of
degree at most $2h$ in $x=1/(w+h)$. At $w=n$ this gives the
desired global block.

To prove this, give the original edges common slot numbers
$1,\ldots,n$ and label the original hole slots separately on
each side. The matching is a pair of bijections up to simultaneous
permutation of the occupied slots and independent permutations of
the two sets of hole slots. All such orbits have equal size.
Products (5) commute with these slot symmetries on the selected
subset, so one may start with any representative, apply the
swaps by right multiplication, then forget slot names. In
particular the swaps move the labels **in** slots. A subsequent
deletion removes the occupants of specified slot numbers.

Fix the $l$ deleted slot numbers and a term of the two products
in (7), naming all partners of the swaps. Each of its $j\le 2h$
swaps uses one earlier hole slot or one original occupied slot.
The only surviving slots required in the buffer are the union
of the surviving partners on the two sides. Let their number be
$u\le j$. The resulting output is independent of any additional
slots selected. The fraction of compatible buffers is
$(b)_u/(m)_u$, with the empty ratio taken as one. By the
normalization just computed the coefficient, apart from factors
independent of $w$, is
$$
       \frac{1}{\sqrt{(n)_l}}\ x^j\frac{(w-l)_u}{(m)_u}.
$$
Substituting $w=x^{-1}-h$ proves the claim. A repeated partner,
including one used on both sides, simply reduces $u$. This
accounts for all coincidences even when the old holes exchange
among themselves.

For $l>0$ take $w_i=l+i(l+h)$, $0\le i\le 2h$. If the last
size exceeds $n$, use $w=n$ directly. Otherwise the nodes in
the rescaled variable $(l+h)x$ are $1/(i+1)$ and the evaluation
point $(l+h)/(n+h)$ lies in $[0,1]$. Lagrange interpolation
therefore expresses $T(n)$ as a linear combination at total
absolute weight $O_H(1)$ with every $w=O_H(l+h)$. For $l=0$
directly encode (5) by averages of swaps on ordered slot
registers and the identity, using at most $3^{2h}$ normalization.
The slot encoding and its inverse use uniform orderings of the
edges and both hole sets. The products preserve that encoding.
There is no need for an internal Fourier transform at this level.

## 5. Local circuit for each node

Let $d_0=\lceil C'_H\log((k+2)/\eta)\rceil$. Restrict the local
internal permutation before (5) to types $\mu\vdash w$ of defect
$d=w-\mu_1\le d_0$. This is a truncation in the block, without
any postselection on the global input.

**Error.** For a global type $\lambda$ the squared norm lost on
subset preparation equals the chance that the first $w$ entries
of a uniform standard tableau of $\lambda$ have defect above
$d_0$. Indeed the average of the subgroup projector is central on
occupied letters, so its scalar is the normalized restriction
trace. The original masks are determined before the local map.
The norm estimate thus holds on superpositions as well.
As in the [one-hole proof](merge-angular.md#4-why-the-local-problem-is-cheap),
this defect is dominated by the hypergeometric distribution with
$n-\lambda_1$ bad positions among $n$ and sample size $w$. Fix
the order of the lower tableau. In a random interleaving, moving
a uniform later first-row entry to a uniform earlier lower slot
by exchange gives a uniform interleaving at the next higher
first-row prefix count. It preserves validity, so conditioning
on a valid path favors smaller defects. On a good scale
$w(n-\lambda_1)/n=O_H(\log((k+2)/\eta))$. The probability of
at least $d_0$ bad positions is bounded by
$(ew(n-\lambda_1)/(n d_0))^{d_0}$ by a union bound. Increasing
$C'_H$ absorbs every polynomial loss, including the crude local
norm bound $3^{2h}\binom{l+h}h$ and the interpolation weights.

**Local matrix.** Let $\rho,\tau\vdash w+h$ be the local marked
types. On the output let $\nu\vdash b$ be the internal type.
Use the positive horizontal Pieri basis with occupied letters
first. Require $\rho/\mu,\tau/\mu,\mu/\nu,\rho/\nu,\tau/\nu$
to be horizontal strips. Use zero for invalid labels. With both
marked carriers passive, the coefficient of the local map in
(7) is
$$
 \sqrt{\frac{f^\nu}{f^\mu}}
 \prod_{\gamma\in(\rho,\tau)}\prod_{y\in\gamma/\mu}
 \left[
   \left(1+s^{-1/2}-\frac{c(y)}{w+h}\right)
   \sqrt{\prod_{a\in\mu/\nu}
                   \left(1+\frac1{c(y)-c(a)}\right)}
 \right].                                                      \tag{8}
$$
Here $f^\xi$ counts standard tableaux of $\xi$. The two factors
for the axes are both present even if the shapes coincide.

For the normalization, first distinguish the old holes. At
fixed masks the sum over the $l!$ permutations on the deleted
letters projects onto the symmetric suffix of $\mu$. Relative
to the normalized Fourier basis on $b$ letters, its coefficient
is $\sqrt{f^\mu/f^\nu}/\binom wl$ with a shuffled Pieri inclusion
on each axis. The normalized mask inductions each have factor
$\sqrt{f^\mu/(\binom wl f^\nu)}$, leaving the leading square root
in (8). On each axis forgetting the distinction gives
$\sqrt{\binom{h+l}h}$ times the overlap between the chain
$\nu\to\mu\to\gamma$ and the single strip $\nu\to\gamma$.
By the [positive strip product law](../induction/batched-induction.md#2-a-signed-strip-of-arbitrary-size)
the squared overlap is the product over all pairs $y,a$ in
(8) divided by $\binom{h+l}h$. Indeed internal order weights
sum separately to one in the two strips, and all cross pairs
have the same order. The remaining factors are exactly (5).

**Cost.** For a first-row $y$ the product under the radical
is at most $l+1$, by distinct nonzero integer differences and
telescoping the positive ones. Its multiplier is at most
$s^{-1/2}+(d+h)/(w+h)$. Since $l\le w$ and $l/s$ is at most
logarithmic up to $H$-dependent factors, the whole bracket is
polylogarithmic. For a lower $y$, its content is at most $d+h$.
Only $O(d+h+1)$ boxes $a$ can have smaller content, counting
the lower boxes and the beginning of the first row. The same
telescoping argument bounds the product by $O(d+h+1)$, and
the multiplier is at most three. Thus the part of (8) following
the dimension ratio costs $\log^{O_H(1)}((k+2)/\eta)$ in
absolute normalization.

Use the [hook circuit](../growth/hook-recursion.md) and two
[Pieri inductions](../induction/batched-induction.md) for local
basis conversion on input and output. The defect cap is $d_0+h$
since $\nu\subseteq\mu$. Use the adjoint of the restricted
inverse encoder with a valid-label and blank-work test to obtain
the truncated forward block on arbitrary inputs.

For the dimension ratio prepare a
[uniform tableau](../growth/sparse-tableau.md) of $\mu$.
Keep a prescribed canonical order of the final $l$ entries on
each valid $\mu/\nu$ and invert uniform preparation on its prefix.
Exactly $f^\nu$ tableaux contribute, giving amplitude
$\sqrt{f^\nu/f^\mu}$. From the other side choose a candidate
$\mu$ by specifying the $h$ rows of boxes removed from $\rho$
in sorted order, padding each row choice to $d_0+h+1$ slots.
Check validity so there is one description per shape. This
opposing overlap costs at most $(d_0+h+1)^{h/2}$ in normalization.
Apply the bounded remainder of (8) by a controlled rotation.
Zero factors are checked exactly and products use sums of logs
on $O_H(k)$ entries. All these blocks use $\widetilde O_H(k)$
gates. There is no loop over internal shapes.

## 6. Assemble and erase the controls

Combine the nodes at each level with their signed interpolation
weights. Superpose $l=0,\ldots,l_*$ uniformly, apply the sign
$(-1)^l$, then erase $l$ using the output rank. The resulting
block scale is $\sqrt{l_*+1}$ times polylogarithms, bounded by
$\sqrt s$ times polylogarithms. Use a common padded upper bound
at that scale. All sizes are controlled coherently, with gate
counts padded to the largest size.

Induct on $h$ starting with the
[complete column](merge-limit.md#4-use-the-scale-and-erase-it-on-the-other-side).
Implement $I-P_{<h}$ after the stack by range tests of the
previous isometries. A clean isometry on an entire input rank
gives such a test by applying its inverse, testing that rank
and blank work, and going forward again. The ideal projectors
are mutually orthogonal. Approximating an isometry on its input
rank to error $\xi$ changes its range projector by at most $2\xi$
independently of the extension on other inputs.

By (6) the good singular values after scaling are bounded below
by an inverse polylogarithm. The ideal locally truncated block
is equivariant for both global marked actions, since the local
restriction is invariant and both subset choices are uniform.
Thus for a fixed $s$ the block and its adjoint preserve the
marked types. The gap is needed only within a good marked
sector. Use singular value transformation for the polar there.
The loss in passing to the polar is polynomial in the inverse
gap, by the inverse square root formula on the gapped interval.
Use sufficiently small inverse polynomial local errors and
telescope over block calls, using the ideal equivariant blocks
for the gap argument. The error on bad scale estimates is at
most twice their amplitude. The intended polar is independent
of the estimate, so the marked output action undoes the entire
scale test. In particular no output rank restriction was imposed.

Finally control the columns by the input hole count and erase
that count by their range tests on output. With $H$ fixed the
induction multiplies only a fixed number of polylogarithmic
costs. Restoring the physical orbit and parity costs another
$\widetilde O(k)$ gates. This proves the proposed bound subject
to the cited circuit primitives.

## 7. Stable interpolation even with growing $h$

At argument zero the last Lagrange coefficient for the simple
nodes of §4 has magnitude $(2h+1)^{2h}/(2h)!$. It grows
exponentially. This instability is avoidable.

For $M=2h+1$ use
$$
 R=\max\{M^3(l+h),32M^4(1+\lceil\log_2 M\rceil)\},\qquad
 w_i=\lceil R/i^3\rceil-h,\quad 1\le i\le M .
$$
Use $w=n$ alone if $n+h\le R$. Otherwise $l\le w_i<n$,
and on rescaling by $R$ the evaluation point is to the left
of all the nodes. The sum of the absolute weights is **less
than seven** independently of $h$. The sizes are polynomial
in $h$ times $l+h+1$.

For ideal nodes $i^3$ the largest absolute Lagrange weights
on $[0,1]$ are at zero. Compare each product to the one for
square nodes, of magnitude
$$
 \prod_{j\ne i}\frac{j^2}{|i^2-j^2|}
                 =\frac{2(M!)^2}{(M-i)!(M+i)!}\le2 .
$$
The ratio per factor in changing squares to cubes is
$j(i+j)/(i^2+ij+j^2)$. This is at most one for $j>i$ and at
most $2/3$ for $j<i$. Summing gives at most six.

The actual rescaled nodes $x_i=R/(w_i+h)$ lie between
$i^3-i^6/R$ and $i^3$. Thus every numerator is bounded by
the ideal numerator at zero. Each difference of nodes loses at
most a fraction $M^4/(R|j-i|)$ since
$|i^3-j^3|\ge\max(i,j)^2 |j-i|$ and both errors are one-sided.
This also proves distinctness. The product of the reciprocal
loss factors is at most $\exp(4M^4(1+\log M)/R)\le e^{1/8}$.
This proves the bound since $6e^{1/8}<7$. The weights can be
computed by products of rational numbers of polynomial bit
length in $M,\log k$ when needed. These nodes keep the local
defect estimate polylogarithmic for polylogarithmic $h$ if
one also allows polynomial dependence on $h$ in the cutoff.
They do not resolve the local coefficient or projection costs.

## 8. An exponential loss when projecting at the end

Consider the unit vector uniform on all matchings with $h$
holes. On this trivial pair of types, (8) gives raw deletion
amplitude $(-1)^{r-h}\binom rh$ at output hole count $r$. By
(2) its squared norm after the projection in (1) is
$$
 F_h^2=\frac{(k+h+1)_{2h+1}}{(2h+1)((2h)_h)^2}.
$$
Thus the ratio $L$ of norm before projection to norm after
projection satisfies, for $2h\le k$,
$$
 \binom{2h}h^2\frac{(k+1)_{2h+1}}{(k+h+1)_{2h+1}}
 \ \le\ L^2=\frac{\sum_{r=h}^k\binom rh^2}{F_h^2}
 \ \le\ \binom{2h}h^2.                                         \tag{9}
$$
Use $(r)_{2h}\le (r)_h^2\le(r+h)_{2h}$ and sum falling
factorials. In particular $L\sim\binom{2h}h$ for $h=o(\sqrt k)$.
For $k=1000$ the exact expression gives

| Input holes | 2 | 4 | 8 | 10 | 16 |
|---|---:|---:|---:|---:|---:|
| Norm loss | 5.985 | 69.37 | 12,440 | 175,317 | $5.27\cdot10^8$ |

This is a loss in the available amplitude, independent of
scalar centering. A contraction that first block encodes the
entire raw stack on this input and then projects it has
success amplitude at most $1/L$. A circuit that implements
the projected map directly is outside this argument.

### This also happens with large Durfee size

Take $D=\lfloor\sqrt k\rfloor$, $a=k-D$, any tail
$\omega\vdash D$, and marked types $\alpha=\beta=(a,\omega)$.
For $1\le h\le D/20$ start at $\lambda=(a-h,\omega)$.
For $h\le r\le k/2$ retain only the component with internal
shape $\nu=(a-r,\omega)$. Its squared amplitude in $E_h$ is
$\binom rh^2 f^\nu/f^\lambda$ by (8), since both products
telescope along the first row. By the hook formula
$$
 \frac{f^\nu}{f^\lambda}
 =\frac{\binom{k-r}D}{\binom{k-h}D}
      \frac{C_{a-h,D}(\omega)}{C_{a-r,D}(\omega)}
 \ge e^{-2}\frac{\binom{k-r}D}{\binom kD}.
$$
Here $a-r\ge 2D$ for the sizes in question, and the log of
the denominator content product is at most two.

Use $\binom rh^2\ge\binom{2h}h\binom r{2h}$.
The weights $\binom r{2h}\binom{k-r}D$ sum to
$\binom{k+1}{D+2h+1}$ by Vandermonde. Their mean $r$ is
$2h+(2h+1)(a-2h)/(D+2h+2)$, at most $k/4$ for these parameters.
Thus at least half their mass has $r\le k/2$. On the other
hand (2) gives
$$
 F_h^2\le e^2\frac{k+h+1}{D+h+1}
             \frac{(k+h)_{2h}}{((D+2h)_h)^2}.
$$
Indeed the numerator in each $g$ is exactly $(D+2h)_h$.
Dividing gives
$$
 L^2\ \ge\ \frac{e^{-4}}2\binom{2h}h
 \frac{(a)_{2h}}{(k+h)_{2h}}\frac{k+1}{k+h+1}
 \frac{D+h+1}{D+2h+1}\frac{(D+2h)_h}{(D+h)_h}
 =\Omega\left(\binom{2h}h\right)
$$
where the last estimate uses $h(D+h)=O(k)$.
In particular a nearly square tail has Durfee size of order
$k^{1/4}$. Handling the symmetric example separately would
still leave exponential projection loss on these inputs.

This identifies a concrete next target. One needs the cancellations
among earlier columns **before** normalizing the whole deletion
stack, or a different isometry. The [two determinant formulas](merge-determinant.md)
implement that cancellation algebraically for a specified entry.
A physical realization remains open. The
[width-dependent construction](merge-completion.md) handles
growing polylogarithmic $h$ if one marked first row stays far
enough from $k$. The [collective rotations](merge-collective.md)
handle every input rank away from balance.

The [small matrix tests](../../../tests/test_merge_fixed.py)
use [independent calculations](../../../experiments/merge_fixed.py)
of (2), (7), (8) and (9). They check all ranks through $k=4$
against direct orthogonalization, local two-strip coefficients
through $k=6$, and extrapolation with repeated partners.
They also check the cubic nodes and the finite projection loss.
The asymptotic circuit cost rests on the analytic argument.
