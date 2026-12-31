# A forbidden range of first-color counts

Take the [balanced family](color-rank.md). Write $q=kt$, $m=qt$,
$N=k(k+1)t^2/2$, with $k$ divisible by four. The two prefix types
are the staircase $\theta$ with $k-1$ plateaus. The tail types are
$\beta=((2t)^{q/2})$ and $\alpha=(q^t)$. Use the peak $\Lambda$
with $k$ plateaus and let $Z$ be the number of color-zero matches.
All count bounds are uniform on the full pair of carrier sectors and
all their copies at that peak.

The equal-count sector is a tempting starting state since it includes
a product of square representations with exactly the requisite
multiplicity. But even an exact [image projector](color-spectral.md)
would face a small overlap. Put
$$
                  D=\left\lfloor\frac{t^2}{1000k}\right\rfloor .
$$
Then for every $0\le j<D$,
$$
             \Pr[Z\le t^2+j]\ \le\ 4^{-(D-j)}.                 \tag{1}
$$
The range is useful when $t^2/k$ grows. At all sizes we also get
$$
        \Pr[\text{all colors have }t^2\text{ edges}]
                  \le (8/9)^{k/4}.                         \tag{2}
$$
A common unitary mixing the $k$ colors before projection still
leaves exponentially small overlap for the independent-square
encoding when $t/k^2$ grows. These are restrictions on specific
preparations. They do not rule out a fast direct transform.

For example $k=4$, $t=512$ gives $m=1{,}048{,}576$ and $D=65$.
Equation (1) bounds the probability of $Z=t^2$ by $2^{-130}$.
The same bound holds for projecting **any** state with $Z=t^2$
onto the prescribed image, since reversing the two projectors
preserves their product norm. This is an analytic bound for the
unrotated start. The separate estimate for rotations is in §5.

## 1. Three terms of the transposition sum

Use the completed $S_N$ permutation space and the two pairs of
prefix and tail types as in the
[first-count computation](color-rank.md#4-a-first-hit-gap-for-every-required-input).
Classify each edge by its V and H endpoints, in that order.
Use $A,B,C,F$ for $00,01,10,11$, with $1$ marking a tail.
Thus $|F|=Z$. Write $T$ for the sum of all transpositions on V.
The terms split as
$$
                   T=R+T_0+R^\dagger.
$$
Here $R$ exchanges the V ends of any pair in $B,C$, increasing
$Z$ by one. Its adjoint uses $A,F$ and $T_0$ keeps $Z$ fixed.
Each piece commutes with the four prescribed group actions.
Write $P_d$ for $Z=t^2+d$. Negative $d$ has no support.

In the four blocks' internal Fourier labels
$\kappa,\xi,\eta,\nu$ respectively, the diagonal block is
$$
 T_0=2c_\theta+c_\alpha+c_\beta-c_\kappa-c_\xi-c_\eta-c_\nu
        =(q/2+t)Z-3c_\nu-c_\kappa,                             \tag{3}
$$
where $c_\lambda$ sums contents. The first equality is inclusion
and exclusion for pairs agreeing on either endpoint type.
The second uses rectangular duality. For example, $\alpha/\xi$
rotates to $\nu$, so $c_\alpha-c_\xi=(q-t)Z-c_\nu$.

Here $\xi\subseteq\theta$ forces $\nu$ to contain a $t$ square.
Also $\nu\subseteq\beta$, so $c_\nu\le2td$. Removing the at most
$t$ horizontal strips of type $\xi$ from $\theta$ leaves $\kappa$
containing the staircase with $k-2$ plateaus. It has just $d$ extra
boxes, hence $c_\kappa\le qd$. In particular on $0\le d\le D$,
$$
                        T_0\ge (2/5) qt^2 I.                   \tag{4}
$$

## 2. Bounding the commutator by using both ends

On each $P_d$ in the prescribed four types,
$$
              \|R^\dagger R-RR^\dagger\|\le 10 m q^2.          \tag{5}
$$
Here are details since bounding the two products separately loses
the cancellation. Disjoint exchanges cancel. Undoing the identical
pair gives $|B||C|-|A||F|$, bounded in absolute value by $2mq^2$.
All remaining terms involve three edges. For each initial edge
in $A$ or $F$, exchange its V endpoint with an edge in the same
V part and the opposite H part, and its H endpoint with an edge
in the same H part and the opposite V part. Call this the central
edge. Sum over both partners independently. This gives the
positive three-edge terms. Centers in $B,C$ give the negative
terms by interchanging the H parts. For example, on V names
$i\in A,b\in B,c\in C$ the original product is
$(i\,c)(b\,c)=(i\,b)(i\,c)$. The rightmost factor on the latter
side exchanges partners in one H part.

We bound the quadratic form of each center class by $2mq^2$ on a
unit vector $\psi$ of the specified types and count. For $A,C,F$
use a fixed V name $i$ at the center and change its H endpoint
first. For center $B$ use the transposed picture, fixing its H name.
Thus in these coordinates the source cell $E$ and the final cell
$J$ of the fixed name (using the original cell names) are
$$
       (A,B),\quad(C,F),\quad(F,C),\quad(B,F),
$$
respectively. In particular $|J|\le m$. Denote the corresponding
cell tests on name $i$ by $P_{E,i},P_{J,i}$.

For the first exchange fix the sets of V names currently matched
into each H part. These tests commute with the H groups. Within
each such fiber, an H part is a regular bijection register. Its
permutations of V names therefore have the same type as the
specified right action. Write $U_i$ for the star of swaps from
$i$ to the opposite V part within this fiber's H part. On the
prescribed sector it has norm at most $2q$, as a difference of
a whole star and a restricted one. A star on a subset has content
spectrum by branching to that subset with the pivot last. Every
subshape of the four prescribed types fits a $q$ square.

The second exchange is exactly $P_{J,i}L_iP_{E,i}$, where $L_i$
is the star inside the fixed V part. The first exchange preserves
$E$ at $i$ and leaves every possible second partner unchanged.
Cauchy–Schwarz bounds the absolute quadratic form by
$$
 \left(\sum_i\|U_iP_{E,i}\psi\|^2\right)^{1/2}
 \left(\sum_i\|L_iP_{J,i}\psi\|^2\right)^{1/2}.                 \tag{6}
$$
The second sum is at most $q^2|J|$. The test on $i$ commutes
with its V part fixing $i$. Restoring $i$ can add one box to a
subshape of the original type, so the new content has absolute
value at most $q$. The first sum is at most $4q^2 |E|$, enough
except when $E=A$.

For this last case work in one H-prefix fiber. Its V names
split into $A,C$. In the group algebra of those names,
$$
 \sum_{i\in A} U_i^2
   =|A||C| I+
     \sum_{c\in C}
       \left(\sum_{c'\in C\setminus\{c\}}(c\,c')\right)
       \left(\sum_{i\in A}(c\,i)\right).
$$
This just regroups ordered three-cycles. The two star norms
are at most $q,2q$, and $|A|\le N\le q^2$. Thus the first sum
in (6) is at most $3q^2|C|$ after summing the fibers. This proves
(5) with no uniformity assumption on the matching amplitudes.

## 3. Exponential decay at the boundary

Write $B_d=P_{d+1} R P_d$. Equation (5) bounds the difference
$B_d^\dagger B_d-B_{d-1}B_{d-1}^\dagger$, starting at $B_{-1}=0$.
It follows that
$$
         \|B_d\|\le q\sqrt{10m(d+1)}\le qt^2/10
                      \qquad (0\le d<D).
$$
For $E_j=\sum_{d=0}^jP_d$, $j<D$, equations (3)–(4) and the two
off-diagonals give $E_jTE_j\ge qt^2 E_j/5$. The desired input
has $T\psi=0$ by self-transposition of the peak. The only
coupling to the outside is $B_j^\dagger$. Hence
$$
        \|E_j\psi\|\le \tfrac12\|P_{j+1}\psi\|
                     \le \tfrac12\|E_{j+1}\psi\|.
$$
Iterate to get (1). No intermediate peak has been observed.
The first count remains a spectator during the rest of the
descent, so the estimate passes to the final colored matching.

## 4. Equal counts through many passes

There is a second bound even when $D=0$. Condition only on
$t^2$ hits at each of the first $r$ passes. With $q'=(k-r)t$,
the surviving problem has peak and anchor the staircases with
$k-r$ and $k-r-1$ plateaus. Its H type is $((q')^t)$.
Indeed, at each equality the H intersection in §1 is as large
as possible, so the H residual is the full width rectangle and
the valley loses exactly $t$ boxes from each column. Turning
both chains gives the next staircases. The V type $\beta'$ is
a subshape of the original $\beta$ by restriction on unmatched
slots. This conclusion holds on the whole conditional subspace
by taking a direct sum over the already matched names and the
remaining V types. Reversal only conjugates the slot actions.

For $r<k/4$, the next minimum again forces $\nu$ square and
$\kappa$ a staircase. We no longer require $\beta'$ rectangular.
Use $c_{\beta'}-c_\eta\ge-(q/2)t^2$ for its removed boxes.
The diagonal block at the minimum is therefore at least
$(q'-t-q/2)t^2\ge qt^2/4$. The upper bound on the total
content from [the two tail widths](color-rank.md#3-the-two-actions-narrow-the-spectrum)
still holds with $(2q'+t)t^2$ since $\beta'_1\le2t$.
For the minimum projector $P$, $p=\|P\psi\|^2$ and a normalized
conditional state, $T\psi=0$ at the new peak. Therefore
$$
     qt^2 p/4\le\langle P\psi,T P\psi\rangle
           \le (2q'+t)t^2(p-p^2)
$$
by subtracting $p\psi$ inside the form. Thus $p\le8/9$ in each
of the first $k/4$ trials. This proves (2), without asserting
independence or applying a fixed-peak argument after a
nonminimal count.

## 5. Rotation of independent squares

Use the [exterior model](color-rank.md#1-exact-multiplicity-space)
on $2t$ V modes, $t$ H modes and $k$ colors. Begin with exactly
$t$ occupied V sites in each H column of **each** color. The
independent square singlets satisfy these conditions by their
separate column determinant characters. Allow arbitrary entanglement
and any phases within this occupation sector.

Mix the colors unitarily. Even choosing a different rotation in
each H column works for this estimate. In the original coordinates
let $X_j$ be the resulting color-zero occupation in column $j$,
less $t$. Its spectrum lies in $[-t,t]$. Its compression to the
initial column sector vanishes. Indeed, diagonal color terms
sum to $t$ before centering, and off-diagonal terms change two
color counts. The even operators $X_j$ act on disjoint column
factors. By convexity, the chord bound on the exponential gives
$$
    e^{sX_j}\le\cosh(st)I+\frac{\sinh(st)}t X_j.
$$
Consequently the compression of the product of exponentials
is bounded above by $\cosh(st)^t I$, including on entangled
states. Optimize the exponential moment using
$\cosh(x)\le e^{x^2/2}$ to get
$$
        \Pr_{\rm rotated}[Z\ge t^2+u]\le e^{-u^2/(2t^3)} .
$$
Here counts are physical color occupations. The normalized
carrier identification preserves these counts.

Separate this state and the desired output at $j=\lfloor D/2\rfloor$
for $D>0$. By (1) and Cauchy–Schwarz their absolute overlap is
at most
$$
             2^{-(D-j)}+\exp(-(j+1)^2/(4t^3)).
$$
This bounds the operator norm between the two subspaces for
each fixed rotation. It is $\exp(-\Omega(t/k^2))$ when $t/k^2$
grows. It applies equally to a final diagonal phase in the
count basis. This rules out polynomial-cost ordinary amplitude
amplification of this overlap on the power-law staircase in the
seed reduction. The exponential estimate concerns rotations
within the color modes. For completely general passive mode
rotations see the weaker [one-body test](color-rank.md#5-consequence-for-a-product-of-squares).

The [exact checks](../../../tests/test_color_overlap.py) compare
the commutator expansion and the regrouping of three-cycles as
integer identities, and verify the diagonal estimate on small
rectangular complements. They do not extrapolate a decay rate
from finite data.
