# Fusing all intermediate deletions into one determinant

For the [signed replacement](merge-flow.md) with $p\ge k$,
including **$p=k$**, one determinant gives any entry at fixed
marked types. The identity includes all ranks, all multiplicities
and the signs of the degree polar. It combines the projections
responsible for the [large loss in the raw deletion stack](merge-fixed.md#8-an-exponential-loss-when-projecting-at-the-end)
before numerical evaluation. The proof uses ordinary positive
horizontal strips throughout, in the parity-twisted coordinates.

This is a formula on the multiplicity space. Its inputs include
hidden representation labels. Evaluating entries alone does not
implement the physical unitary. In particular the determinant
below has weights depending jointly on both endpoints.

The [product connection](merge-product.md) and [source sweep](merge-sweep.md)
now give a physical route through the derivative, with the
[width and hole tradeoff](merge-tradeoff.md) at balance.
The [logarithm reduction](merge-logarithm.md) treats a larger
family conditionally on a collective evolution. See the
[blank-source construction](merge-vacuum.md) for a proposed
physical bound with exponent arbitrarily close to one.

## 1. Statement

Fix the marked types $\alpha,\beta\vdash k$. Set
$d=\max(\ell(\alpha),\ell(\beta))$ and pad shapes by zeroes to
$d$ rows. The internal shapes $\lambda,\nu$ label an input
and an output channel. Each of them, denoted here by $\xi$,
satisfies
$$
 \max(\alpha_{i+1},\beta_{i+1})\le \xi_i
                    \le \min(\alpha_i,\beta_i) .
$$
These intervals are independent. An empty interval means the
pair of marked types is absent. Put
$$
 h=k-|\lambda|,\quad r=k-|\nu|,\quad z=p+h,\qquad
 a_i=\alpha_i-i,\quad b_i=\beta_i-i,\quad
 l_i=\lambda_i-i,\quad v_i=\nu_i-i .
$$
Write $f^\xi$ for standard tableau dimension. Let
$$
 g(q)=
 \begin{cases}
 q!,&q\ge0,\\
 1/(-1-q)!,&q<0,
 \end{cases}
 \qquad D(x,y)=\prod_{i,j}g(x_i-y_j).
$$
Use falling products $(q)_s$. The inverse diagonal Gram square
root on this input is
$$
 F_h^2 =
 \frac{(p)_h(z)_h\, C_{z,k-h}(\lambda)}
 {\displaystyle\prod_{\gamma\in(\alpha,\beta)}
                       \prod_{u\in\gamma/\lambda}(z-c(u))},
 \qquad C_{z,k-h}(\lambda)=\prod_{i=1}^d\frac{z+i}{z+i-\lambda_i}.
                                                               \tag{1}
$$
The two axis factors are always counted separately. This is
[the mask Gram](merge-fixed.md#2-gram-of-the-mask-intertwiner)
with $p$ ordinary slots, $z=p+h$ symmetric prefix slots and
coarse completion norm $\sqrt{(z)_h/(p)_h}$. That proof uses
only $z\ge k$, so the indicated substitution is valid.

Define a $d$ by $d$ matrix of finite sums. In its last column
use $x^0=1$ also at zero.
$$
 M_{ij}=\sum_{x=\max(l_i,v_i)}^{\min(a_i,b_i)}
 \frac{(-1)^{x-v_i}(x+d)!\ x^{d-j}}
 {\displaystyle
   \prod_{c=l_i+1}^x(z-c)
   \prod_{t=1}^d g(x-l_t)g(x-v_t)g(a_t-x)g(b_t-x)} .             \tag{2}
$$
Then the **signed** entry from $\lambda$ to $\nu$ is
$$
 \boxed{\displaystyle
 U_{\nu\lambda}=
 \frac{\det M}{|\lambda|!\, F_h}
 \sqrt{
   f^\lambda f^\nu
   \frac{(p-r)!(k-h)!}{(p-h)!(k-r)!}
   D(a,l)D(b,l)D(a,v)D(b,v)
 }.}                                                           \tag{3}
$$
The other two carrier indices pass unchanged. In particular
the factorial ratio inside the radical is one at balance.

## 2. The triangular change of basis has a product formula

Write $Z=UT$ for the incidence matrix and its degree polar.
Index blocks by *internal shape* within the fixed marked pair.
For an intermediate $\mu$ with $j=k-|\mu|$ holes, set
$$
 P_\gamma(\mu,\lambda)=
 \prod_{y\in\gamma/\mu}\prod_{x\in\mu/\lambda}
                   \left(1+\frac1{c(y)-c(x)}\right),\qquad
 B(\mu,\lambda)=
 \sqrt{\frac{f^\lambda}{f^\mu}P_\alpha(\mu,\lambda)P_\beta(\mu,\lambda)} .
$$
Use zero unless $\mu\supseteq\lambda$. By the
[split-strip calculation](merge-fixed.md#5-local-circuit-for-each-node),
$B$ is deletion with denominator $\sqrt{(k-j)_{h-j}}$.
Boolean inversion thus gives
$$
 E_{\nu\mu}=(Z^{-\mathsf T})_{\nu\mu}
 =(-1)^{r-j}\sqrt{\frac{(k-j)_{r-j}}{(p-j)_{r-j}}}
                    B(\mu,\nu).                                \tag{4}
$$
We will prove
$$
 T_{\lambda\mu}=
 \frac{B(\mu,\lambda)}{F_h}
 \frac{\sqrt{(k-j)_{h-j}(p-j)_{h-j}}}
      {\prod_{x\in\mu/\lambda}(z-c(x))}.                         \tag{5}
$$

Let $H$ be the [scaled transposition sum](merge-flow.md#5-a-physical-filter).
It acts on $U_\lambda$ by
$e_\lambda=h+(\binom h2+c_\lambda-|\lambda|)/p$, with
$c_\lambda$ the sum of contents. Since $H$ changes physical
degree by at most one, $Z^{-1} H Z$ can reduce degree by at
most one. Its diagonal is the same as that of $U^\dagger H U$
by triangularity and the diagonal scalar on each type. There
is no degree-increasing block by the incidence filtration.
The degree-lowering entry is unchanged since $Z$ has diagonal
identity. Thus
$$
 H Z_\mu=e_\mu Z_\mu+
   \frac{\sqrt{(k-j)(p-j)}}p
   \sum_{\sigma=\mu-\square} Z_\sigma B(\mu,\sigma) .
$$
Taking the inner product with $U_\lambda$ gives the recurrence
for (5). In it only $\sigma\supseteq\lambda$ contributes, by
[triangular containment](merge-flow.md#2-orthogonalize-by-degree).
The diagonal value is $T_{\lambda\lambda}=1/F_h$.

To solve the recurrence put $S=\mu/\lambda$, $m=h-j$ and
$X_x=z-c(x)$ for $x\in S$. The energy denominator is
$$
 p(e_\lambda-e_\mu)=\sum_{x\in S} X_x-\binom m2 .
$$
The ratio $B(\mu,\mu-x)B(\mu-x,\lambda)/B(\mu,\lambda)$ is
$\prod_{y\in S\setminus\{x\}}(1+1/(X_y-X_x))$. Both axes
give the same extra positive square root. A nonremovable
choice of $x$ gives zero by the neighbor to its right in the
horizontal strip. Thus substitution of (5) reduces to
$$
 \sum_{x\in S} X_x\prod_{y\ne x}
              \left(1+\frac1{X_y-X_x}\right)
                     =\sum_{x\in S} X_x-\binom m2 .
$$
Indeed for $Q(t)=\prod_x(t-X_x)$ the residues of
$1-Q(t-1)/Q(t)$ at $X_x$ are those products. Compare the
coefficients of $t^{-2}$ at infinity. This proves (5) without
summing paths.

## 3. The sum over a box of shapes

The identity $U=E T^{\mathsf T}$ combines (4) and (5) over
$\mu\supseteq\lambda,\nu$. The falling products and the leading
dimension factors together give
$$
 \frac{|\mu|!}{f^\mu}
 \frac{\sqrt{f^\lambda f^\nu}}{|\lambda|!}
 \sqrt{\frac{(p-r)!(k-h)!}{(p-h)!(k-r)!}} .
$$
The factors left over are $1/F_h$, the sign, the content
denominator in (5), and the square root of four $P$ products.

Set $m_i=\mu_i-i$ and $\Delta(m)=\prod_{i<j}(m_i-m_j)>0$.
The hook formula gives
$|\mu|!/f^\mu=\prod_i(m_i+d)!/\Delta(m)$.
For each axis the telescoping identity is
$$
 P_\alpha(\mu,\lambda)
    =\prod_{i,j}\prod_{y=m_i+1}^{a_i}\frac{y-l_j}{y-m_j}
    =\frac{D(a,l)\Delta(m)}{D(m,l)D(a,m)} .                     \tag{6}
$$
All ratios in the middle product have numerator and denominator
of the same sign by interlacing. The absolute values telescope
using $g(q)/g(q-1)=|q|$ for $q\ne0$. Finally $D(m,m)=\Delta(m)$
because $g(u)g(-u)=u$ for positive integers $u$.

The four products in (6) under the radical therefore supply
$\Delta(m)^2$. Precisely **one** Vandermonde survives after the
hook denominator. All remaining dependence on $m$ factors by
row, including $(-1)^{r-j}=\prod_i(-1)^{m_i-v_i}$. The allowed
$m_i$ range independently over the intervals in (2), since
neighboring intervals are strictly separated. Expand
$\Delta(m)=\det(m_i^{d-j})$ and use multilinearity in the rows.
This gives (2) and (3).

## 4. A second determinant from the opposite end

One can instead use $U=Z T^{-1}$. Now $\mu$ is **contained
in** both endpoints, and $j=k-|\mu|\ge h,r$. The triangular
inverse has the product formula
$$
 (T^{-1})_{\mu\lambda}
 =(-1)^{j-h}F_h B(\lambda,\mu)
 \frac{\sqrt{(k-h)_{j-h}(p-h)_{j-h}}}
      {\prod_{x\in\lambda/\mu}(z+1-c(x))}.                      \tag{7}
$$
Indeed apply the bidiagonal recurrence in §2 to the right
eigenvector $T^{-1}_{\cdot\lambda}$ of $Z^{-1}HZ$. Now choose
the **last** removed box. With $X_x=z+1-c(x)$ on $\lambda/\mu$,
the energy difference $p(e_\mu-e_\lambda)$ is
$\sum X_x+\binom{j-h}2$. The product of strip factors is now
$\prod_{y\ne x}(1+1/(X_x-X_y))$. Comparing the same residues
with the shift reversed gives the required plus sign on the
binomial. The diagonal normalization in (7) follows from (5).

Multiply by
$Z_{\nu\mu}=B(\nu,\mu)\sqrt{(k-r)_{j-r}/(p-r)_{j-r}}$.
The hook formula now gives one Vandermonde in the numerator.
The other four pair products contribute only row weights and
constants depending on the endpoints. Put
$L_i=\max(\alpha_{i+1},\beta_{i+1})-i$ and
$A=D(a,l)D(b,l)D(a,v)D(b,v)$. The resulting expressions are
$$
 \begin{aligned}
 M^-_{ij}
 &=\sum_{x=L_i}^{\min(l_i,v_i)}
     \frac{(-1)^{l_i-x}x^{d-j}}{(x+d)!
                   \prod_{c=x+1}^{l_i}(z+1-c)}
     \prod_{t=1}^d
           \frac{g(a_t-x)g(b_t-x)}{g(l_t-x)g(v_t-x)},\\
 U_{\nu\lambda}
 &=\det M^-\,F_h\,\Delta(l)\Delta(v)
   \sqrt{\frac{(k-h)!(k-r)!(p-h)!}
               {(p-r)!\, f^\lambda f^\nu A}} .
 \end{aligned}                                                   \tag{8}
$$
In particular if the endpoints are at opposite extremes
of some coordinates, these coordinates give singleton rows
in both formulas. When one direction has a large sum, the other
can be a useful independent check.

## 5. Size, verification and the next obstacle

The total number of summands across the row supports before
forming the powers is at most $k+d$. Computing the weights and
all moments directly takes $O(d(k+d))$ rational operations
given factorial tables. Elimination costs $O(d^3)$ more.
One may absorb singleton rows into a constant and a factor
$\prod_{y\text{ fixed}}|x-y|$ per remaining variable in the
Vandermonde sum. A row that can vary needs
$\alpha_i>\alpha_{i+1}$, so there are at most $\sqrt{2k}$
such rows. These are arithmetic counts. They exclude the bit
cost of the rational cancellations. Even an efficient scalar
routine with supplied channels would still need a normalized
unitary implementation on hidden channels.

For example take $p=k=820$, $\alpha=\beta=(40,39,\ldots,1)$,
$\lambda=\nu=(39,38,\ldots,1)$. All 40 rows are binary.
The sum over intermediate shapes would use $2^{40}$ terms.
The [exact rational calculation](../../../experiments/merge_determinant.py)
uses a $40$ by $40$ determinant and gives
$U_{\nu\lambda}\simeq+0.2395996956236953$.
This diagonal endpoint also has the shortcut $U_{\lambda\lambda}=F_h$
by (8), since $\lambda$ is the minimum allowed shape.

A second example uses $p=k=1176$ and both margins
$(48,47,\ldots,1)$. Remove a box in every row except rows
$1,13,25,37$ for $\lambda$ and $7,19,31,43$ for $\nu$.
Both have 44 holes. There are $2^{40}$ terms above the two
endpoints in (3). Formula (8) has only one term since no
row is unshortened on both sides. The two computations agree
**exactly** on the sign and squared amplitude. The signed
amplitude is approximately $+4.78411458641255\cdot10^{-9}$.
Both determinants are rational with positive prefactors given
by square roots of rationals. The sums can be evaluated before
rounding.

For an interior test take $p=k=3570$ with both margins
$(84,83,\ldots,1)$. To get $\lambda$ shorten rows 43 through
84 by one box each. To get $\nu$ shorten rows 41 and 42 and
rows 45 through 84. Both have 42 holes. There are 40 rows
shortened in both shapes and 40 shortened in neither. Therefore
**each** expansion has $2^{40}$ terms and reduces to a $40$
by $40$ determinant after absorbing the singleton rows.
Both give the same positive sign and the same exact squared
amplitude, whose reduced denominator has 7573 bits. The signed
amplitude is approximately $+2.316553753390914\cdot10^{-7}$.
The reference cancels factorials, clears rational row factors
and uses fraction-free elimination for these checks.

The [tests](../../../tests/test_merge_determinant.py) compare
all columns, signs and marked carriers against direct physical
polar matrices for $k\le4$ at $p=k,k+1,k+10$. They also check
larger compact matrices by exact column norms and orthogonality.

The formula leaves a concrete obstacle to an exterior-power
circuit. The factors $g(x-l_t)$
and $g(x-v_t)$ in a single row depend on **all** input and
output coordinates. A useful next step would be a unitary
realization of this coupled weight, or a normalized integral
of simpler transforms with the same determinant. This would
also have to avoid a general change into the hidden marked
Fourier bases.
