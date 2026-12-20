# What survives an arbitrary choice of basis inside each shape

Let $W(t)$ be **any** differentiable unitary from permutation
words to permutation words taking each [Hecke Fourier
isotype](hecke-barrier.md#1-basis-trace-and-conventions) to the
corresponding ordinary isotype. Equivalently one can insert an
arbitrary differentiable unitary of size $(f^\lambda)^2$ between
$F_n(t)$ and $F_n(0)^T$ for each shape $\lambda$, where
$f^\lambda$ counts its standard tableaux. This includes changes
mixing the two tableau indices. There is no requirement to carry
the sign of a particular triple to the sign of that same triple.

Put $u=(n!)^{-1/2}\sum_g |g\rangle$ and $G=W'W^\dagger$.
Consider any proposed output generator $H$ with the
[shared partition](shared-partition.md) normalization
$$
 H=\sum_{1\le |e|\le R} H_e,\qquad
 \|H_e\|\le\gamma/\binom{n-1}{|e|-1}.
$$
Terms act on the indicated **positions**, possibly compressed
to valid permutations. They can depend arbitrarily on the names
of the positions and the values there. Scalar terms are free.
Write $\delta=\|(G-H)u\|$.

* For $|t|\le1$ and bounded $\delta$, one needs
  $\gamma R=\Omega(\sqrt n)$.
* For $12/\log n\le |t|\le1$, even allowing $\gamma\le n^A$
  for any fixed $A\ge0$, bounded $\delta$ forces
  **$R\ge n\exp(-C_A|t|)$** at large $n$. Thus the arity is
  linear throughout this interval, approaching the full register
  for any sequence $t=o(1)$ in it.

These are pointwise statements, in the original parameter $t$.
They allow unbounded action on vectors orthogonal to $u$ in the
approximation error. The [three-letter test](hecke-sign.md) gives
a stronger bound at low arity for the canonical transport and
covers two-sided implementations under its additional hypotheses.
Here the witness uses only whole shapes. Neither result constrains
a finite circuit by itself or a preconditioning step which changes
the input isotypes.

## 1. How much of a high-deficit shape can local terms reach?

Let $P_k$ be the sum of ordinary isotype projectors with
$d=n-\lambda_1\ge k$, for $k\ge2$. For an $r$-subset $e$ let
$L_e$ average over right permutations of the positions outside
$e$. This is an orthogonal projector and $H_e u=L_e H_e u$,
including after compression. Averaging $L_e$ over all $r$-subsets
gives a central operator. On shape $\lambda$ it is scalar with
value
$$
 \frac{f^{\lambda/(n-r)}}{f^\lambda}.
$$
Indeed the trace on one right irreducible is the dimension fixed
by $S_{n-r}$, the number of tableaux whose first $n-r$ entries
are in one row by restriction. This is zero for $d>r$.

For $k\le d\le r\le n/4$ write $\bar\lambda$ for the shape below
the first row. The numerator is at most
$\binom rd f^{\bar\lambda}$ by choosing the entries below that row.
The denominator is at least $\binom{n-d}d f^{\bar\lambda}$ by
putting the first $d$ entries in the top row, after which all these
choices are legal since $\lambda_2\le d$. Their ratio is at most
$(r/(n-d))^d\le(2r/n)^k$. Using $(4r/n)^k$ also covers $r>n/4$
by the trivial bound one.

For a unit $y$ in the range of $P_k$, Cauchy–Schwarz now gives
$$
 \sum_{|e|=r}|\langle y,H_e u\rangle|
 \le\frac{n\gamma}{r}\,
       \sqrt{\mathbb E_{|e|=r}\|L_e y\|^2}
 \le\frac{n\gamma}{r}(4r/n)^{k/2}.
$$
Summing and using $k\ge2$ gives
$$
       \|P_k H u\|\le n\gamma (4R/n)^{k/2}.                    \tag{1}
$$

## 2. A lower bound from disjoint intervals

Use $\ell(g)=\operatorname{inv}(g)$, $Q=e^{2t}$,
$[a]_Q=1+\cdots+Q^{a-1}$ and $Z_b(t)=[b]!_Q=\sum_{g\in S_b}Q^{\ell(g)}$.
The last equality follows by inserting the largest entry.
The normalized positive vector on $b$ letters is
$v_b(g)=e^{t\ell(g)}/\sqrt{Z_b(t)}$. Since the trivial isotype is
one dimensional, $Wv_n=e^{i\phi}u$ and
$$
                  Gu=i\phi'u-e^{-i\phi}Wv_n'.
$$

Choose a unit $z_b$ in a deformed isotype $\mu$ with
$b-\mu_1\ge k$. On a consecutive block $I$ of $b$ positions
fixing the exterior values leaves the internal order free. All
inversions other than the internal ones are constant on this
fiber. Thus the normalized conditional vector of $v_n$ is $v_b$.
Replace it by $z_b$ on each fiber, retaining the positive fiber
amplitudes, to obtain a unit vector $w_I$. Since $z_b\perp v_b$,
$$
             \langle w_I,v_n'\rangle=\langle z_b,v_b'\rangle.
$$
Two disjoint blocks give orthogonal witnesses. One can fix the
two value sets and the remaining word, leaving a product of two
conditional vectors, with $z_b$ on different factors.

The local Hecke action on the fiber is the right regular action
on relative orders. Its $\mu$ component can occur only in
global shapes $\lambda$ containing $\mu$. For an initial interval
this follows by fixing the tableau path after step $b$ in the
Young matrices. For a shifted interval, conjugation by the
invertible product $T_1\cdots T_{n-1}$ sends $T_i$ to $T_{i+1}$
for $i<n-1$ by the braid relations. Iterating gives equivalent
restrictions within every global shape. In particular
$n-\lambda_1\ge b-\mu_1$. Therefore $Ww_I$ lies in the range of
$P_k$ for **every** permitted $W$. Using $\lfloor n/b\rfloor$
disjoint intervals and (1) proves
$$
 \sqrt{\lfloor n/b\rfloor}\,|\langle z_b,v_b'\rangle|
       \le\|P_k Gu\|\le \delta+n\gamma (4R/n)^{k/2}.            \tag{2}
$$
For $b=3$ and the sign line, $k=2$ and the coefficient is
$-1/\sqrt{Z_3(t)Z_3(-t)}$ by the [signed inversion
sum](hecke-sign.md#1-the-sign-witness). Its magnitude exceeds
$1/128$ for $|t|\le1$. This proves the first bound.

## 3. A nonzero velocity in every two-row rectangle

For $b=2k$ use $\mu=(k,k)$ and the tableau $P$ filled along the
first row, then along the second. Let $z_{2k}=F_{2k}(t)^T|\mu,P,P\rangle$.
With the Gaussian binomial $G_{a,j}(x)=[a]!_x/([j]!_x[a-j]!_x)$,
we claim
$$
 \alpha_k(t)=\langle z_{2k},v_{2k}'\rangle
   =-\frac{Q^{k/2}\prod_{i=1}^{k-1}(1-Q^i)}
                {\sqrt{[k+1]_Q G_{2k,k}(Q)}}.                 \tag{3}
$$

### The matrix coefficient

In this irreducible write $U_i=e^t\rho_t(T_i)$, with eigenvalues
$Q,-1$, and $U_g=e^{t\ell(g)}\rho_t(T_g)$. The subgroup
$S_k\times S_k$ within the two rows has generators acting by $Q$
on $P$. Consequently
$$
 \langle P,U_g P\rangle=Q^{\ell(g)}d_j,\qquad
 j=\#\{a\le k:g(a)>k\},\qquad d_0=1 .
$$
Indeed a length-increasing left or right multiplication by a
subgroup generator multiplies the coefficient by $Q$. Reverse
the step for a decrease. The indicated count classifies the
double cosets since one can reorder positions and relabel values
separately within each half.

The sum of $U_h$ over $h\in S_{k+1}$ on the first $k+1$ letters
vanishes in this representation. Pairing $h$ with $s_i h$ and
using $U_i^2=(Q-1)U_i+Q$ puts the image in the common $Q$
eigenspace, which is absent by the width $k$ and restriction.
Write $h=u_l h_0$ with $h_0\in S_k$ and
$u_l=s_l\cdots s_k$ for $1\le l\le k+1$, including the empty
product. Lengths add, so acting on $P$ and dividing by $[k]!_Q$
gives $\sum_l U_{u_l}P=0$.

For $0\le j<k$ take $g$ increasing on its first $k+1$ positions,
with $k-j$ lower-half and $j+1$ upper-half values there.
Right multiplication by $u_l$ moves entry $l$ to the end of
these positions, increasing the length by $k+1-l$. The new
crossing count is $j+1$ for $l\le k-j$ and $j$ otherwise.
Apply $\langle P|U_g$ to the vanishing sum. After division by
$Q^{\ell(g)}$ this gives
$$
 Q^{j+1}[k-j]_Q d_{j+1}+[j+1]_Q d_j=0,\qquad
 d_j=\frac{(-1)^j Q^{-j(j+1)/2}}{G_{k,j}(Q)}.
$$

### Differentiating the length enumerator

Within double coset $j$, the length generating polynomial is
$$
                      [k]!_x^2 x^{j^2}G_{k,j}(x)^2 .
$$
Indeed sorting the two halves contributes the factorials.
There are $j^2$ forced inversions from the crossing values.
Inside each value half the choices going to the two position
halves contribute a binary inversion enumerator $G_{k,j}(x)$,
by separating off the final letter.

Set $D=x\partial_x$ and $b_j(x)=(-1)^j x^{j(j-1)/2}G_{k,j}(x)$.
The Gaussian Pascal recurrence gives
$$
 \sum_{j=0}^k b_j(x)y^j=\prod_{i=0}^{k-1}(1-yx^i)
$$
by expanding the final factor inductively. In particular the sum
at $y=1$ vanishes identically. With $d_j$ **fixed at $Q$**, the
function $a_j(x)=d_j x^{j^2}G_{k,j}(x)^2$ satisfies
$$
                  a_j(Q)=b_j(Q),\qquad
       (Da_j)(Q)=2(Db_j)(Q)+j b_j(Q).
$$
It follows that
$$
 \sum_g\ell(g)\langle P,U_g P\rangle
 =\left.D\left([k]!_x^2\sum_j a_j(x)\right)\right|_{x=Q}
 =[k]!_Q^2\sum_j j b_j(Q)
 =-[k]!_Q^2\prod_{i=1}^{k-1}(1-Q^i).
$$
The derivative of the normalization of $v_{2k}$ gives zero
against $z_{2k}$. Multiply this last sum by
$\sqrt{\beta_{(k,k)}(t)/Z_{2k}(t)}$. The
[trace weight](hecke-barrier.md#1-basis-trace-and-conventions)
is $Q^k/([k]!_Q^2[k+1]_Q)$, proving (3).

## 4. Consequence for the arity

Write $\tau=|t|$. The magnitude in (3) is unchanged by
$Q\mapsto Q^{-1}$ using $[a]_{Q^{-1}}=Q^{1-a}[a]_Q$.
Take $Q=e^{-2\tau}$ in that magnitude. For $\tau>0$,
$$
 \sum_{i\ge1}-\log(1-Q^i)
 =\sum_{j\ge1}\frac1{j(e^{2j\tau}-1)}
 \le\frac1{2\tau}\sum_{j\ge1}\frac1{j^2}\le\frac1\tau .
$$
Hence $G_{2k,k}(Q)=\prod_{i=1}^k(1-Q^{k+i})/(1-Q^i)\le e^{1/\tau}$
and
$$
     |\alpha_k|\ge\frac{\exp(-k\tau-3/(2\tau))}{\sqrt{k+1}} .
$$
For $12/\log n\le\tau\le1$ use $k=\lfloor(\log n)/(8\tau)\rfloor$.
This is $O(\log^2 n)$ and makes the left side of (2) at least
$n^{-1/4}\sqrt{\lfloor n/(2k)\rfloor/(k+1)}$, tending to infinity.
Already (1) forces linear arity under $\gamma\le n^A$.

To get the stronger bound near the full register, suppose
$n-R\ge\sqrt{2n(1+\log n)}$. For $k\le d\le r\le R$ write
$m=n-d$. The hook formula, equivalently the trace weight at zero,
gives
$$
 f^\lambda=\binom nd f^{\bar\lambda}
   \prod_{j=1}^m\left(1+\frac{\lambda'_j-1}{m-j+1}\right)^{-1}
 \ge \binom nd f^{\bar\lambda}\exp(-d(1+\log n)/m).
$$
Indeed $\lambda'_j-1$ is decreasing and $1/(m-j+1)$ increasing,
so the average product is at most the product of averages.
Together with the numerator bound in §1 this gives
$$
 \frac{f^{\lambda/(n-r)}}{f^\lambda}
 \le (r/n)^d e^{d(1+\log n)/(n-r)}
 \le (r/n)^{d/2},
$$
using $\log(n/r)\ge(n-r)/n$. Repeating the Cauchy–Schwarz step
gives $\|P_k H u\|\le n\gamma (1+\log n)(R/n)^{k/4}$.
For bounded $\delta$ the norm must exceed one for large $n$.
Thus $\log(n/R)\le4(A+2)\log(n)/k\le64(A+2)\tau$.
If $n-R<\sqrt{2n(1+\log n)}$ then $\log(n/R)=o(1/\log n)$
already. This proves the second bound.

At small parameters, (2) and (3) also give a continuous family
of tests. For each fixed $k\ge2$, $|\alpha_k|\ge c_k|t|^{k-1}$
on $|t|\le1$. If the error is at most half the left side of (2)
with $b=2k$, then
$\gamma R^{k/2}=\Omega_k((\sqrt n\,|t|)^{k-1})$.

The [tests](../../../tests/test_hecke_shapes.py) compare (3)
with Young matrix products, check the support and orthogonality
of the shifted witnesses and verify the fixed-space estimate
by direct averaging on small ordinary irreducibles.
