# A polynomial lower bound for the one-mark radial lift

Use $S$ from (8) of the [column closure](box-closure.md) with
$N=p+r-1$, $r\ge1$. Its singular values satisfy
$$
 \boxed{\displaystyle
     [e p(1+4(N+1)^2)]^{-1/2}\le s_{\min}(S)
     \le s_{\max}(S)\le1.}                                    \tag{1}
$$
Thus taking a residue changes the worst conditioning from at
least exponential in $p$ for the raw closure on squares to at
most polynomial. This estimate alone gives no gate bound for
the polar isometries. It applies to **one** marked row and column,
before the second pair introduces copy labels.

## 1. The radial part of a Gaussian norm

Write a generic matrix with square blocks of side $p$ as
$Z=\left(\begin{smallmatrix}A&B\\D&C\end{smallmatrix}\right)$.
Integrate each entry against the independent complex Gaussian
of density $\pi^{-1}\exp(-|z|^2)$. For a coefficient vector $u$
form the matrix polynomial $F=\sum_i u_i F_i$ of the one-mark
crossed input in the [Schur model](../recoupling/crossed-hahn.md).
It has values in the $p$-by-$p$ matrices and
$$
                   \mathbb E\|F\|_F^2=p^2\|u\|^2 .
$$
Indeed the matrix entries of $\sqrt{\Delta_\lambda}Q_\lambda$
on each block are orthonormal in this Gaussian inner product.
This follows by taking the homogeneous terms in the kernel
$\exp(\operatorname{Tr} Z^\dagger W)=
\sum_\lambda\Delta_\lambda\operatorname{Tr}(Q_\lambda(Z)^\dagger
Q_\lambda(W))$, using tensor powers and Schur–Weyl duality.
The four external splittings are isometries.

The four unitary changes of basis at the four block endpoints
can make $A,B,C,D$ upper triangular simultaneously. Indeed start
with a full invariant flag of $A D^{-1} C B^{-1}$ and transport
it around the cycle by the respective invertible maps. For a
generic matrix there are $p!$ possible orderings of the simple
spectrum. Choose one uniformly. Write the diagonal entries as
$a_j,b_j,c_j,d_j$, and put $P_j=a_j c_j$, $Q_j=b_j d_j$.
In triangular coordinates the diagonal density is proportional
to the product of standard Gaussians times
$$
          |\mathcal D|^2=\prod_{i<j}|P_i Q_j-Q_i P_j|^2 .
$$
The strictly upper triangular entries are independent standard
complex Gaussians. To verify the Jacobian, take angular
differentials in the four unitary groups modulo diagonal phases.
At a strictly lower position $(j,i)$, the four equations on
the complex angular variables of the four vertices have the form
$z_i\,dU_{\mathrm{head}}-z_j\,dU_{\mathrm{tail}}$ for each
edge, plus terms farther below the diagonal. Their determinant
up to sign is $P_iQ_j-Q_iP_j$. Process the farthest positions
first. The real Jacobian is the product of squared moduli and
the remaining triangular matrix variables have identity Jacobian.
The chart constants and flag count cancel by normalization.

In these bases $F$ is upper triangular by equivariance, and
$$
             \mathbb E\sum_j |F_{jj}|^2=p^2\|Su\|^2.           \tag{2}
$$
For detail, $\mathcal D=\prod Q_j^{p-1} V(P/Q)$ up to sign.
In the one-mark diagonal calculation the ordinary site
functions, after multiplying by this alternant, are now
$P_j^xQ_j^{N-x}/[x!(N-x)!]$. At the marked site multiply by
$a_j/\sqrt{x+1}$. These are orthonormal monomials for the
independent scalar Gaussians. This statement follows also by
replacing $b_j$ in the partial characters of the closure proof
by $P_j/Q_j$, and replacing the extracted $c_j$ there by $a_j$.
The hook prefactor is $p\gamma_p^2$ with
$\gamma_p=\prod_{k=0}^{p-1}k!$. For marked site one, (7)–(8)
of that proof give the unnormalized integral
$p^2\gamma_p^4(p-1)!\|Su\|^2$ including $|\mathcal D|^2$.
The integral of the Jacobian alone is $p!\gamma_p^4$ by the
same alternant expansion with degree $p-1$. Summing the $p$
equivalent diagonal terms proves (2). The common phase at fixed
$X$ on rotations comes from the negative off-diagonal block,
already absorbed in the signed one-row functions.

## 2. Controlling the missing upper triangular entries

On simultaneous diagonal matrices, equivariance under four
invertible changes of basis forces $F$ to be diagonal. On the
open orbit transport these lines by the four flags. In more
detail the determinant characters multiply all entries by
the same scalar, and after extracting them the polynomial
transforms by the left action at the first row and the inverse
action at the first column. Thus each spectral line on the first
column is sent to the corresponding line on the first row.
Decompose $F$ as the sum of the $p$ resulting rank-one maps.
By the squared triangle inequality it suffices to bound the
expected squared norm of each map by $C$ times its expected
squared diagonal entry. The total cost in squared norm will
then be at most $p C$ times (2). Treat the selected eigenline
first in the flag, which is allowed by exchangeability and
unitary invariance of each rank-one norm.

Label the four vertices first row, first column, second column,
second row by $1,2,3,4$. Write $a,b,c,d$ for the site-one
diagonals. The rank-one term in triangular bases is
$F_{11} e_1 w_2$, with left eigenrows $w_i$ normalized to have
first coordinate one. They solve
$$
 w_1 A=a w_2,\quad w_1 B=b w_3,\quad
 w_4 C=c w_3,\quad w_4 D=d w_2 .
$$
For spectator site $j>1$ let $v_i$ be the new coordinate of
$w_i$, and let $h_i$ denote its expected squared norm through
the preceding site, conditional on the diagonals. Initially
$h_i=1$. Put $L=ac Q_j-bd P_j$. Direct elimination gives
$$
 \begin{aligned}
 L v_1&=-ab c_j\delta+bd c_j\alpha+ab d_j\gamma-ac d_j\beta,\\
 L v_4&=-ac b_j\delta+cd b_j\alpha+bd a_j\gamma-cd a_j\beta,\\
 L v_2&=-b c_j a_j\delta+c b_j d_j\alpha
                  +b d_j a_j\gamma-c d_j a_j\beta .
 \end{aligned}
$$
Here $\alpha,\beta,\gamma,\delta$ are the preceding row vectors
contracted with the newly exposed Gaussian columns on their
respective edges. Their conditional cross moments vanish and
their mean squared moduli are $h_1,h_1,h_4,h_4$ respectively.
Consequently $h'_i=h_i+\mathbb E|v_i|^2$.

Absorb the factors $|L|^2$ for all these updates into the
Jacobian. The remaining polynomial, before taking absolute
squares, is
$$
       F_{11}\prod_{2\le i<j}(P_i Q_j-Q_i P_j)=a f .
$$
Here $f$ is alternating in the $p-1$ spectators, homogeneous of
degree $N-1$ in each pair $(P_j,Q_j)$. Indeed the partial character
at site one is symmetric over the others and has degree at most $r$
in each individual ratio. This follows from its weight support
in $Q_\lambda$, $\lambda\subseteq(r^p)$. After division by the
first $a$, the distinguished variables are polynomial as well.

For fixed distinguished variables integrate the spectator updates
against this alternating polynomial. Each local squared modulus
now means its Gaussian quadratic form on the normalized monomials
$P_j^i Q_j^{N-1-i}/[i!(N-1-i)!]$, $0\le i<N$. Denote by $X,Y$
the diagonal matrices $i+1,N-i$. Put $s=|bd|$, $t=|ac|$, and
let $G$ be the Gram matrix for multiplication by $L$.
It has diagonal $s^2X^2+t^2Y^2$ and absolute off-diagonal at
$i,i+1$ equal to $st(i+1)(N-i-1)$. The spectator updates,
including the Jacobian, have the following transfer coefficients:
$$
 \begin{aligned}
 h'_1&=(G+U)h_1+(N+1)|ab|^2 I h_4,\\
 h'_4&=(N+1)|cd|^2 I h_1+(G+U)h_4,\\
 h'_2&=G h_2+(N+1)(|c|^2Y h_1+|b|^2 X h_4),
       \qquad U=s^2 X+t^2 Y .
 \end{aligned}                                                \tag{3}
$$
Products with earlier updates mean tensor products on the
preceding spectator sites. For example $|a_jd_j|^2$ integrates to
$XY$, $|a_j c_j|^2$ to $X^2$, and $X+Y=(N+1)I$.
The passage to (3) is valid also for an entangled spectator
polynomial by expansion as a sum of elementary tensors.

Set
$$
 R=(s+t)(s X+t Y),\qquad H=G+R,\qquad
 B_0=1/\min(|ab|,|cd|).
$$
By positivity of the transfers, after $k$ sites the first and
fourth forms are bounded respectively by
$B_0|ab|H^{\otimes k}$ and $B_0|cd|H^{\otimes k}$.
Indeed $(|ab|,|cd|)$ is the positive eigenvector of the
two-by-two part, with common operator $H=G+U+(N+1)st I$.
Insert these bounds into the last equation of (3) and telescope
the difference of tensor powers. With $l=p-1$ this gives
$$
 h_2\ \preceq\ G^{\otimes l}
    +(N+1)\frac{B_0|bc|}{s+t}
                  (H^{\otimes l}-G^{\otimes l}).
$$
Only the alternating spectator subspace is tested. Section 3
gives $\det H/\det G\le2(N+1)$. Since $H\succeq G>0$,
the product of any $l$ eigenvalues of $G^{-1/2}HG^{-1/2}$ is
at most their total product. Taking exterior powers therefore
bounds the $H$ term by $2(N+1)$ times the $G$ term on this
subspace.

It remains to control the coefficient at the distinguished site.
In the rank-one integral one can restrict to $|d|\ge1$ at
cost at most $e$. Before integrating the upper entries, every
component of $\mathcal D F_{11} w_2$ is polynomial. The
denominators $L$ in the sequential solution are canceled by
the Jacobian alternant, and $F_{11}$ is a diagonal polynomial.
For a polynomial in $d$ the assertion follows by angular
orthogonality of the monomials and the standard Gaussian
tail probability $e^{-1}$, which is the smallest tail fraction
for any nonnegative integer radial degree. On this restricted set
$$
 |a|^2 B_0 |bc|/(s+t)
  = |a|^2\max(|c|/|a|, |b|/|d|)/(s+t)
  \le 1+|a|^2 .
$$
Extend the resulting upper bound to the full integral.
In the diagonal term $|a|^2 |f|^2$ times the product of
$|L|^2$, replacing $|a|^2$ by $1+|a|^2$ costs at most a factor
of two, again by monomial orthogonality in $a$.
This proves $C\le e[1+4(N+1)^2]$, as required for (1).

## 3. The determinant bound

A phase conjugation removes the phases on the two off-diagonals.
By homogeneity take $s=1$ and denote the other parameter by $t$.
Cauchy–Binet for the bidiagonal multiplication matrix gives
$$
   \det G/(N!)^2=\sum_{j=0}^N\binom Nj^2 t^{2j}.
$$
For $H$ the diagonal in one-based position $i$ is
$i(i+1)+(N+1)t+(N+1-i)(N+2-i)t^2$.
The off-diagonal magnitude at $i,i+1$ is $t i(N-i)$.
The leading $k$-by-$k$ determinant divided by $(k!)^2$ has
coefficients
$$
 \begin{aligned}
 [t^{2j}]&=\frac{k+1-j}{N+1-j}(N+1)\binom Nj^2,
                         &&0\le j\le k,\\
 [t^{2j+1}]&=\frac{k-j}{N-j}(N+1)\binom Nj\binom N{j+1},
                         &&0\le j<k .
 \end{aligned}
$$
Substitution in the tridiagonal recurrence
$D_k=H_{kk}D_{k-1}-t^2(k-1)^2(N+1-k)^2 D_{k-2}$ for the
undivided determinants proves these formulas with $D_0=1$,
$D_1=H_{11}$. At $k=N$ the odd sum is bounded by the even sum
by Cauchy–Schwarz. Hence $\det H/\det G\le2(N+1)$.
