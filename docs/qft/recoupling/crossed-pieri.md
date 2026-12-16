# Crossed Pieri blocks as multivariate finite-difference polynomials

15 December 2026. This gives an exact determinant for the
[crossed $9j$ transform](square-recoupling.md) whenever
$\alpha=(h),\ \beta=(k)$ are both rows. The other two shapes $R,S$
are arbitrary, subject to compatibility. This includes two different
old endpoints and any number of matches. All couplings are
multiplicity free by Pieri. We use the positive horizontal skew
vectors of [the same-sign tile](../induction/two-dimensional.md).

There are two determinants. The first has order the number of old
boxes removed from the common shape. The second has order at most
the number of distinct positive row lengths in the outer shape.
The polynomial degrees and both determinant identities are exact.
A scalar formula does not give the corresponding unitary circuit.
Section 5 exhibits an exponential normalization problem in a direct
implementation of the signed expansion.

## 1. Coordinates and statement

Write $A=R\cap S,\ B=R\cup S$ and $N=|R|+k=|S|+h$.
Take $H=N-|B|$. The nonempty case requires $H\ge0$ and
$B_{i+1}\le A_i$. Use the following strips, also denoting the
contents of their boxes by the same letters.
$$
 U=R/A,\quad V=S/A,\quad M=A/\kappa,\quad Q=T/B,\qquad
 u=|U|,\ v=|V|,\ m=|M| .
$$
Here $h=u+H,\ k=v+H,\ |Q|=H$. The input is any $\kappa$ with
$B_{i+1}\le\kappa_i\le A_i$, $m\le H$, and $H-m$ matches.
The output is any $T$ with $T_i\ge B_i,\ T_{i+1}\le A_i$ and
$|T|=N$. Equivalently, the input and output coordinates
$A_i-\kappa_i$ and $T_{i+1}-B_{i+1}$ range over the same integer
box with side maxima $A_i-B_{i+1}$ and total at most $H$.
The unassigned output mass goes in row one. Even $R=S$ a
staircase and $H=R_1$ already gives $2^{R_1}$ labels.

For $C,D$ disjoint content lists put
$$
 L(C,D)=\prod_{c\in C,d\in D}\left(1+\frac1{d-c}\right),
 \qquad \Delta_\lambda=d_\lambda/|\lambda|!.
$$
For $y\in M$ use the rational function
$$
 f_T(y)=\prod_i\frac{y-1-(T_i-i)}{y-1-(B_i-i)}.
$$
The denominator is nonzero. For $y$ in row $j$ of $M$ one has
$B_{j+1}-j<y\le B_j-j$. Take a common padding length, for
instance $\ell(B)+1$. One can also multiply
$\prod_{x\in Q}(x+1-y)/(x-y)$ as a rational function, cancel
common factors, then evaluate. **Cancel first** because $Q$ and
$M$ can have a common content.

The answer is
$$
 \begin{aligned}
 w_T&=H!\frac{\Delta_T}{\Delta_B}L(U\cup V,Q),\\
 D_M^2&=\frac{\Delta_\kappa}{\Delta_A}
           \frac{(H-m)!}{H!}L(M,U\cup V),\\
 P_M(T)&=\frac{\det[\,f_T(y)(y+1)^j-y^j\,]_{y\in M,\ 0\le j<m}}
                    {\det[\,y^j\,]_{y\in M,\ 0\le j<m}},\\
 \boxed{\displaystyle K_{T,M}=\sqrt{w_T}\,D_M P_M(T).}        \tag{1}
 \end{aligned}
$$
Use positive square roots. No permutation of the $y$'s changes
the quotient. Empty determinants are one, so the vacuum column
$M=\varnothing$ is $\sqrt{w_T}$. The functions $D_MP_M$ are
orthonormal for $w_T$, since the crossed transform is unitary.
Each $f_T(y)$ is affine in the coefficients of
$\prod_i(z-T_i+i)$, with the leading two coefficients fixed.
Thus $P_M$ is multivariate of degree at most $m$ in those spectral
coordinates. Its highest homogeneous piece before restriction to
the finite support is the product of the linear parts of the
$m$ evaluations, by the translation invariance of the Vandermonde.
The one-variable case includes the Johnson scheme. In general
the law is coupled and there is no product-measure assumption.

## 2. Projecting once and resolving the overlap size

Let $W_M$ be the ordinary recoupling overlap in (3) of
[the array formula](square-recoupling.md). Above the same
prefix $\kappa$, on the right start with the two normalized
horizontal words on $(U\cup M,V\cup Q)$, on the left with
$(V\cup M,U\cup Q)$. Their respective first groups have sizes
$u+m,v+m$. Use the symmetric projector on all
$d=u+v+H+m$ remaining labels between them. Multiply its matrix
element by $\sqrt{\binom d{u+m}\binom d{v+m}}$.

First evaluate by the normalized horizontal word on $T/\kappa$.
The concatenation formula for the horizontal skew amplitudes gives
$$
 G_0(T)\,b(M)\prod_{y\in M} f_T(y),\quad
 G_0^2=L(U,V)L(V,U)L(U\cup V,Q),\quad
 b(M)^2=L(M,U\cup V).
                                                               \tag{2}
$$
Indeed splitting a horizontal strip into earlier $C$ and later
$D$ contributes $\sqrt{L(C,D)/\binom{|C|+|D|}{|C|}}$.
If $T/\kappa$ is not horizontal the projector vanishes. In that
case $T_{i+1}>\kappa_i$ for some $i$ and the factor at
$y=T_{i+1}-i\in M$ is zero, as required.

Alternatively average the permutation matrix elements of that
projector. Group them by intersection size $r$ of the two first
groups after permutation. Each choice is equivalent to the stable
representative preserving $r$ common first labels and exchanging
the two residual groups. This uses the trivial characters within
both pairs of groups. Its probability in the average is
$$
 \frac{\binom{u+m}r\binom{k}{v+m-r}}{\binom d{v+m}} .
$$
A common first path of $r$ letters must end at some
$\kappa\subseteq\nu\subseteq A$. Set $J=A/\nu\subseteq M$ and
$j=|J|=m-r$. This common path is the same unit horizontal vector
on both sides. Its respective splitting factors are
$$
 \sqrt{\frac{L(M\setminus J,U\cup J)}{\binom{u+m}r}},
 \qquad
 \sqrt{\frac{L(M\setminus J,V\cup J)}{\binom{v+m}r}} .
$$
The unsplit part of the matrix element is $W_J$. It has
$H-j$ common final slots, exactly the remaining matches.
Multiplying the binomial normalizations and probabilities gives
$$
 C_j=\frac{\sqrt{h!k!}}{\sqrt{(u+j)!(v+j)!}\,(H-j)!}.
$$
Define $B(M,J)=L(M\setminus J,J)$. The numerator of the two
splitting factors gives $B(M,J)b(M)/b(J)$. Equating with (2)
and canceling $b(M)$ gives
$$
 G_0(T)\prod_{y\in M} f_T(y)
     =\sum_{J\subseteq M} B(M,J)\,C_j W_J(T)/b(J).
                                                               \tag{3}
$$
The nonzero subsets are exactly the suffixes of the consecutive
content chains in $M$, because omitting a successor while selecting
its predecessor yields a zero factor. Consecutive chains coincide
with the nonempty rows of this horizontal strip. Each suffix
choice defines an allowed $\nu$. Here and below terms of zero
coefficient may be omitted without defining an invalid channel.

## 3. Inversion and normalization

For $J\subseteq I\subseteq M$ splitting the cross factors gives
$$
 B(M,I)B(I,J)=B(M,J)B(M\setminus J,I\setminus J).
$$
Moreover $\sum_{|I|=l} B(M,I)=\binom ml$. To see the latter,
shift each row variable $y$ of the Vandermonde by one or zero.
The ratio for shifting exactly $I$ is $B(M,I)$. The generating
determinant with rows $y^j+t(y+1)^j$ has upper triangular change
of monomial coefficients with diagonal $1+t$. The two identities
show that the inverse binomial matrix has entries
$(-1)^{m-j}B(M,J)$. Applying this inverse to (3) and expanding
the rows of the determinant in (1) yields
$$
           C_m W_M(T)/b(M)=G_0(T)\,P_M(T).
$$
The square of the crossed normalization in the array formula is
$$
  \frac{\Delta_T\Delta_\kappa}{\Delta_R\Delta_S}
   \frac{h!k!}{(u+m)!(v+m)!(H-m)!}.
$$
Finally
$L(U,V)L(V,U)=\Delta_R\Delta_S/(\Delta_B\Delta_A)$.
For example, take the Vandermonde formula for $\Delta$ with
common padding. Individual factorials cancel. Adding one box
to each of two different rows contributes the ratio
$1-1/(x-y)^2$ for the two new contents $x,y$. Telescope over
the disjoint additions in $U,V$. These identities give exactly (1).

## 4. Compressing a long determinant by finite differences

The determinant of order $m$ can be large for a very long row.
Keep only the $d$ indices with $T_i>B_i$, putting $b_i=B_i-i$
and $t_i=T_i-i$. If $m=0$ use $P_M=1$. Otherwise $H>0$ and
$d\ge1$. Each changed row beyond the first needs a strict
descent of $B$ immediately above it. Hence $d\le1+\sqrt{2N}$.
Define disjoint integer intervals
$E_i=[b_i+1,t_i+1]$, and set
$$
 Z(z)=\prod_{a\in\cup E_i}(z-a),\quad
 q(z)=\prod_{y\in M}(z-y),\quad
 L_i(g)=\sum_{a\in E_i}\frac{g(a)}{Z'(a)}.
$$
Use any $d-1$ intervals as the rows of both determinants below.
Then
$$
 P_M(T)=
 \frac{(-1)^{m(d-1)}\prod_{j=0}^{m-1}(j-H)}
      {\prod_{y\in M}\prod_i(y-b_i-1)}
 \frac{\det[L_i(q(z)z^j)]_{0\le j<d-1}}
      {\det[L_i(z^j)]_{0\le j<d-1}} .                        \tag{4}
$$
This quotient uses empty determinants for $d=1$.

For a proof define
$$
 E g(z)=\prod_i(z-t_i-1)g(z+1)-\prod_i(z-b_i-1)g(z).
$$
In $E z^j$ the highest surviving term is $(j-H)z^{j+d-1}$ for
$j<m$. The polynomials $E z^j$ and the first $d-1$ monomials
therefore form a basis through degree $m+d-2$. Each $L_i$
annihilates $E g$ by telescoping consecutive residues inside its
interval. On this polynomial space $\sum_i L_i=0$ by the decay
of $g/Z$ at infinity.

For invertibility on polynomials of degree at most $d-2$, suppose
all $L_i(g)=0$. By partial fractions on each interval,
$g(z)/Z(z)=F(z+1)-F(z)$ with $F$ strictly proper, having possible
simple poles at the $H$ sites obtained by deleting each left
endpoint. For instance the residue of $F$ at the next site equals
the preceding residue plus the residue of $g/Z$ at the current
site, starting with zero. The sum-zero condition closes each
interval. Since $g/Z=O(z^{-H-2})$, the leading Laurent power
forces $F=O(z^{-H-1})$. This implies $F=0$, hence $g=0$.

Now compute the coefficient determinant of the columns
$[E z^j]_{j<m},[q z^j]_{j<d-1}$ in increasing monomial order.
Modulo $q$ its leading $m$ columns give the evaluation determinant
in (1) multiplied by $\prod_{y,i}(y-b_i-1)$, after dividing out
the Vandermonde. The other columns are monic of consecutive
degrees starting at $m$. Alternatively move these columns to
the front and reduce modulo the image of $E$ using $L_i$. The
pivots $j-H$, the block permutation sign and the quotient of
the two small moment determinants give (4). These are scalar
identities in exact arithmetic. Alternating residue sums can
be ill-conditioned.

## 5. A limitation of direct implementation

The nonzero terms in $\sum_J(-1)^{m-j}B(M,J)\prod_{y\in J}f_T(y)$
have nonnegative magnitude before the displayed sign, by (2).
Also
$$
           \sum_T w_T\prod_{y\in J}f_T(y)=1
$$
by (3), orthogonality to the vacuum and $C_0W_0=G_0$.
Consequently replacing the summand signs by plus before summation
gives a matrix whose column at $M$ has overlap **$D_M2^m$**
with the normalized vector $\sqrt w$.

Take $R=S=\lambda$, $h=k=H\le\lambda_1$ and choose an admissible
$m=h$. Then $D_M^2=\Delta_\kappa/(\Delta_\lambda h!)\ge1$.
Indeed $\Delta_\kappa/h!$ is the sum of $\Delta_\rho$ over all
horizontal additions of $h$ boxes by induction and Pieri. This
includes $\rho=\lambda$. Thus the positive envelope norm is at
least $2^h$, even on staircase families with exponentially many
labels. An overlap encoding evaluating the signed subset terms
as separate orthogonal records with a phase per record would be
a contraction also after removing those phases. Its normalization
must therefore be at least $2^h$. This rules out that route via
polynomially bounded amplification. It does not rule out a direct
unitary polynomial transform.

The [existing stream](../induction/two-dimensional.md) remains available
at cost $\widetilde O(\sqrt N+\min(h,k)(1+\sqrt N))$ or with the
smaller row cap in place of the per-step square root. The new
formula gives no uniform sub-three-halves gate bound by itself.
For both carriers vertical, transpose the diagrams and track the
Young sign twist in the chosen embeddings. The formulas above and
the numerical checks use horizontal carriers throughout.

The [exact reference](../../../experiments/crossed_pieri.py) and
[tests](../../../tests/test_crossed_pieri.py) compare the two determinants,
the subset expansion, orthogonality by rational arithmetic, the
actual signed stream and an independent direct crossed $9j$.
They include tied contents, different old shapes, empty strips,
a 17-dimensional multivariate block and removals of length 40.

## 6. A two-variable test for separation

A finite-difference determinant need not separate into a single
sweep of conditional one-variable transforms. Take $R=S=(2,1)$
and $h=k=5$, so each side has two binary coordinates. In increasing
lexicographic order of the shapes on each side, equation (1) gives
$$
 3360\,|K|^{\circ 2}=
 \begin{pmatrix}
 288&576&576&1920\\
 1512&1029&189&630\\
 160&180&2420&600\\
 1400&1575&175&210
 \end{pmatrix}.
$$
Suppose a first transform changes $x\to u$ controlled by $y$,
then a second changes $y\to v$ controlled by $u$. Fixing $u,y$
leaves a rank-one matrix of probabilities indexed by $v,x$,
since the probability factors as $|A_y(u,x)|^2|B_u(v,y)|^2$.
Arbitrary input and output permutations allow three partitions
of the columns into pairs and three of the rows. For each of
the nine choices take the largest absolute determinant among
its four submatrices. The smallest of these maxima is $574560$
on the displayed integer scale, verified by the exact test.
In particular the circuit cannot match $K$, even allowing any
phases on its coordinates. Clean isometry error $\epsilon$
changes each probability by at most $2\epsilon$, hence a
two-by-two probability determinant by at most $8\epsilon$.
This forces $\epsilon\ge574560/(8\cdot3360^2)>1/160$ for this
architecture. It leaves open revisiting coordinates or keeping
a larger intermediate quantum register.
