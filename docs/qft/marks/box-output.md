# A Jacobi flag for the outgoing one-mark lift

15 December 2026. Use $A=(r^p)$, $\rho=(r+1,r^{p-1})$ with
$R=S=\rho$, $\alpha=\beta=A$ and $N=p+r-1$. This solves the
outgoing **algebraic** expansion in §5 of the
[one-mark residue construction](box-closure.md) in two ways.
Both avoid the high-rank Schur transform. The cost of the needed
coherent orthogonalization remains open. This note treats one
marked pair, before the second pair introduces repeated copies.

## 1. Exact ordered orthogonalization

Index columns by a decreasing $p$-subset $X$ of $0,\ldots,N$
and a mark $m=x_i\in X$ with $m+1\notin X$. Use ascending
lexicographic order on $(\sum X,X,m)$, comparing entries of $X$
from largest down. Set $\lambda_i=x_i-p+i$. The output shape is
$$
   T=(r+\lambda+e_i,\ r-\operatorname{rev}\lambda).
$$
Indeed $T/A$ with content $\rho$ splits into two components in
disjoint rows and columns, since every column beyond $r$ has at
most $p$ boxes. Determinant duality with the lower component
reduces the top component to adding a single box. This proves
the parametrization including $m=N$.

Use row labels $(a,Y)$, with $0\le a\le N$ and $Y$ a decreasing
$(p-1)$-subset of the same sites. In the following all polynomial
degrees are actual degrees, in contrast with the complementary
output indices of the [one-row Hahn matrix](../recoupling/hahn-circuit.md).
Let $J$ be the unweighted Helmert isometry from §5 of the
residue construction, in the indicated column order. Define
$$
  B_t[j,x]=
  \begin{cases}
   \displaystyle \sqrt{2j+t+1}\frac{x!(x+t)!}{(x-j)!(x+j+t+1)!},
     &j\le x,\\
   0,&j>x .
  \end{cases}
$$
These are the coefficients of $z^x$ for the positive-leading
orthonormal shifted Jacobi basis with weight $z^t$, by Rodrigues'
formula and integration by parts. Write $\operatorname{qf}$ for
the orthonormal columns of a thin QR with positive diagonal.
The outgoing Haar isometry and the physically scaled lift are
$$
 \begin{aligned}
 Q&=\operatorname{qf}\big[(B_1\otimes\bigwedge^{p-1}B_0)J\big],\\
 d(a,Y)&=\left[(N+2+a)\prod_{j\in Y\sqcup\{a\}}
                  (N-j)!(N+1+j)!\right]^{-1/2},\\
 S_G[(a,Y),(X,m)]&=(-1)^{\binom p2}
                 \frac{d(m,X\setminus\{m\})}{d(a,Y)}
                    Q[(a,Y),(X,m)] .                          \tag{1}
 \end{aligned}
$$
The product uses a multiset. In particular if $a\in Y$ its two
copies both contribute. If $H_0,H_1$ are the one-row crossed
transforms for $(N,N,N,N)$ and $(N+1,N+1,N,N)$ with the **row**
indices reversed to give degrees, then
$$
 S_G K=(H_1\otimes\bigwedge^{p-1} H_0) S_F .
$$
Here $S_F$ is exactly (8) of the residue construction.

## 2. Why this basis resolves the marked lines

At the paired rotations of the [Jacobi proof](../recoupling/crossed-spectral.md)
use $z_j=c_j^2$, $V(z)=\det[z_j^{p-i}]$ and mark coordinate
one. Divide each diagonal outgoing coefficient by $c_1$.
The resulting polynomials are symmetric in the unmarked variables.
There are $(r+1)\binom{N}{p-1}$ monomial orbits with individual
degree at most $r$ in each variable. Write an orbit as exponents
$u$ with the first entry distinguished. Sorting $u$ gives a
partition $\lambda$ and marking the first occurrence of $u_1$
gives precisely one $(X,m)$. The sorted $u+e_1$ then equals
$\lambda+e_i$. In particular these orbits use exactly the
column indices in §1.

For the outgoing coefficient, restrict to $U(2)^p$. A contributing
highest pair has entries $(r+d_j+\epsilon_j,r-d_j)$ where
$\epsilon_1=1$, $\epsilon_j=0$ otherwise. The rotation coefficient
after extracting $c_1$ has degree at most $d_j$ in each variable,
by expanding a determinant twist times a symmetric power.
Its leading coefficient is positive since the two weights agree
on both sides. The coefficient uses the same vector on both
sides, so each summand has a nonnegative squared projection as
its multiplier. Dominance of the highest weight of $Q_T$ on
the upper and lower subsets separately gives
$$
      u\preceq_w \lambda,\qquad
      u+e_1\preceq_w \lambda+e_i
$$
for every monomial, where weak submajorization compares the sums
of the largest $j$ entries for every $j$. The first bound follows
from the lower weights $r-d_j$ and the second from the upper ones.
Thus the support is triangular in the order of §1. In particular
within a given $\lambda$ the larger mark comes later.
Orthogonality follows from Schur orthogonality on $U(2p)$ and
the cosine–sine decomposition. The Hilbert–Schmidt product of
the matrix fields is bi-invariant under the block groups.
The fields are diagonal on the radial slice, with equal integrals
at all $p$ distinguished choices, by pair permutations. After
dividing by $c_1$ the weight is $z_1|V(z)|^2$. All fields are
nonzero and triangular in a square list, so each top monomial
must occur. Its coefficient is positive.

By (7) of the residue construction, the columns of $J$ in
the marked monomial and spectator alternant basis are precisely
$V(z)\chi_i^1(z)/\sqrt{D_i}$. Here $\chi_i^1$ is the partial
character of the projector onto $Q_{\lambda+e_i}$ in
$Q_\lambda\otimes\mathbb C^p$. Its monomials have the same
two support bounds, by the weights of these two representations,
and nonnegative coefficients by the projector trace. Independence
of $J$ forces a positive top term at every index. Consequently
both triangular lists give the same positive orthogonalization.
Multiplying by $V$ moves the weight to $z_1$ and expanding
monomials in the Jacobi basis gives the first line of (1).
The unmarked alternants have common squared norm $(p-1)!$.

For the normalization put $\gamma_j=\prod_{h=0}^{j-1}h!$ and
$Z=\int |V(z)|^2\,dz$. The norm of the coefficient vector of
$\sqrt{\Delta_T}$ times the marked matrix coefficient after
multiplying by $V$ and dividing by $c_1$ is
$$
 p\sqrt{\frac{\Delta_T Z}{p!\dim Q_T(2p)}}
           =p\gamma_p^2\,d(m,X\setminus\{m\}).
$$
Indeed the full matrix field has Haar squared norm
$p^2/\dim Q_T(2p)$ before scaling. The hook and Weyl factors
cancel to $\gamma_{2p}$ divided by the product of shifted
factorials, and $\gamma_{2p}Z/p!=\gamma_p^4$ by the shifted
Legendre norm calculation. The one-row outgoing polynomials
carry exactly the row multipliers $d(a,Y)$ by the same
calculation in rank one. The incoming convention factors out
$(-1)^{\binom p2}p\gamma_p^2$ from the decreasing-order
alternant. This proves (1) with the sign in that convention.

The ratio in (1) is at most one wherever $Q$ is nonzero.
Indeed multiplying by $V$ adds a permutation of the staircase
to the monomials. Changing to Jacobi polynomials only lowers
degrees. Thus the two weak submajorizations persist for
$Y\sqcup\{a\}$ versus $X$, and for their marked increments.
Apply them to the two convex functions $\log((N-x)!)$ and
$\log((N+1+x)!)$, using the first at unincremented sites and
the second at incremented sites. For clarity, the first
function alone is decreasing. Add $x\log N$ to it and subtract
$x\log N$ from the second so both are nondecreasing. The linear
terms cancel up to the common increment. Hence on the support
the multiplier equals $\exp(-|\log d_{\rm row}-\log d_{\rm col}|)$.
As in the incoming case this is an average of diagonal unitary
phases by the Cauchy characteristic function. Consequently no
large norm is introduced by the change from Haar to physical
coordinates.

## 3. A second formula without the monomial moment matrix

The image of $Q$ is exactly the kernel of **coincidence evaluation**
in the Jacobi basis. Take one distinguished variable of degree
at most $N$ and $p-1$ alternating spectators of individual degree
at most $N$. Set the first spectator equal to the distinguished
variable. Vanishing identically is equivalent to divisibility
by $V$, since spectator coincidences already vanish and all
marked coincidences are then equivalent. Division restores
the full orbit space of §2. To test the condition it suffices
to evaluate this pair at $2N+1$ distinct points, retaining
coefficients in the spectator alternants of size $p-2$. Write
$P$ for the orthogonal kernel projector. For $p=1$ use $P=I$.

Put $\ell_t(j)=4^{-j}\sqrt{2j+t+1}\binom{2j+t}j$ and set
$$
 E=\operatorname{diag}\left(\ell_1(a)\prod_{j\in Y}\ell_0(j)\right)J .
$$
Then $E^\dagger Q$ is upper triangular with positive diagonal.
Indeed each column of $J$ uses a single total degree, so testing
a higher degree gives zero. At equal degree multiplying by
these leading coefficients recovers the homogeneous monomial
part up to the same positive power of four. Its coordinates in
the orthonormal $J$ basis use only earlier or equal columns by
the two triangular flags of §2, with positive diagonal.
It follows that $PE=Q(E^\dagger Q)^\dagger$, giving
$$
              Q=\operatorname{qf}(PE\,R)\,R ,
$$
where $R$ reverses the columns. This is a reverse orthogonalization
of a projection of a weighted isometry. It avoids the tiny
diagonal pivots of the monomial moment matrix. A quantitative
bound on the least singular value of $PE$ and a low-cost circuit
for $P$ would still be required for a gate estimate.

The [reference](../../../experiments/box_output.py) computes both formulas.
The [tests](../../../tests/test_box_output.py) compare the signed intertwining
identity with direct Young subductions, verify agreement of the
two flags, and check the physical lift singular values against
the incoming lift independently of the crossed entries.
