# Closing marked boxes with auxiliary columns

15 December 2026. Use the [crossed normalization and Schur
polynomial identity](../recoupling/crossed-hahn.md) throughout. This gives
an exact isometric factorization with a scalar exterior Hahn
transform in the middle, including all copy labels for four
rectangle-plus-box margins. The two changes of basis at its ends
still have unknown circuit cost. There is an exponential condition
number for one natural implementation even with just one marked
pair. Section 5 removes that particular source of large factors.
The [conditioning estimate](box-conditioning.md) bounds
the loss for that one-pair residue. A separate
[Schur circuit](box-decoder.md) handles both pairs for
sufficiently slowly growing height without implementing these
polar isometries.

## 1. Scalar contractions

Let $A=(r^p)$, $\rho=(r+1,r^{p-1})$, $E=(1^p)$, $D=(1^{p-1})$.
A marked pair means one row margin and one column margin equal
to $\rho$, with unmarked margins $A$. Work first with the top
row and first column marked. On the unitary group in $2p$
dimensions, the two external spaces on one side of the polynomial
identity combine to the type
$W=Q_\rho\boxtimes Q_A$ for $U(p)\times U(p)$. After extracting
the determinant characters this is the defining representation on
the first block. The input and output functions $F_i,G_j$ are
matrices on that space, with $G_j=\sum_i K_{ji}F_i$.

Take an auxiliary crossed problem with $D$ on the marked margins,
$E$ elsewhere. Each auxiliary factor is the determinant times the
dual of the marked defining representation, or just the determinant
on an unmarked block. Multiply one problem function by an auxiliary
function, contracting each side with the unit invariant pairing of
the defining representation and its dual. In coordinates this is
$\sum_{ab} F_{ab} B_{ab}/p$. The enlarged scalar margins are all
$L=((r+1)^p)$. Expand the resulting scalar in the $F'$ basis there,
$$
             F_i\cdot B_t=\sum_l (M_F)_{(l,t),i} F'_l .
$$
Use $G$ functions on all three spaces to define $M_G$ similarly.
These expansions exist since the enlarged functions are polynomial
and transform by the enlarged determinant characters. The Schur
decomposition of polynomials on the full matrix gives exactly the
$G'$ basis of these scalar functions. Its restriction to the unitary
group remains independent by Schur orthogonality.

Write $K'$ and $H$ for the enlarged and auxiliary crossed matrices.
Changing all three bases gives
$$
              M_G K=(K'\otimes H) M_F .                       \tag{1}
$$
The auxiliary matrix is a one-row Hahn transform after conjugating
the four column partitions and tracking signs. More directly one
can use the finite orthogonal matrix defined by its own recoupling.
The exterior Hahn formula applies to $K'$.

To see injectivity, take the cosine–sine representatives with
$c_a=\sqrt{z_a}$, $s_a=\sqrt{1-z_a}$. Commutation with diagonal
phases forces each marked function to be diagonal there. Use
ordered wedges, identifying $\bigwedge^{p-1}$ with the dual times
the determinant by the ordered complement sign. Up to a common
choice of incident line signs, the auxiliary input with upper left
column of height $t$, $0\le t<p$, has diagonal entries
$$
 B_t(a)=C_t(-1)^{p-1-t} c_a
   [w^t]\prod_{j\ne a}(1-z_j+w z_j),\qquad
 C_t=\frac{\sqrt{t!(t+1)!}\,(p-1-t)!}{(p-1)!\,p!}.           \tag{2}
$$
Indeed the four column heights in reading order are
$t,p-1-t,p-1-t,t+1$. Choose a subset of $t$ coordinates away from
$a$ for the first wedge. The next two use its complement away
from $a$, the last uses that subset together with $a$. The
shuffle signs occur twice and cancel. The negative off-diagonal
block gives the displayed sign. The four square-root densities
give $1/(\sqrt{t!(t+1)!}(p-1-t)!)$, and the normalized splittings
contribute $1/(\binom{p-1}t\binom p{t+1})$.

For distinct $0<z_j<1$, the $p$ polynomials in (2) are independent
by evaluation at $w=-(1-z_a)/z_a$. Therefore the contractions
determine every diagonal entry. Equivariance and the cosine–sine
decomposition extend equality from the open set to the group.
Hence $M_F$ and $M_G$ have full column rank. For
$V_X=M_X(M_X^\dagger M_X)^{-1/2}$ equation (1) yields
$$
          K= V_G^\dagger(K'\otimes H)V_F .                     \tag{3}
$$
The middle unitary sends the first isometric image exactly onto
the second one, so the inverse decoder would clean its workspace.

## 2. All four marked margins, including copies

Now let all margins be $\rho$. Use **two** auxiliary problems.
In the first routing, use $D$ at the top row and first column of
the first auxiliary problem and at the bottom row and second
column of the second problem. Use $E$ on every other margin.
In the other routing exchange the two column assignments.
The final scalar margins are $((r+2)^p)$. At each external
factor the three representations are $\det^r\otimes V$,
$\det\otimes V^*$ and $\det$ in one of the two possible orders.
Their map to $\det^{r+2}$ is the normalized pairing.
Take the direct sum of the two lifts, with the route retained.

At a generic radial representative the original matrix is supported
on entries $(a,b)\to (c,d)$ with $\{a,b\}=\{c,d\}$ as multisets.
The first routing recovers the diagonal entries by (2) twice. The
second recovers the swapped entries. Indeed permuting a row or
column block carries a cosine–sine representative into another
such representative up to diagonal signs and possibly exchanging
$z$ with $1-z$. The corresponding auxiliary matrices have their
single marked coordinate transported across the chosen blocks,
with the same full-rank evaluation property. This proves injectivity
even where both copy indices for the same $T$ are nontrivial.
Equation (3) holds with the direct sum of the two products
$K'\otimes H_1\otimes H_2$. No coordinates of the $K$ matrix are
needed to define either lift.

For a direct dimension check, the obvious one-route version
misses the opposite parity under transpose on radial matrices
whenever a nonzero skew-symmetric copy combination exists. Both
routes avoid any assumption of diagonalizability by a common
choice of copy bases.

## 3. An explicit one-mark input and a support rule for its output

Put $N=p+r-1$. An input has $\omega=\lambda\subseteq(r^p)$,
$\xi=\eta=\bar\lambda$ (rectangle complement), and
$\kappa=\lambda+e_i$. Use decreasing shifted coordinates
$x_j=\lambda_j+p-j$, set $m=x_i$, and
$$
        D_i=\frac{\dim Q_{\lambda+e_i}}{\dim Q_\lambda}
              =\prod_{j\ne i}\left(1+\frac1{m-x_j}\right).
$$
Admissibility is $m+1\notin X=\{x_1,\ldots,x_p\}$. Let $J$
be a subset of row indices with $|J|=t+1$, $i\in J$, and
$\tau=\lambda+1_J$ a partition. The enlarged scalar corner is
$\tau$. Then
$$
 (M_F)_{(\tau,t),(\lambda,i)} =
 \frac{ C_t\prod_{j\in J}(x_j+1)\prod_{j\notin J}(N+1-x_j)}
      {\sqrt{(m+1)D_i}}
     \prod_{j\in J\setminus i}\left(1+\frac1{m-x_j}\right),   \tag{4}
$$
with other entries zero. We choose the same real embeddings on
equal directed couplings.

For a derivation write $b_a=z_a/(1-z_a)$, $B=\operatorname{diag}(b_a)$.
On $Q_\lambda\otimes\mathbb C^p$ let $P_i$ project onto
$Q_{\lambda+e_i}$ and put
$\chi_i^a(B)=\operatorname{Tr}_{Q_\lambda}(P_i^{aa}Q_\lambda(B))$.
The two marked splittings, viewed as the maps from the vector
factor into $Q_{\lambda+e_i}\otimes Q_\lambda^*$, contribute
$p/\dim Q_{\lambda+e_i}$ together, by tracing $P_i$.
The other two determinant splittings contribute $1/\dim Q_\lambda$.
As in the [rectangular loop](../recoupling/crossed-hahn.md), the remaining
action of the four blocks is
$(-1)^{|\bar\lambda|}c_a\prod_j(1-z_j)^r\chi_i^a(B)$.
The density factor is
$\sqrt{\Delta_{\lambda+e_i}\Delta_\lambda}\,\Delta_{\bar\lambda}$.

Pair with (2) and remove $\prod(1-z_j)^{r+1}$. The remaining
character sum is
$$
 \sum_a b_a e_t(b_{\hat a})\chi_i^a(B)
   =\sum_{J\ni i,\ |J|=t+1}
      s_{\lambda+1_J}(B)
      \prod_{j\in J\setminus i}\left(1+\frac1{m-x_j}\right).
$$
Here $e_t$ is elementary symmetric and only partitions are kept.
Indeed the left side is $t+1$ times the trace with the first added
letter projected by $P_i$ in $Q_\lambda\otimes\bigwedge^{t+1}V$.
On a vertical strip, the squared amplitude of its first box being
in row $i$ is the product on the right divided by $t+1$, by the
[vertical skew word formula](../induction/exterior-lemma.md). Dividing by
the enlarged scalar normalization
$\Delta_\tau\Delta_{\bar\tau}/(\dim Q_\tau)^2$ (complement in
$L$) and using the hook and Weyl formulas gives (4). The two
off-diagonal signs multiply to the enlarged sign.

For the output let $u=(2^j,1^{2p-1-2j})$ be the auxiliary shape
and $\nu$ the enlarged one. In the array of the
[crossed proof](../recoupling/square-recoupling.md) take the four corners
in reading order $\rho,D,A,E$, rows coupled to $L,L$, columns
to $T,u$. Let $W_d$ be the ordinary coefficient, where $d$
couples $T,u$ to $\nu$. Then
$$
 (M_G)_{(\nu,u),T} =
 \frac{\Delta_\rho\Delta_A\Delta_D\Delta_E}{\Delta_L^2}
    \sqrt{\frac{\Delta_\nu}{\Delta_T\Delta_u}}
    \sum_d |W_d|^2.                                          \tag{5}
$$
To see the normalization, expand the product in
$Q_T\otimes Q_u$ by its tensor couplings to $Q_\nu$.
The projected determinant line has squared overlap on each copy
equal to the **crossed** coefficient squared for the array just
specified. In the tensor-slot model the canonical placement for
a direct-sum line of type $(a,b)\to c$ gives the factor
$\sqrt{\Delta_c/(\Delta_a\Delta_b)}$ multiplying its Specht map.
Test a single canonical placement of the four intersections,
with each Specht leaf on a fixed unit vector. Start on the $\nu$
line with the Specht vector built by the column tree using $d$.
Along the row tree this component has the factor
$\sqrt{\Delta_\nu/\Delta_L^2}\,W_d$ by Specht contraction.
Along the column tree the projection is the desired continuous
overlap times $\sqrt{\Delta_T/(\Delta_\rho\Delta_A)}
\sqrt{\Delta_u/(\Delta_D\Delta_E)}$. The column couplings are
multiplicity free, and testing on the matching Specht vectors
isolates them. Dividing gives the same dimension factor as the
crossed recoupling. The
resulting continuous recoupling factor is
$\sqrt{\Delta_\nu\Delta_\rho\Delta_A\Delta_D\Delta_E/
(\Delta_T\Delta_u\Delta_L^2)}\,W_d$.
Finally the polynomial normalizations contribute
$\sqrt{\Delta_T\Delta_u/\Delta_\nu}$.

There is a useful sparsity bound for fixed $j$. In each reflected
row pair of $T$ the sum is $2r$, except one pair with $2r+1$,
because $\rho$ occurs in $A$ times one box. In $\nu$ every sum
is $2r+2$. Thus $\nu-T$ adds two boxes per ordinary pair and one
in the exceptional pair. At most $j$ rows gain two boxes, since
$u$ occurs in the product of columns of heights $2p-1-j,j$.
For fixed $T,u$ the support is at most
$2\sum_{k=0}^j 2^k\binom{p-1}k$. In particular it is at most
two for $j=0$. This is not a uniform sparsity estimate as $j$ grows.

## 4. Why the raw polar implementation can be expensive

Take $p=r$ even. For every weighting $W$ of the auxiliary register
alone preserving column rank,
$$
 \kappa((I\otimes W)M_F)\ \ge            \sqrt{\frac{3}{4p}}\left(\frac43\right)^p .       \tag{6}
$$
Indeed take the consecutive shifted sites from $p/2$ through
$3p/2-1$, marking the largest. For each size $k=t+1$ only the
first $k$ rows can be increased. Distinct sizes give orthogonal
enlarged labels even after weighting. Choose $k$ maximizing the
norm of this weighted term. Compare with the configuration of
the top $k$ and bottom $p-k$ sites in $0,\ldots,2p-1$, again
marking the largest. The same prefix can be increased. Each of
the $p$ factorial ratios in (4) grows by at least $4/3$, since
each is increased by $p/2$ from a value at most $3p/2$.
The last product is $k$ in both cases. The old $D_i=p$ and
the new $D_i\le p$ by separation. The remaining square-root
factor loses at most $\sqrt{3/4}$ as a multiplier. The full
norm of the first column is at most $\sqrt p$ times the selected
term, and the second column has norm at least its corresponding
term. This proves (6).

Consequently a direct singular-value amplification estimate based
on the worst singular value is exponential for this choice of
lift. This leaves other normalizations and other realizations open.

## 5. A smaller lift by taking a residue

The large products in (4) can be removed **before** passing to
polar factors. Pick one distinguished radial variable $b_1=s$.
Multiply the partial character $\chi_i^1$ by the Vandermonde
$V(b)=\det[b_j^{p-l}]_{l,j=1}^p$. The exact identity is
$$
 V(b)\chi_i^1(B)=(-1)^{i-1}s^m
      \det[B_x(b_j,s)]_{x\in X\setminus\{m\},\ j=2,\ldots,p}
                                                               \tag{7}
$$
in decreasing row order, where
$$
 B_x(v,s)=\begin{cases}
 v^x-\dfrac1{m-x}\sum_{k=x+1}^{m}v^k s^{x-k},&x<m,\\[4pt]
 v^x-\dfrac1{x-m}\sum_{k=m+1}^{x}v^k s^{x-k},&x>m+1 .
 \end{cases}
$$
To prove this, multiply the character identity of §3 by $w^t$,
sum over $t$ and multiply by $V(b)$. The right side becomes the
determinant with row $i$ equal to $b_j^{m+1}$ and every other
row $x$ equal to $b_j^x[1+w b_j(1+1/(m-x))]$. Repeated exponents
vanish in the alternant. Put $w=-1/s$. The left side has just
the $a=1$ term, with factor $s\prod_{j>1}(1-b_j/s)$.
Clear the first column of the other rows by the marked row and
cancel these factors to obtain (7).

Let $B_m$ have as column $x$ the monomial coefficients of
$B_x(v,1)$, indexed by sites $0,\ldots,N$. Its columns are
orthogonal. The lower and upper sides have disjoint supports,
and on each side the columns are contrasts of an endpoint
against the average on an adjacent interval. Each sums to
zero and is constant on the support of the next shorter one.
The squared column norms are $1+1/(m-x)$, with product $D_i$
over the occupied unmarked sites. Let $U_m$ be the column-normalized
matrix on these sites.

Use a distinguished ordinary site $a$ and a descending $(p-1)$-subset
$Y$ as output. Define a matrix $J$ from one-marked inputs by
$$
 J_{(a,Y),(X,m)}=(-1)^{i-1}
          {\bf1}_{a+\sum Y=\sum X}\det U_m[Y,X\setminus\{m\}].
$$
The total-degree constraint fixes $a$. This is an isometry even
across different marks. To see it, define the matrix field on
$U(p)$ by the partial trace of $P_i(Q_\lambda(g)\otimes I)$
divided by $\sqrt{D_i}$. It is equivariant by conjugation and
diagonal on diagonal $g$. Schur orthogonality, the mutual
orthogonality of the projections $P_i$, and
$\operatorname{Tr} P_i=\dim Q_{\lambda+e_i}$ make these fields
orthonormal for the integrated Hilbert–Schmidt product. Weyl
integration contributes $|V|^2/p!$, summing equivalent diagonal
entries contributes $p$, and extracting the unmarked alternant
coefficients contributes $(p-1)!$. By (7) these coefficients
are exactly $J$.

The actual incoming radial lift in the **normalized one-row**
basis is, up to a common scalar,
$$
 S_{(a,Y),(X,m)} = J_{(a,Y),(X,m)}
     \sqrt{\frac{a+1}{m+1}}
     \frac{\prod_{x\in X}\binom Nx}
          {\binom Na\prod_{y\in Y}\binom Ny}.                 \tag{8}
$$
Indeed after multiplying by $V(z)$, each unmarked variable has
basis $(-1)^{N-y}z^y(1-z)^{N-y}/[y!(N-y)!]$.
For the marked variable use the same function at $a$ times
$\sqrt{z/(a+1)}$. This is the one-row basis for widths
$(N+1,N+1,N,N)$. The extra square root follows from
$\kappa=\lambda+e_i$ in the hook factors. Substitution of
(7) and $V(b)=V(z)\prod(1-z_j)^{1-p}$ gives (8).
Consequently the central scalar operation on this lift is the
product of a single marked Hahn transform with the $(p-1)$st
exterior power of the ordinary one. The output lift is obtained
by expanding the radial $G$ functions in the corresponding
Jacobi determinant basis. The same polar argument as in (3)
applies, since (8) is $J$ multiplied by invertible diagonal
matrices. Evaluating the output lift efficiently remains open.

There is no exponential norm growth in (8). On the support of
$J$, the multiset $Y\cup\{a\}$ is majorized by $X$ and
$Y\cup\{a+1\}$ by $(X\setminus\{m\})\cup\{m+1\}$.
For the first statement the monomials of $\chi_i^1$ are weights
of $Q_\lambda$ and multiplication by $V$ adds permutations
of $(p-1,\ldots,0)$. For the second, the monomials of
$b_1\chi_i^1$ are weights of $Q_{\lambda+e_i}$ since the
projector commutes with the total torus. In each case use the
partial-sum bound for weights and the triangle inequality for
sums of the largest coordinates.

Put $d(X,m)=\sum_{x\in X}\log\binom Nx-\tfrac12\log(m+1)$
and use the analogous sum on the marked multiset $(a,Y)$.
The two majorizations and convexity of $\log(k!)$ give
$d(X,m)\le d(a,Y)$. Indeed average the factorial inequalities
for ordinary and marked-increased sites and use the ordinary
one for $(N-x)!$. The multiplier in (8) therefore equals
$\exp(-|d(X,m)-d(a,Y)|)$ wherever $J$ is nonzero. This kernel
is the mean of $\exp(it(d(X,m)-d(a,Y)))$ for a standard Cauchy
variable $t$. Each such phase changes rows and columns of $J$
unitarily, so $\|S\|\le 1$. The [Gaussian norm comparison](box-conditioning.md)
gives the complementary lower bound
$[ep(1+4(N+1)^2)]^{-1/2}$ on the smallest singular value.
The [sharper one-pair bound and incoming circuit](box-input.md)
and [outgoing polynomial expansion](box-output.md) continue
this approach. The cost of implementing its outgoing polar
factor remains open. The [asymmetric circuit](box-balanced.md)
uses a different route for four marked margins.

The [dense reference](../../../experiments/box_closure.py) and
[tests](../../../tests/test_box_closure.py) check the one-marked identities
and the two-route radial separation argument. They do not imply
a sub-three-halves gate count.
