# A square spectator and a four-step incidence formula

Fix the two ordinary margins of the
[crossed block](../recoupling/square-recoupling.md#1-the-nine-shapes-and-the-six-multiplicity-indices)
to $R=(2,2)$. On the two marked margins take $\alpha,\beta\vdash k$
of **height at most two**. A content-weighted edge deletion gives a
determinant for the change from incoming channels to total Young lines.
It has at most ten rows, even for unbounded $k$. The signs below use
positive orthogonalization in a specified incoming basis. They are
compatible with the signed classical arrows within this family.

This is a two-axis calculation. A fixed right copy on four positions
in the [packet promise](frame-packets.md) supplies neither a second
square margin nor the two height bounds. Section 5 gives an exact
failure of the same deletion rule without the bounds.

## 1. The formula

Write $D\eta=(2-\eta_2,2-\eta_1)$, dropping zeros. Use the array
$$
 \begin{array}{cc|c}
  D\eta & \eta & R\\
  \eta & \lambda & \alpha\\ \hline
  R & \beta & T
 \end{array}
 \qquad h=|\eta|,\quad r=|\lambda|=k-h.
$$
These are precisely the incoming channels with $\eta\subseteq R$
and $c^\alpha_{\eta,\lambda}c^\beta_{\eta,\lambda}>0$. Indeed each
ordinary fork has complementary factors by determinant duality on
$GL_2$. The other forks are lines by the two-row tensor rule.
For $\eta=(e,f)$ and $\lambda=(a,b)$, that rule gives
$(a+e-t,b+f+t)$ with $0\le t\le\min(a-b,e-f)$. For fixed $\alpha$
there are at most $e-f+1$ choices of $\lambda$, summing to ten
over the six $\eta$.

In any real orthonormal incoming basis, fix the carrier indices and
let $K$ be the sum of all transpositions on $4+k$ letters. We need
only the part deleting one marked-to-marked edge. Define
$$
 N_{ji}=
 \begin{cases}
 K_{ji}/(2+c(x))&
 \eta_j=\eta_i+x,\quad\lambda_j=\lambda_i-\square,\\
 0&\text{otherwise},
 \end{cases}
 \qquad Z=\sum_{q=0}^4\frac{N^q}{q!},\qquad G=Z^\mathsf T Z,       \tag{1}
$$
where $c(x)$ is column minus row. Order by **decreasing** $r$,
breaking ties arbitrarily. For $I=\{1,\ldots,i-1\}$ and
$J=I\cup\{i\}$ put
$$
 \boxed{\displaystyle
 U_{ji}=
 \frac{\det\begin{pmatrix}G_{I,J}\\ Z_{j,J}\end{pmatrix}}
      {\sqrt{\det G_{I,I}\det G_{J,J}}}.}                       \tag{2}
$$
The empty determinant is one. The columns of $U$ are the unit
vectors of the respective totals
$$
                   T_i=(2+\lambda_{i,1},2+\lambda_{i,2},\eta_i).
                                                                    \tag{3}
$$
Thus $U$ determines the ordinary crossed block transposed, ordered
by (3), up to one sign per column. The orientation is fixed by
positive inner product with $Z_{\cdot i}$. A prescribed convention
for the outgoing LR embeddings can differ by signs.

As in the [column determinant](merge-determinant.md), the useful
part of the formula is the incidence matrix. Equation (2) is the
ordinary Gram determinant for its orthogonalization. Indeed the
numerator subtracts the projection onto the preceding columns and
multiplies by $\det G_{I,I}$. The determinant ratio gives the
residual norm. All leading Gram matrices are positive since $N$
is strictly triangular.

## 2. Why (3) is the classical arrow

Every occurring total contains $R$ and has $T_3\le2$. Otherwise
column three in $T/R$ would require three distinct entries in
an LR filling of content $\alpha$. Thus the skew shape consists
of the separated upper right and lower left diagrams. The lower
one has height at most two by the same column test in column one.
The skew Schur function factors, so the multiset of totals with
their two copy indices is exactly (3), each occurring once.

Take a permutation realizing an incoming channel. Delete all
marked-to-marked edges. The remaining word has shape $(2,2,\eta)$.
Indeed any increasing chain stays within one of the ordinary
position or ordinary value margins, so has length at most two.
The first four positions give $R$. The remaining recording skew
diagram is now straight below $R$ and rectifies to $\eta$, the
shape of that suffix. Restoring the deleted subword of shape
$\lambda$, Greene's rule bounds every initial row sum by the sum
of the two corresponding bounds. This gives dominance by (3).
The [classical arrows](merge-six.md#3-making-all-the-deformed-labels-classical-at-once)
are a bijection, and the upper bounds already give the exact
multiset of totals. Summing each dominance inequality over all
channels forces equality throughout.

## 3. A polynomial deletion operator

Multiply the physical permutation by its sign. This transposes
every shape and negates $K$. In this section and the next use the
**transposed** labels, so $\alpha,\beta$ have width at most two
and the desired total is $(2+\eta_1,2+\eta_2,\lambda)$. The
ordinary square is unchanged.

Use matrix variables
$$
                  M=\begin{pmatrix}A&B\\ C&D\end{pmatrix},
                  \qquad H=CA^{-1}B ,
$$
with $A$ two by two and $D$ of size $k$ by $k$. Give monomials
the Fischer inner product, orthogonal with squared norm the
product of their exponent factorials. The degree $4+k$ polynomial
space is the symmetric power of the row and column tensor product.
By Schur–Weyl duality it pairs equal Schur functors on the two
axes. Equivalently take invariants for simultaneous permutations
of the $4+k$ row and column factors. Keeping the four marginal
types gives exactly the crossed multiplicity space, since
restricting to the four blocks first pairs equal types separately
in each block. This also identifies $K$ with the sum of exchanges
of row factors. One can first take all alphabets large and then
restrict the two ordinary alphabets to dimension two. This retains
their entire multiplicity space since $R$ has two rows.

Write $S_\nu(X)$ for the span of matrix entries of the Schur
functor of $X$. Before taking the marked types, the incoming
$(\eta,\lambda)$ space is
$$
                  \det(A)^2\, S_\eta(H)\,S_\lambda(D).          \tag{4}
$$
In fact $\det(A)^2 S_\eta(A^{-1})$ is polynomial of type
$D\eta$ by complement duality. Composition with $C,B$ supplies
the other two equal corners. The pullback on $S_\eta(H)$ is
injective since the rank-two matrices include a nonzero evaluation
of this irreducible space. The two ordinary forks are unique, so
these functions exhaust the indicated space. The Fischer product
permits direct computation of the entries of (1) in this model.

On (4) consider the derivation
$$
                 L=\sum_{a,b}H_{ab}\partial_{D_{ab}}.
$$
It preserves polynomiality on the stated marked types. Indeed
multiplication by $H$ adds one cell to $\eta$, with height at
most two by the rank of $H$. Width at most two follows because
the new corner must still fit in $\alpha$. The denominator in
(4) therefore always clears. Differentiation in $D$ removes one
cell from $\lambda$.

The rank-decreasing part of the twisted transposition sum is
$$
           K_-=\sum_{i,j,a,b} B_{ib} C_{aj}
                   \partial_{A_{ij}}\partial_{D_{ab}} .
$$
This exchanges one ordinary-ordinary and one marked-marked
edge, counting every pair exactly once. Acting on $\det(A)^2 F(H,D)$,
the operator $\sum_{ij}B_{ib} C_{aj}\partial_{A_{ij}}$ leaves
the determinant factor and sends $F$ to
$$
         2H_{ab}F-\sum_{u,v} H_{ub}H_{av}\partial_{H_{uv}}F .
$$
The second term exchanges the new row label with each old row
label once. Before symmetrization of the $h+1$ paired factors
this is the last Jucys–Murphy element. On the $\eta\to\eta+x$
component its scalar is $c(x)$. Consequently $K_-=(2-c(x))L$
on that component. The calculation can be made with formal $H$
and then evaluated on rank at most two.

Now $\exp(-L)$ substitutes $D-H$ for $D$. Undoing the sign twist
negates $K_-$ and transposes $x$, giving exactly (1).
No series past degree four can contribute because $\eta$ stays
inside the square.

## 4. The triangularity test

On the open set where $A$ is invertible write
$$
 M=
 \begin{pmatrix}I&0\\ X&I\end{pmatrix}
 \begin{pmatrix}A&0\\0&tE\end{pmatrix}
 \begin{pmatrix}I&Y\\0&I\end{pmatrix}.
$$
Here $H=XAY$. Every substituted column in (4) is homogeneous in
$t$ of degree $r$, with factors $S_\eta(XAY)$ and $S_\lambda(E)$.

For a nonzero polynomial of pure total type $T$, the least power
of $t$ in this chart is **exactly** $b=\sum_{j>2}T_j$. Its
coefficient has types $(T_1,T_2)$ in $A$ and $(T_3,T_4,\ldots)$
in $E$. To see this, in the Schur functor on the middle factor
the first two letters can fill at most the first two rows.
Filling both rows gives the indicated unique extremal summand.
Its images under the lower block shears span the full module.
Indeed it contains a highest vector and is stable under the
upper block parabolic, whose product with the lower shears is
dense in the general linear group. The dual assertion holds for
the right shears. Varying $A,E$ spans all endomorphisms of that
extremal summand by irreducibility. Hence no nonzero matrix
coefficient combination can lose the entire lowest term.
Distinct totals at the same $b$ have distinct pairs of types
in $A,E$, so their leading terms cannot cancel either.

It follows that the substituted column has no totals with $b<r$.
At $b=r$ its only total is $(2+\eta_1,2+\eta_2,\lambda)$, with
nonzero coefficient. Orthogonalization in decreasing $r$ removes
all larger $b$. Since each total here is a single line at fixed
carriers, this proves (2)–(3) including independence of tie order.

### Matching the line signs

Use identical real fork conventions on the two axes. In the
twisted coordinates the sign relative to a prescribed output
line factors as $u_\alpha u_\beta$ for each fixed $\eta,\lambda$.
Here is the detail that prevents a sign depending jointly on the
two marked types.

Write $\rho_\nu$ for the Schur functor in real orthonormal tensor
coordinates. Choose a unit vector $v_\alpha$ in the $\alpha$ copy
inside $\rho_\eta\otimes\rho_\lambda$ on the marked alphabet and
likewise for $\beta$. The incoming polynomial is a positive
multiple of the $v_\alpha,v_\beta$ coefficient of
$\det(A)^2\,\rho_\eta(H)\otimes\rho_\lambda(D)$. Indeed the
dual identification of $\det(A)^2\rho_\eta(A^{-1})$ with
$\rho_{D\eta}(A)^\mathsf T$ inserts the same orthogonal change
on both ordinary forks. This is the normalized determinant pairing
on each side up to a common positive scale.

Put $V=\rho_{R+\eta}(A)\otimes\rho_\lambda(E)$, with $R+\eta$
the two-row sum. After substitution the leading coefficient is
a positive multiple of
$l_\alpha(X)^\mathsf T V l_\beta(Y^\mathsf T)$, with
$l_\alpha(X)=(\rho_\eta(X)^\mathsf T\otimes I)v_\alpha$.
For the normalized total line the same expression holds with
$m_\alpha(X)$ in place of $l_\alpha(X)$, obtained by applying
the transposed lower shear to the corresponding vector in
$\rho_T$ and projecting to the extremal summand of §4. These
expressions must be proportional by triangularity. Since $V$
spans all matrices and $X,Y$ are independent, the two outer
products are proportional. Thus $l_\alpha$ is a fixed nonzero
scalar times $m_\alpha$, and its sign $u_\alpha$ depends on
one axis alone. Orthogonalization keeps the leading sign.

Returning to original labels contributes $(-1)^h$ from the
representative exchanging the last $h$ ordinary slots with the
first $h$ marked ones. All other parity changes act separately
and identically on the axes, as in the
[column sign calculation](merge-flow.md#3-why-the-copy-signs-really-can-be-matched).
Absorb them in $u_\alpha,u_\beta$. The signed arrow has sign
$(-1)^{h+N(\alpha)+N(\beta)}$ by (3) and the nine-shape rule,
where $N(\xi)=\sum_i(i-1)\xi_i$. Choose the outgoing fork signs
to agree, working by increasing parent size so incoming signs
are fixed. This is consistent because $T$ recovers $\eta,\lambda$.
This argument does not prescribe compatible gauges for other
families of cells.

## 5. The first forbidden width

Take both original marked types $(1,1,1)$, so in the twisted
model they are $(3)$. Now $\det(A)^2 D_{11}^3$ develops a pole
under substitution, as seen with $A=\operatorname{diag}(t,1)$
and $H_{11}=1/t$. Even simply projecting away the forbidden
hole types fails.

In twisted coordinates order by $r=1,2,3$ for this example.
The allowed holes are rows of lengths $2,1,0$. Up to signs of
the three basis vectors the twisted transposition sum is
$$
              K=\begin{pmatrix}
                 3&2\sqrt3&0\\
                 2\sqrt3&5&2\sqrt3\\
                 0&2\sqrt3&3
                \end{pmatrix}.
$$
Indeed the same-rank entries sum the four margin contents and
subtract the four corner contents, by inclusion-exclusion on
swaps preserving a margin. From rank three each of twelve
cross swaps has a distinct image with unique reverse, giving
squared off-diagonal entry twelve. The possible totals
$(5,2),(4,2,1),(3,2,2)$ have contents $9,3,-1$ by Pieri.
The trace of $K^2$ therefore gives twelve for the other squared
entry as well.

Applying (1) in the twisted convention, using
$-K_-/(2-c(x))$ on just the allowed moves, gives the first
column in the prescribed elimination order
$v=(3,-\sqrt3,1)^\mathsf T$. But $Kv=(3,3\sqrt3,-3)^\mathsf T$.
It fails even to lie in a single total. This excludes that
extension of the incidence rule, leaving other formulas open.

The [checks](../../../tests/test_merge_square_algebra.py) compare
the Gram determinants with ordinary crossed recoupling, enumerate
small classical arrows and test the forbidden-width example.
