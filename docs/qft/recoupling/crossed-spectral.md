# The Jacobi determinant for four rectangular margins

This note proves the continuous polynomial identity behind the
[crossed recoupling](square-recoupling.md) for four rectangles of
a common height. The argument handles different characters on the left
and right. It uses triangularity and full Haar orthogonality to fix the
eigenbasis even at repeated quadratic Casimir eigenvalues.

## 1. Margins, lines and the radial coordinate

Take
$$
 R=(r^p),\quad S=(s^p),\quad \alpha=(a^p),\quad\beta=(b^p),
 \qquad r+b=s+a=L,\qquad p\ge1 .
$$
Allow zero widths. Define
$$
 h=\min(r,s,a,b),\qquad D=|r-a|,\qquad E=|r-s|,
 \qquad L=2h+D+E.
$$
For a partition $\mu\subseteq (h^p)$ put
$$
 T=(L-h+\mu_1,\ldots,L-h+\mu_p,
               h-\mu_p,\ldots,h-\mu_1),\qquad n_i=\mu_i+p-i.
$$
Write $Q_T$ for the polynomial representation of $U(2p)$ and
$\pi_T$ for its action. For $K=U(p)\times U(p)$, choose real unit
vectors $v_{r,b}$ and $v_{s,a}$ in the lines of respective $K$
characters $\det^r\boxtimes\det^b$ and $\det^s\boxtimes\det^a$.
Use the usual real tensor model, so the unspecified phases are signs.

These lines exist precisely at the displayed common $T$ and have
multiplicity one. For instance, in the skew shape $T/(r^p)$ any
column strictly past $r$ meets at most $p$ rows if the LR content
is $(b^p)$. Thus $T_{p+1}\le r$ and the top-right and bottom-left
components have disjoint rows and columns. Write them as
$\gamma=(T_i-r)_{i\le p}$ and $\delta=(T_{p+i})_{i\le p}$.
The skew Schur polynomial factors as $s_\gamma s_\delta$.
Its $\det^b$ multiplicity on $U(p)$ is one exactly when
$\gamma_i+\delta_{p+1-i}=b$ for every $i$, by duality, and
zero otherwise. Equivalently $T_i+T_{2p+1-i}=L$ with bottom
parts bounded by $\min(r,b)$. Taking the intersection with the
second pair gives the claimed parametrization.

Let $g$ be the direct sum on coordinate pairs $(i,p+i)$ of the
real rotations
$$
   \begin{pmatrix} c_i&-s_i\\s_i&c_i\end{pmatrix},
   \qquad c_i=\sqrt{x_i},\quad s_i=\sqrt{1-x_i},
   \qquad 0\le x_i\le1 .
$$
Put $V(x)=\det[x_j^{p-i}]_{i,j=1}^p$. Let $j_m$ be the orthonormal
polynomial of degree $m$ for $x^D(1-x)^E$ on $[0,1]$ with positive
leading coefficient. In the usual Jacobi convention,
$$
 j_m(x)=\sqrt{\frac{(2m+D+E+1)m!(m+D+E)!}
                         {(m+D)!(m+E)!}}\,
 P_m^{(E,D)}(2x-1).
$$

**Claim.** The matrix coefficient is
$$
 \langle v_{s,a},\pi_T(g)v_{r,b}\rangle
 =\sigma_\mu C_\mu
       \prod_{i=1}^p c_i^D s_i^E
       \frac{\det[j_{n_i}(x_j)]}{V(x)},                       \tag{1}
$$
where $\sigma_\mu$ is a line-convention sign and
$$
 C_\mu=
 \frac{(\prod_{u=0}^{p-1}u!)^2}
 {\prod_{i<j}(n_i-n_j)
       \prod_{i,j}\sqrt{n_i+n_j+D+E+1}}.                    \tag{2}
$$
The ratio in (1) is a polynomial. Values at repeated coordinates
are defined by continuity.

## 2. Pairwise weights force a triangular polynomial

Restrict to the product of the $p$ groups $U(2)$ on the coordinate
pairs. The matrix coefficient is a sum over simultaneous summands.
Since the two weights on each pair are $(r,b)$ and $(s,a)$,
every contributing pair type has the form
$$
       \det^{k_i}\otimes\operatorname{Sym}^{L-2k_i}(\mathbb C^2),
       \qquad 0\le k_i\le h.
$$
In its symmetric power choose $u$ of the first letters to go to
the second coordinate and $v$ of the second to go to the first.
Then $v-u=s-r$ and the term is a positive combinatorial factor
times
$$
   (-1)^v c_i^{L-2k_i-u-v}s_i^{u+v}.
$$
The largest possible $u+v$ is $L-2k_i-D$, and the smallest is $E$.
After removing $c_i^D s_i^E$ we have a polynomial in $x_i$ of
degree at most $h-k_i$. This also proves divisibility at the
endpoints, even for unequal left and right characters.

Put $d_i=h-k_i$. The simultaneous highest weights of this summand
give a weight of $Q_T$. For every subset $A$ of $j$ coordinate
pairs the sum of their higher entries is bounded by the sum of
the first $j$ entries of $T$ by highest-weight dominance. Therefore
$$
                \sum_{i\in A} d_i\le \sum_{i=1}^j\mu_i.
$$
The polynomial after removing the common factors is symmetric.
Indeed simultaneous permutations of the coordinate pairs multiply
both lines by the same sign $\operatorname{sgn}(\pi)^L$.
Its monomial partitions $\lambda$ are consequently weakly
submajorized by $\mu$, meaning that the above partial-sum
inequalities hold with $d_i$ replaced by the sorted parts of
$\lambda$. The total degrees may differ.

## 3. Fixing the basis and the norm

Schur orthogonality on $U(2p)$ gives pairwise zero inner products
for different $\mu$ and squared norm $1/\dim Q_T$ for each
matrix coefficient. Their cross-products are invariant under the
two $K$ actions, since the characters are fixed. The cosine–sine
decomposition reduces integration to the $x_i$ with probability
density $V(x)^2/Z$ on the cube for symmetric integrands. This is
the equal-block complex Haar case of
[Edelman and Sutton, Theorem 1.5](https://math.mit.edu/~edelman/publications/beta-jacobi.pdf#page=6).
Consequently the reduced polynomials are orthogonal for density
$V(x)^2\prod_i x_i^D(1-x_i)^E/Z$.

The determinant ratios on the right of (1) are orthogonal for
the same measure by expanding the two determinants and using
one-variable orthogonality. Their squared norms are $p!/Z$.
They have the same triangular support. Indeed lowering exponents
in the alternant $n_1>\cdots>n_p$ before sorting and dividing by
$V$ gives Schur polynomials weakly submajorized by $\mu$.
Repeated exponent terms vanish. Each Schur polynomial has monomial
support dominated by its own shape. The top term is the product
of the positive leading coefficients times $s_\mu$.

Order the partitions in $(h^p)$ by any linear extension of weak
submajorization from smaller to larger. Both orthogonal lists are
nonzero and triangular in the same monomial basis. Uniqueness of
ordered orthogonalization identifies the lists up to one factor per
row. There is no need to separate equal quadratic eigenvalues.
For example, $p=2,h=5,D=E=0$ gives the same sum
$\sum_i n_i(n_i+1)=42$ for modes $(6,0)$ and $(5,3)$.

The squared determinant of the monomial frame integrates to
$$
 Z=p!\prod_{u=0}^{p-1}
       \left[\sqrt{2u+1}\binom{2u}u\right]^{-2}
$$
by changing from monomials to orthonormal shifted Legendre
polynomials. Hence $C_\mu=\sqrt{Z/(p!\dim Q_T)}$.
The Weyl dimension formula has upper shifted coordinates
$L-h+p+n_i$ and lower ones in reverse order $h+p-1-n_i$,
so
$$
 \dim Q_T=
 \frac{\prod_{i<j}(n_i-n_j)^2
             \prod_{i,j}(n_i+n_j+D+E+1)}
      {\prod_{l=1}^{2p-1}l!}.
$$
Substitution gives (2).

## 4. Phase in an extremal-weight convention

One may orient the lines without evaluating a determinant.
The coefficient of the ordered monomial $x_1^{\mu_1}\cdots
x_p^{\mu_p}$ in §2 requires $d_i=\mu_i$ for every $i$ by
the total-degree bound. The corresponding simultaneous highest
weight $(L-h+\mu_i,h-\mu_i)_{i=1}^p$ is a Weyl permutation of
$T$ and has multiplicity one. Thus this product of $U(2)$ types
has multiplicity one. Its projection on each $K$ line is nonzero,
since the top monomial in §3 is nonzero. In each pair lower the
chosen common highest vector by the usual positive lowering
convention to obtain its normalized vectors of weights $(r,b)$
and $(s,a)$. Orient both $K$ lines by positive overlap with those
vectors. The sign of the leading coefficient in a pair is the
common value of $(-1)^{v+\min(u,v)}=(-1)^{\max(s-r,0)}$
in §2. In this convention
$$
                 \sigma_\mu=(-1)^{p\max(s-r,0)}.
$$
Changing a line sign multiplies (1) by that sign. This convention
refers to the two determinant lines in the continuous model.
A discrete LR gauge must also track its chosen identifications
of all four corner factors.

## 5. Identical opposite margins at unequal heights

Now take
$$
 R=S=(r^p),\qquad \alpha=\beta=(b^q),\qquad q=p+e,\quad e\ge0.
$$
Use $L=r+b$, $h=\min(r,b)$, $D=|r-b|$, $E=e$ and
$n_i=\mu_i+p-i$ as above, for $\mu\subseteq(h^p)$. Now the
output shape has an additional plateau,
$$
 T=(L-h+\mu_1,\ldots,L-h+\mu_p,\ b^e,\
               h-\mu_p,\ldots,h-\mu_1).
$$
Indeed the skew shape $T/(b^q)$ has LR content $(r^p)$, so
no column beyond $b$ meets more than $p$ rows. Parts $p+1$
through $q$ must be $b$. The two separated pieces of the skew
shape again have complementary highest weights in $(r^p)$.

Let $v$ be the unit vector of type
$\det^r\boxtimes\det^b$ under $U(p)\times U(q)$ inside the
$U(p+q)$ representation $Q_T$. Rotate the same $p$ coordinate
pairs and keep the unpaired $e$ coordinates fixed. Then
$$
 \langle v,\pi_T(g)v\rangle
   = C_{\mu,e}\prod_i c_i^D
       \frac{\det[j_{n_i}(x_j)]}{V(x)},                       \tag{3}
$$
where the orthonormal polynomials have weight $x^D(1-x)^e$.
There is **no** $\prod_i s_i^e$ in (3). The second exponent
comes from Haar measure. With $(z)_e=z(z+1)\cdots(z+e-1)$,
$$
 C_{\mu,e}
 =\frac{\prod_{u=0}^{p-1}u!(u+e)!}
  {\displaystyle\prod_{i<j}(n_i-n_j)
   \sqrt{\prod_{i,j}(n_i+n_j+D+e+1)
                     \prod_i(n_i+1)_e(n_i+D+1)_e}}.           \tag{4}
$$

To prove it, use the same restriction to $U(2)^p$, with equal
input and output weights $(r,b)$ and the unpaired coordinates
contributing $\det^b$. The lowest power of $s_i$ is zero, the
lowest power of $c_i$ is $D$ and the reduced degree is at most
$h-k_i$ for each pair. The dominance argument still uses only
the top $p$ rows. The simultaneous highest weight at the leading
monomial, with the extra $b$ entries, is again extremal. Both lines
are the same, so the leading sign is positive. The Haar radial law
in [the cited theorem](https://math.mit.edu/~edelman/publications/beta-jacobi.pdf#page=6)
now contributes $V(x)^2\prod_i(1-x_i)^e$. This proves (3) by
the ordered orthogonalization in §3. Equivalently the normalization
can be fixed at the identity by continuity.

For the explicit constant, the leading coefficients of the
orthonormal polynomials for the untwisted radial weight $(1-x)^e$
are $\ell_u=\sqrt{2u+e+1}\binom{2u+e}{u}$, so
$C_{\mu,e}^{-2}=(\dim Q_T)\prod_{u=0}^{p-1}\ell_u^2$.
The upper and reversed lower Weyl coordinates are
$L-h+p+e+n_i$ and $h+p-1-n_i$, with middle coordinates
$b+p+e-j$ for $1\le j\le e$. The products between these middle
coordinates and the two outer parts give
$(n_i+1)_e(n_i+D+1)_e$ for each $i$. Cancelling the middle
Vandermonde and the Weyl denominator yields (4).

## 6. Exhausting the rectangular geometries

The input multiplicities give a useful preliminary reduction.
Suppose all four margins are nonempty rectangles of widths
$r,s,a,b$ and respective heights $U,V,A,B$. Set $u=U-A$ and
$v=V-B$. Use the same array of couplings and denote the four
inner shapes by $\kappa,\xi,\eta,\omega$ in the conventions of
[the recoupling proof](square-recoupling.md). Coupling into
a rectangle forces each pair of shapes to be complementary in
that rectangle, with multiplicity one. This follows by determinant
duality on the unitary group of the rectangle's height.

If $u\ne v$, the crossed block has at most one input. Exchange
the two directions if needed so $u>v$. To determine $\kappa_t$
for $1\le t\le U$ use increasing $t$, padding all partitions by
zeros at the end. If $t\le u$, then
$\xi_{U+1-t}=0$ because its index exceeds $A$, so $\kappa_t=r$.
Otherwise $i=t-u>0$ and
$$
            a-r+\kappa_t = \omega_i .
$$
The right side is zero for $i>B$. For $i\le B$ it is $b$ if
$i+v\le0$, and $b-s+\kappa_{i+v}$ otherwise. The latter uses
a strictly earlier part. Thus $\kappa$ and consequently every
other inner shape is forced. Invalid data simply give no channel.
The same argument forces all parts when $u=v$ and $r+b\ne s+a$,
since a part appearing on both sides would then give a
contradiction.

In the remaining case row and column relabelings of the $2\times2$
coupling array and transposition of that array place the smallest
height at $R$. These relabelings may introduce basis signs but
preserve the multiplicity problem. The heights are then
$$
                   (U,V,A,B)=(p,p+c,p+f,p+c+f).
$$
If $c>0$, the bottom $c$ entries of $\omega$ in the $\beta$
complement are $b-s$ since the top $c$ entries of $\eta$ have
length $s$. They must vanish because $\omega$ has at most
$p+f$ rows. Hence $b=s$. If $f>0$, the top $f$ entries of
$\omega$ must be $a$ in the $\alpha$ complement and $b$ in
the $\beta$ complement. Hence $a=b$. Together with $r+b=s+a$,
a single excess gives the equal-opposite geometry of §5 up to
relabeling. Two positive excesses force **all widths equal**,
so conjugating all nine partitions puts us in §1. The latter
operation corresponds to tensoring by the sign on every
symmetric group, with the block-interchange sign and the
chosen LR gauges to be tracked separately. This classification
concerns the shapes and absolute values. An explicit compatible
choice of phases is required for a controlled unitary.

## 7. Orienting the array symmetries

Use the following two compatible LR signs under Schur–Weyl duality,
which identifies the LR index with a highest-vector coupling in
a product of polynomial representations. A swap of tensor blocks
on the Specht side corresponds to an ordinary flip of the labeled
factors on the polynomial side. This follows by applying the
same position permutation before and after the two Schur–Weyl
decompositions. Write $n(\lambda)=\sum_i(i-1)\lambda_i$.

* **Rectangular target.** For
  $\lambda=(w^d)$ and complementary $\sigma,\tau$, orient the
  highest vector of $Q_\lambda$ in $Q_\sigma\otimes Q_\tau$
  positively against the highest vector of the first factor times
  the lowest vector of the second. In the standard column realization
  the highest vectors use wedges of initial intervals, the lowest
  vectors use terminal intervals and every wedge is in increasing
  order. This coefficient is nonzero by determinant duality. Reversing
  the $d$ coordinates takes each highest vector to its corresponding
  lowest vector with sign $(-1)^{n(\sigma)}$ or $(-1)^{n(\tau)}$,
  by reversing the order in each column. On the target the sign is
  $(-1)^{n(\lambda)}$. Thus the flip factor is
  $(-1)^{n(\lambda)-n(\sigma)-n(\tau)}$.

* **Rectangular factors.** Let $\sigma=(r^U),\tau=(b^B)$ and
  $d=U+B$. The shape $\lambda$ of any summand is a rowwise sum
  of $\min(r,b)$ two-column diagrams
  $\theta_c=(2^c,1^{d-2c})$, $0\le c\le\min(U,B)$, and
  $|r-b|$ single columns of the factor with larger width.
  To see this when $U\le B$, apply the skew-shape argument of
  §5. For each $j=1,\ldots,\min(r,b)$ use
  $c_j=\#\{i\le U:\lambda_i\ge\max(r,b)+j\}$.
  The remaining columns have the claimed heights by the
  complementary lower parts. For $B<U$ exchange the factors.

  For one $\theta_c$ take $e_1\wedge\cdots\wedge e_c$ in both
  factors. Distribute $e_{c+1}\wedge\cdots\wedge e_{d-c}$
  by exterior comultiplication into the remaining $U-c$ and
  $B-c$ slots respectively, with the usual shuffle signs.
  This is a highest vector of weight $\theta_c$. Raising within
  the distributed interval annihilates its full wedge and raising
  its first letter duplicates an already present letter.
  Take the product of these vectors with the initial-interval
  single columns. On each side project the product of exterior
  factors onto its Cartan component, the irrep generated by
  the product of their highest vectors.

  Orient the result by this construction. It is nonzero. Testing
  the first factor against its highest vector forces the earliest
  $U-c$ distributed letters to go to the first wedge in every
  pair, with positive sign. On the second side the corresponding
  column words are the ordered wedges on
  $[1,c]\cup[U+1,d-c]$ and initial intervals for unpaired
  columns, if any. Their tensor has nonzero Cartan projection
  because testing against a common decomposable wedge power
  gives a product of minors, nonzero for a generic frame. Thus
  testing against the same column tensor after projection gives
  a positive squared norm, up to the fixed positive scale.
  This is a leading-column convention. For an allowed rectangular
  target the prescription agrees with the preceding one. Indeed
  the rowwise sum can be rectangular only if every nonzero
  summand has just that common rectangle height. The two-column
  diagrams then have $c=0$ (stacked columns) or $c=U=B$
  (equal heights with full overlap). In each case the extremal
  test on the second side is the lowest vector in the target
  height.

  Swapping the paired wedges contributes
  $(-1)^{(U-c)(B-c)}$ by exterior comultiplication. Reordering
  equal-height columns within a single Cartan projection acts
  by the identity, as is seen on its highest vector. Since
  $n(\theta_c)-\binom U2-\binom B2=(U-c)(B-c)$,
  the product gives the same flip factor
  $(-1)^{n(\lambda)-n(\sigma)-n(\tau)}$.

For a swap of the two rows of the four-corner array, the three
binary couplings that flip are $(\kappa,\xi)\to R$,
$(\eta,\omega)\to\beta$ and $(S,\alpha)\to T$. Thus the
ordinary coefficient and its crossed normalization both gain
the product of those three signs. A column swap instead flips
$(\kappa,\eta)\to S$, $(\xi,\omega)\to\alpha$ and
$(R,\beta)\to T$. Transposition interchanges the two coupling
trees in the scalar inner product and has no sign in a real
gauge. These rules generate the eight symmetries. They follow
by permuting the four labeled leaf factors in both embeddings
of the common product. Additional changes of gauge multiply by
the corresponding six line signs. Conjugating the shapes is a
separate sign-twist operation and is not one of these eight
array symmetries.

## 8. Finite checks and the remaining scalar sign

The [geometry and flip tests](../../../tests/test_crossed_spectral.py)
compare the binary flip rule to actual Young block permutations
through eight letters. They also enumerate all nonempty rectangular
margins through nine letters. All 782 nonempty cases with unequal
height sums or unequal width sums are scalar and have sign $+1$
in the numerical subduction convention. The geometry argument
proves that they are scalar. This observed sign is **not** a
general sign proof. For coherent controls a branch-dependent
scalar matters. The determinant identities in §§1–5 do not need
that conjecture.
