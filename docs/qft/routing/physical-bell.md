# A Bell state in two physical copies of a unitary irrep

Research argument, 29 December 2026. Let $\lambda$ fit in $d$ rows of
length at most $q$, with $d,q\le K$. Realize $V_\lambda$ in the
$d\times q$ fermionic array with its commuting factor in the highest
state of type $\lambda^\top$. Write $D=\dim V_\lambda$. The proposed
circuit prepares
$$
              |\lambda\rangle\,D^{-1/2}
                    \sum_{i=1}^D |i\rangle|i\rangle             \tag{1}
$$
from a retained shape label and zero work. Here $i$ ranges over
any orthonormal basis real in the occupation coordinates. Both
registers are physical arrays. The state is invariant under
$\rho(g)\otimes\overline{\rho(g)}$. No basis labels $i$ are supplied
to the circuit or left over. Changes of real basis preserve (1).

For some $\delta>0$ the analysis gives $\widetilde O(K^{3-\delta})$
bounded-arity gates at norm error $\epsilon$, with tildes hiding
powers of $\log((K+2)/\epsilon)$. This uses the local unitary-group
Fourier circuits and the [collective reset](collective-reset.md).
It also uses a fixed-dimensional change of variables from
[Schmidhuber and Harrow, Appendix A.4](https://arxiv.org/pdf/2612.37677#page=103).
All operations are uniform over the retained $\lambda$. The exponent
is an existence bound. This is a proposed subroutine for coupling
irreps. It leaves the conversion of general skew multiplicities to
the Young basis open.

## 1. Give the two legs different realizations

Let $X$ be a $d\times d$ complex matrix with independent standard
complex normal entries, of joint density
$\gamma(X)=\pi^{-d^2}e^{-\|X\|_F^2}$. Write $X=Q(X)R(X)$ for QR
with positive diagonal. The singular set is null. Left invariance
makes $Q$ Haar and independent of $R$. Choose the real highest
vector $h$ given by the joint Ferrers occupancy. Define functions
in flat Lebesgue measure
$$
      f_i(X)=\sqrt{D\gamma(X)}\,\langle i|\rho(Q(X))|h\rangle .
$$
Schur orthogonality gives an orthonormal system. With
$(T_g f)(X)=f(\bar g^{-1}X)$ we have
$$
              T_g f_i=\sum_j\rho(g)_{ji} f_j .
$$
Indeed QR commutes with left multiplication by unitaries, and in
these real coordinates $\rho(\bar g)=\overline{\rho(g)}$. The
conjugation on $g$ is essential for this index convention.

Prepare the vector-valued wavefunction
$$
             \sqrt{\gamma(X)}\,\rho(Q(X))|h\rangle
                =D^{-1/2}\sum_i f_i(X)|i\rangle .              \tag{2}
$$
Use a reset for $T$ on the matrix register, replace $f_h$ by $h$ in
a fresh physical array, then undo the matching reset on that array.
The replacement removes the matrix register by reversing the
preparation of $f_h$ in §2. Its phase is fixed by $f_h$ being the
diagonal highest coefficient. Either real sign for the physical $h$
is valid when used consistently in (2) and the replacement.

The isometry $J:f_i\mapsto |i\rangle$ intertwines. The ideal block
reset uses identical representation matrix units in both realizations,
with identical local bases, random keys, and history layouts. Thus
$W_{\rm array}J=(J\otimes I)W_{\rm matrix}$. On the highest part
the circuit for replacement equals $J$. On the remainder the
comparison costs at most twice the leakage. Errors of the two
implemented resets enter only on their ideal forward inputs, as in
[the reset argument, Lemma 3.3](https://arxiv.org/pdf/2612.37677#page=29).
In particular one need not implement an inverse grid operation on
an arbitrary matrix wavefunction. This produces (1) including its
required relative phases.

## 2. Two product inputs in one chart

On rows $i,j$ take the rotation
$$
 B_{ij}(\chi,\phi)=
 \begin{pmatrix}
 \cos\chi&-e^{-i\phi}\sin\chi\\
 e^{i\phi}\sin\chi&\cos\chi
 \end{pmatrix},\qquad
 G=\prod_{i<j}^{\rm lex}B_{ij}.
$$
The leftmost factor is $B_{12}$. Use a triangular matrix $Z$ with
complex diagonal $z_i=r_i e^{i\theta_i}$, so
$$
              X=GZ,\qquad Q=G\,\mathrm{diag}(e^{i\theta_i}).
$$
Under the Gaussian law all of the following coordinates are
independent.

* The entries strictly above the diagonal of $Z$ are standard
  complex normals. Each $r_i^2$ is gamma with shape $d-i+1$
  and rate one.
* Each $t_{ij}=\cos^2\chi_{ij}$ has density
  $(j-i)t^{j-i-1}$ on $[0,1]$, with $0\le\chi\le\pi/2$.
* All $\theta_i,\phi_{ij}$ are uniform on a full turn.

To check this, eliminate entry $(j,i)$ by $B_{ij}^\dagger$ in
increasing lexicographic order. The pivot retains its phase and
its squared magnitude accrues the next squared modulus.
Immediately before eliminating $j$ it is the sum of $j-i$
independent exponentials. The ratio to the new sum is beta
$(j-i,1)$ independent of that sum, by the gamma density change
of variables. The incoming phase difference is uniform. The later
columns remain independent Gaussian vectors conditionally on all
rotations chosen so far. This proves the law inductively. To decode,
apply the factors in **reverse** lexicographic order. A pivot
$z$ and its two angles replace the pair $(z,0)$ by
$$
    (z\cos\chi,\ z e^{i\phi}\sin\chi).
$$
In real Lebesgue coordinates the absolute Jacobian from
$(\Re z,\Im z,\chi,\phi)$ is $|z|^2\cos\chi\sin\chi$. Indeed
the two output radii are $|z|\cos\chi,|z|\sin\chi$ and the phases
are $\arg z,\arg z+\phi$. Other columns undergo volume-preserving
rotations. The initial polar change $(r_i,\theta_i)\to z_i$ has
Jacobian $r_i$. Angles in turns instead of radians only add fixed
conversion factors.

For (2), prepare the positive square root of the product density,
apply $\rho(Q)$ to $h$ controlled on the chart, then decode to $X$
with the unitary Jacobian convention. There is no QR factorization
of a quantum input in this procedure.

For $f_h$, use the same chart with a different product density.
The physical $h$ is a product over columns of initial-coordinate
wedges. Its diagonal coefficient is the product of corresponding
leading principal minors of $Q$, hence
$$
 \langle h|\rho(Q)|h\rangle
    =e^{i\sum_i\lambda_i\theta_i}
        \prod_{i<j}\cos^{\lambda_i-\lambda_j}\chi_{ij}.          \tag{3}
$$
For a leading minor of size $l$, follow the initial occupied set
$[l]$ through the reverse sweep. For $i\le l$, site $i$ starts
its group occupied. Its rotations with $j>l$ come first, so their
net change to the number outside $[l]$ is nonnegative. To return
to $[l]$ it must always be zero. Starting with the outside empty,
this forces the diagonal term in each such rotation. Rotations
within $[l]$ then act on two occupied sites with determinant one.
This proves (3).

Replace the beta parameter $j-i$ by $j-i+\lambda_i-\lambda_j$.
Apply the displayed torus phase. The ratio of the product
normalizers is $D$ by the Weyl dimension formula, or by integrating
(3) squared and using Schur orthogonality. The decoded scalar
wavefunction is precisely $f_h$.

## 3. Gates for dense actions and the change of variables

Use $\omega=\log_2 7<3$. For square matrices of side $t$, the
seven-product recursion multiplies to dyadic precision at
$\widetilde O(t^\omega)$ reversible gate cost. The elementary
identity is to use, for factors with blocks $(a,b;c,d)$ and
$(e,f;g,h)$ in row order, the products
$$
 (a+d)(e+h),\quad(c+d)e,\quad a(f-h),\quad d(g-e),\quad
 (a+b)h,\quad(c-a)(e+f),\quad(b-d)(g+h).
$$
The output blocks are $P_1+P_4-P_5+P_7$, $P_3+P_5$,
$P_2+P_4$, $P_1-P_2+P_3+P_6$. Intermediate sums grow by at
most a polynomial in $t$ over logarithmically many levels.
Use integer products, copy the rounded output and uncompute.
Padding and splitting long right sides into square blocks gives
$\widetilde O(Kt^{\omega-1})$ for $O(t)$ rows and $O(K)$ columns
when $t\le K$.

**Dense action on a matrix register.** A unitary $U$ on $O(t)$ rows
acts by left multiplication on a block $x$ of the matrix. Add an
equally sized independent isotropic Gaussian wavefunction $y$.
Use
$$
 \begin{pmatrix}I&U\\0&I\end{pmatrix}
 \begin{pmatrix}I&0\\-U^\dagger&I\end{pmatrix}
 \begin{pmatrix}I&U\\0&I\end{pmatrix}
 \begin{pmatrix}0&-I\\ I&0\end{pmatrix}
       =\mathrm{diag}(U,U^\dagger).
$$
The rightmost map acts first. Each shear is a translation by a
matrix product. On cell registers add its rounded value reversibly,
using the unchanged input block for computation and erasure.
This charges a constant number of fast matrix products. The
Gaussian on $y$ is invariant, so it can be unprepared.

**Dense action in (2).** The first-quantized exterior routine of
[the collective reset, §2](collective-reset.md#2-paying-for-one-controlled-block)
applies $Q$ to the physical array for $\widetilde O(K^{5/2})$ gates
given its entries. Here no rank-$d$ group Fourier circuit is used.
This works also for a coherent chart.

**Decode by panels.** Split $[d]$ into consecutive groups of at most
$t$ sites. Visit the groups $I$ of pivot indices in decreasing
order, completing all pivots of $I$ before the previous group.

1. Before consuming any angles of $I$, rotate all columns strictly
   to its right by the entire panel product. The product in written
   forward order consists of the within-$I$ factors, then one factor
   group for each later group $J$ in increasing order, each containing
   $i\in I,j\in J$ in lex order. This reordering swaps only disjoint
   rotations. Indeed the first indices are distinct for any reordered
   pair and its two second indices belong to distinct groups. An
   internal pair moved earlier has both indices strictly larger
   than the first index of a crossed external pair.
   Apply the factor groups from right to left. A group is a unitary
   on at most $2t$ rows. Form that small matrix by ordinary rotation
   updates on an identity matrix at cost $\widetilde O(t^3)$.
   Use the dense action above on the trailing columns.
2. Within the panel itself process every pair in reverse lex order.
   At a pivot $(i,j)$ rotate the two rows on panel columns $k>i$
   first. Consume the angles by the four-real-coordinate pivot map
   of §2 on column $i$. Earlier columns are still triangular there.
   For this application, entries at $(j,i)$ have not yet been
   filled. This is exactly the scalar inverse elimination, with
   operations on trailing columns advanced while their angle
   controls are still available.

There are $O((K/t)^2)$ groups when $1\le t\le K$, including partial
groups. The scalar operations within panels touch $O(K^2 t)$
entries. The cost of decoding is
$$
           \widetilde O(K^2 t + K^3 t^{\omega-3}).              \tag{4}
$$
The entries of $Q$ in (2) can be computed in the same budget.
Apply all factor groups in reverse order to the phase diagonal,
this time by ordinary reversible matrix products on computed data,
then uncompute the entries after the exterior action and **before**
decoding. For example $t=\lceil\sqrt K\rceil$ gives a saving of
$(3-\omega)/2$ in the exponent of (4). All products of unitary
matrices use only polynomially many operations and additive errors
accumulate polynomially by telescoping. Intermediate blocks are
rounded to extra logarithmic precision.

**Matrix reset.** Each controlled action in a local rank-$r$ reset
on $X$ is multiplication on the selected rows by $\bar g$.
Group the rows by ordinary reversible permutations. The grid
matrix in the reset can be computed in $\widetilde O(r^c)$ gates,
enlarging a fixed $c\ge3$ to include the local Fourier circuits.
Use the same partition and grid for the physical reset. The cost
for the two resets together, up to constant and logarithmic factors,
is bounded by
$$
 \left(\frac{K}{r}\right)^2
   \big(Kr^{\omega-1}+Kr^{3/2}+r^c\big)+K^3/r
 = O(K^3/r^{3-\omega}+K^2r^{c-2}).
$$
This uses (1) of the collective reset note on the span of the $f_i$,
which is a single finite-dimensional copy. Taking
$r\asymp K^{1/(2c)}$ suffices. If $d<r$ use one block, with no
reset for $d=1$. Together with (4) this gives, for example,
$\delta=(3-\omega)/(2c)$.

## 4. Precision and finite registers

The following are details of the accuracy argument. In particular a
pointwise bound on $\sqrt D$ alone would give an unacceptable
precision cost. Use $L^2$ estimates throughout. Let $\zeta$ be a
small inverse-polynomial fraction of the desired error per operation.
Use cell codes, identifying each basis state with the normalized
indicator of a box. Round off computational work, leaving only the
specified registers at each step.

### Good sets and norms

For either ideal input of §2 the distribution of chart coordinates
is the corresponding product law, even at an intermediate step when
expressed in the original coordinates. In (2) take the squared norm
over the physical register. In both laws $R$ has its ordinary law
independently of $Q$, so the following estimates suffice.

* Gaussian norms are at most a polynomial $M$ in $K/\zeta$
  except on mass $O(\zeta^2)$, by the second moment. The same holds
  for the extra Gaussian used in a shear. Partial rotations preserve
  total squared magnitude including any as-yet unused diagonal
  radii. Individual intermediate shears have bounded condition
  numbers.
* A beta parameter $m$ lies between 1 and $O(K)$. The probability
  of $\cos\chi<\rho$ is at most $\rho^2$, and that of
  $\sin\chi<\rho$ is at most $m\rho^2$. The squared modulus of
  a partially decoded pivot is its original gamma variable times
  a product of some of the independent $t_{ij}$. It stochastically
  dominates the product using **all** the untilted factors for
  that row. By the elimination law the latter times the original
  gamma variable has exponential law. Thus the probability of a
  pivot modulus below $\rho$ is at most $\rho^2$. Phase seams of
  width $\rho$ have probability $O(\rho)$ for the uniform phases.
* The smallest singular value of $X$ also has its ordinary Gaussian
  law since it depends on $R$. If it is below $\rho$, some column
  has distance at most $\sqrt d\,\rho$ to the span of the other
  columns, by taking the largest coordinate of a minimizing unit
  vector. Conditional on the other columns the squared distance
  is exponential. A union bound gives $d^2\rho^2$.

Use inverse-polynomial $\rho$ so the total discarded norm is
$O(\zeta)$, allowing constant-factor enlargements of bad sets. These
are estimates for the ideal trajectories. No postselection or
computation of the least singular value is required.

On the guarded region every intermediate wavefunction differs by
$O(\zeta)$ in norm from one whose first derivatives have $L^2$ norm
$\mathrm{poly}(K/\zeta)$. Here are details justifying uniformity
in the number of rotations.

* At the end the two wavefunctions are $\sqrt\gamma$ times a
  coefficient or a vector on the group. For a unit Frobenius-norm
  infinitesimal generator $Y$ the norm of $d\rho(Y)$ is at most
  $|\lambda|$, using the tensor realization. The $L^2$ bound on
  the derivative of the **normalized scalar coefficient** also
  follows with this factor, by Schur orthogonality for the changed
  vector. This applies to arbitrary normalized linear combinations
  of $f_i$ with references. Sum the squared derivative bounds over
  $d^2$ orthonormal generators. The derivative of $X\mapsto Q(X)$
  has norm $O(1/\sigma_{\min}(X))$ in Frobenius norm. In fact
  $Q^\dagger dX R^{-1}=Q^\dagger dQ+dR R^{-1}$ splits into a
  skew-Hermitian part and an upper triangular matrix with real
  diagonal. The former is determined by the strictly lower triangle
  and imaginary diagonal with norm at most twice the total norm.
  The Gaussian multiplier itself has logarithmic derivative
  $O(M)$ on the cap. A cutoff in the singular value may be taken
  Lipschitz with slope $O(1/\rho)$.
* At an intermediate point, express the wavefunction as a pullback
  of the final one by the **remaining forward decoding map** $F$,
  including $\sqrt{|\det DF|}$. With the pending angles fixed,
  the linear part on complex coordinates is isometric. Each pending
  angle has derivative bounded by $O(M)$ per rotation in which
  it occurs. Even if bounds are added over all rotations the
  derivative norm is polynomial. During the first step of a panel
  this uses the fact that the trailing rotations depend only on
  unconsumed angles. In between the shears of one group, include
  its auxiliary Gaussian and complete the remaining bounded
  shears before continuing. The same polynomial bound then holds.
  The absolute Jacobian of $F$ is a product of the still pending
  scalar Jacobians from §2. Its logarithmic derivative is bounded
  by a sum of polynomially many polynomial bounds on the guarded
  region, since every future pivot is computed by the same forward
  rotations. The norm comparison for the derivative of the
  pullback uses change of variables, so no power of the full
  determinant enters the estimate.
* For a smooth comparison at a particular step, cut off small
  pivots and angle endpoints in its **remaining** map and the
  singular and large-norm regions just discussed. Each cutoff
  changes from zero to one over a constant fraction of its
  guard scale. Its derivative through the forward map is
  polynomially bounded. No derivatives of a long inverse sweep
  are required. Lipschitz cutoffs suffice for the cell projection
  estimate. During the reset the Gaussian times a group function
  stays in the indicated coefficient span on ideal inputs,
  including superpositions with grid and history registers.
  Its entire $R$ marginal is unchanged, so the norm and singular
  guards still apply.

### Operations on cells

Choose common mesh $h$ an inverse polynomial in $K/\zeta$, with
angles in turns and dyadic cells. The orthogonal cell projection
has norm error bounded by $O(h\|\nabla f\|_2)$ on the good
comparison functions, by telescoping the one-dimensional cell
estimate with orthogonal differences. Work in boxes with ample
polynomial margins for the bounded intermediates.

For the polar and pivot maps use the
[coordinate resampling and coarsening estimates, Lemmas A.6 and A.8 and Remark A.7](https://arxiv.org/pdf/2612.37677#page=104).
The dimension here is only two or four, with all other registers
as references. Away from the indicated seams and small coordinates
the maps and inverses use elementary arithmetic, square roots and
angles. Their first two derivatives and logarithmic Jacobian
derivatives are bounded by fixed polynomials in $M,1/\rho$.
Take retained cells whose doubled cells stay in this larger
guarded region. With sufficiently small $h$ this gives the local
linearization and inverse singular value hypotheses of (A.5).
Use a further dyadic refinement of the target mesh with ratio
inverse polynomial in $K/\zeta$ so the resampling error is
$O(\zeta)$. Then coarsen back to $h$ using the target derivative
bound. This prevents a growth of precision with the number of
pivots.

For a shear $y\mapsto y+A(x)$, $x$ includes the unmodified block
and any angle controls. Round the shift evaluated at their cell
centers to a multiple of $h$ in each coordinate, with arithmetic
error at most $h$ per coordinate. On bounded inputs the shift
error is $h\,\mathrm{poly}(K/\zeta)$ in Euclidean norm by the
derivative bound on the matrix product. The rounded translation
acts exactly on cells. Compare it with the true translation on
a smooth input by integrating the $y$ derivative along each
shift difference, at fixed $x$. The error is bounded by the
maximum shift error times $\|\nabla_y f\|_2$, plus the already
charged projection and cutoff errors. Padding avoids wrap on
the comparison states. This proof applies to the individual
shears without a large-dimensional coordinate resampling call.
A cell-centered unitary control, as for $\rho(Q)$, similarly uses
the derivative of the product of rotations and the tensor power
bound. Group grid controls in a reset are ordinary discrete
registers.

### Preparing the input distributions

The beta-angle masses of intervals are differences of powers
of cosines. Prepare the square roots by binary interval splitting,
using polylogarithmic arithmetic at each depth. For example round
the cumulative masses on the entire mesh consistently to multiples
of a sufficiently small dyadic unit, clipping to $[0,1]$. To
avoid a monotonicity assumption on approximate
cumulative values, one may recursively clamp a midpoint cumulative
value between the endpoint values already computed on that path.
Each endpoint then has at most the maximum absolute evaluation
error, and the total variation error is at most that error times
the polynomial number of cells up to a constant. Reverse the
path computation using the chosen bits. Uniform phases use ordinary
uniform registers.

For a gamma shape $l$ the radius density is
$2r^{2l-1}e^{-r^2}/(l-1)!$ on $r\ge0$. Its maximum is bounded
by an absolute constant by Stirling's bounds. Its log has second
derivative at most $-2$, so truncate to distance
$O(\sqrt{\log(K/\zeta)})$ about its mode. A uniform proposal on
the resulting interval with a constant envelope needs only
polylogarithmically many amplification steps.
The real and imaginary Gaussian coordinates
have the same bounded peak and Gaussian tail property.

Use **one** uniform proposal with a success rotation proportional
to the square root of the density at the midpoint. Use amplitude
amplification with a flag attenuated to the angle
$\pi/(4L+2)$ for sufficiently large polylogarithmic $L$.
The normalization of the untruncated density is known. Hence
the success probability before attenuation is known to arbitrary
inverse-polynomial additive accuracy from the interval length,
envelope and mesh size, by making the tail and quadrature error
that small. The angle error after amplification is still arbitrarily
small with logarithmic guard bits. The needed log factorials
can simply be precomputed for all $l\le K$ by summing logarithms.
For every one-dimensional density the midpoint or interval-mass
preparation agrees with the positive cell wavefunction up to
the projection error and a vanishing mesh error. For instance
bound the $L^1$ error of the piecewise constant density by mesh
times its total variation, then use
$(\sqrt a-\sqrt b)^2\le |a-b|$. All these scalar densities are
unimodal with at most polynomial peak. The torus phase has
polynomial derivative.

Thus $\mathrm{polylog}(K/\epsilon)$ bits and gates per elementary
scalar operation suffice after taking the mesh fine enough at the
outset. Summing comparison errors on ideal prefixes and using
unitarity of the implemented suffixes gives the claimed norm
accuracy. The analysis concerns the specified states and the
coefficient span used by the reset. It gives no gate bound for
arbitrary wavefunctions on the Gaussian register.

The [finite checks](../../../tests/test_physical_bell.py) compare
the leading-minor formula with determinants, the three shears with
direct unitary multiplication, and the full reverse panel sweep
with the original Gaussian matrices. These checks concern the
continuous identities. They do not compile the resampling circuits
or test the high-dimensional precision bound.

## 5. Reversing a restricted preparation

The [two-pass reduction](seed-split.md) does not depend on this
section. Here is a different use of (1) which can remove unchanged
rows at either end of a skew diagram. The tensor identity is exact.
Its claimed circuit cost is conditional on the continuous circuit
argument above.

Use $q$ for the rank acting on columns, realizing its irreps in
arrays of $A$ rows. The row and column convention in §1 can be
exchanged by the signed permutation of fermion modes. Take a common
$A\ge\lambda_1$ and pad with empty rows. For $\rho\subseteq(A^q)$
write
$$
   \rho^*=(A-\rho_q,\ldots,A-\rho_1),\qquad
   e_{\rho,H}=G_{A,q}^\dagger |h_V(\rho),H\rangle,\quad
   e_\rho=e_{\rho,h_H(\rho)} .
$$
In particular $e_\rho$ includes the
[Ferrers phase](collective-reset.md#3-what-the-reset-gives-on-a-closed-grid).
All tensor products of row registers below use their ordinary tensor
order. Reversing the order of whole tensor factors carries no
fermionic exchange sign in this convention.

For a V path $u=(\mu=\nu^0,\ldots,\nu^s=\lambda)$ with strip lengths
$t_i$, put $W=\bigotimes_i\bigwedge^{t_i}\mathbb C^q$. Define
$$
  B_u e_{\lambda,H}
    =G_{A+s,q}^\dagger |h_V(\mu)u,H\rangle
       \ \in V_\mu\otimes W,\qquad
  Z_u=\frac{1}{\sqrt{\dim V_\lambda}}
         \sum_H B_u e_{\lambda,H}\otimes e_{\lambda,H}.
$$
The last register of $Z_u$ transforms by the conjugate representation.
$B_u$ is an isometric intertwiner. Indeed the column action is
independent of the V chain, and processing any row prefix first
identifies its column type with the diagram at the end of that prefix.
Thus the intermediate types are precisely the successive $\nu^i$.
The exterior Pieri rule makes each link multiplicity free.

Given $B_u e_\lambda$ one can prepare $Z_u$ without knowing $u$.
Prepare (1) for $\lambda$ and reset its first leg under the column
group. Erase the known $e_\lambda$ on that leg. Undo the matching
column reset on the array containing $B_u e_\lambda$ using the same
history. The ideal map follows because $B_u$ intertwines and the reset
acts identically on copies. This argument extends to superpositions of
paths, whose ranges are mutually orthogonal. Keep the second Bell leg.
The inverse on the image returns $B_u e_\lambda$ and clears both
extra arrays. As in §1, approximate resets on the two ideal spaces
cost their two forward errors plus twice the leakage. Padding before
$u$ with extra empty rows means inserting them after the original
prefix and before the tail. These rows have zero weight, do not affect
the signed path, and can be removed at the end.

### The phase of the reversed tensor

Define $D_\rho$ to complement the occupied sites in each row by the
real Hodge isometry and then reverse the order of the $A$ row
registers. For a sorted set $i_1<\dots<i_l$ of column indices the
row sign is $(-1)^{\sum_j(i_j-j)}$ in one-based notation. Fix one
overall sign for each $\rho$ by requiring
$$
             D_\rho e_\rho=\pi_{\rho^*}(w_0)e_{\rho^*},
$$
where $w_0$ reverses the $q$ columns. Both sides are signed basis
tables, so this normalization uses only parities. Hodge duality gives
$D_\rho\pi_\rho(g)=\det(g)^A\overline{\pi_{\rho^*}(g)}D_\rho$.
The image copy is the specified one because the highest vector has
the stated image and generates the copy. This applies to any
coherently controlled endpoint. A column reversal *within* an exterior
factor of degree $l$ contributes $(-1)^{\binom l2}$.

Let $u^*=(\lambda^*,(\nu^{s-1})^*,\ldots,\mu^*)$. Apply $D_\mu$
and $D_\lambda$ to the two outer legs of $Z_u$, interchange them
and reverse the order of the factors in $W$. Call this map $R$.
Then
$$
                 R Z_u=(-1)^{\sum_i\binom{t_i}{2}} Z_{u^*}.   \tag{5}
$$
To see the line, the two determinant characters cancel. At each
intermediate cut the old prefix has type $\nu^i$ and its opposite
side has the conjugate type in the invariant tensor. After the
change the opposite side carries the determinant twist by $A$,
so its type is $(\nu^i)^*$. These labels select a unique line by
successive Pieri couplings. Normalization of both vectors leaves
only a sign since all entries are real.

For that sign let $I_i$ list the rows of $\nu^i/\nu^{i-1}$ in
increasing order, and let $z=|I_1\rangle\cdots|I_s\rangle$ in $W$.
The coefficient of $e_\mu\otimes z\otimes e_\lambda$ in $Z_u$
is nonzero with sign $s_u=(-1)^{\sum_i\binom{t_i}{2}}$.
Indeed invert the last V step against the H highest chain. At each
selected column take the star and at every earlier selected position
use the forced wires. The star coefficient is positive before
moving past those wires. In column $j$ the old selected positions
are the selected indices strictly below $j$ in numerical value.
If $j$ is unselected, all selections pass by forced wires alone.
The restored H chain is highest. For a specified hit list the
remaining H lengths are those of the preceding shape, hence force
that highest path by extremal weight. Repeat backwards. The old
Ferrers sign is already included in $e_\mu$. This gives exactly
$s_u$ in the normalized matrix element.

The transformed probe for this coefficient has the two highest
vectors acted on by $w_0$ and the reversed lists in $z$. In
$Z_{u^*}$ the same probe differs from the $w_0$ translate of the
corresponding highest probe by $s_u$ from reversing each wedge.
Since $Z_{u^*}$ is invariant and its highest probe also has sign
$s_u$, the transformed probe there has positive coefficient.
This proves (5). The [small tensor checks](../../../tests/test_seed_bending.py)
compare all coordinates, including two distinct paths through the
same endpoints. In particular the sign can be applied from the
input lengths before they are consumed.

### A case where the preparation itself saves a power

Suppose all changes from $\mu$ to $\lambda$ lie in an interval of
$d$ rows. The interval can be read from the endpoints. If only the
first $r$ rows change, the rank can be reduced to $r$ directly.
The column margins beyond $r$ are the old $\mu_j$. To see why no
tail hits can occur there, the highest state of
$V_\lambda$ has first-$r$ weight sum $\sum_{j\le r}\mu_j+\sum_i t_i$.
The two summands on the right are upper bounds on the first-$r$
weights of $V_\mu$ and $W$ separately. Thus every tail site lies
among the first $r$ columns. In the old array of prescribed row
degrees $\mu^\top_l$, the maximum sum on the first $r$ columns is
$\sum_l\min(r,\mu^\top_l)$. Equality forces every row to attain
its maximum. On the last columns the margins $\mu_j$ then force
the remaining old table to be Ferrers. Equivalently the maximal
subspace in the old copy is generated by the two block groups
from $e_\mu$, and the lower block is in its highest weight.
The first block gives exactly the smaller prefix representation.
The intermediate types truncate in the same way by saturation of
each prefix. The possible overall sign is the ratio of the full
and truncated old Ferrers phases, by the highest probe above.
Thus one pads the smaller physical table deterministically and
applies this sign. Empty V steps are allowed.

First drop the unchanged bottom rows in this way. Apply (5) to
reverse the problem, so the unchanged top rows now form an unchanged
bottom suffix. Drop these too. In the resulting rank $d$ use the
ordinary closed inverse on at most $A+s=O(K)$ V steps, with
$A=O(K)$, and $d$ H steps. Every shape has at most $d$ rows.
The compact cell estimate gives $\widetilde O(K^2+Kd^2)$ gates.
Undo the reductions by padding and the Bell construction. In the
circuit the reversed seed is prepared **first** from the reversed
path label. The Bell operations then turn its normalized tensor back
to the desired orientation and return a clean seed. Formula (5)
applies in either direction with the corresponding normalized Hodge
maps. All controls are computed from the retained endpoints or
applied before consuming the path. For a coherent interval use a public
cap on $d$ with zero padding, and route the deleted and inserted
columns by sorted records.

Thus a proposed cost for this promise is
$\widetilde O(K^{3-\delta}+Kd^2)$ with $\delta$ as in §3, decreased
if needed to cover the collective resets. For
$b=\lceil K^{1-\gamma}\rceil$, $0<\gamma<\delta$, this beats
$K^2 b$ if $d=O(K^{1-\tau})$ with $2\tau>\gamma$. This is a
localization result only. A single vertical strip can select rows
at both ends of a full frame, and the general restricted preparation
permits this in every step.
