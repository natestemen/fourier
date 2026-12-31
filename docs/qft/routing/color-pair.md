# Scattering two squares with an arbitrary V carrier

Take $Q=(t^t)$, $\Lambda=((2t)^t,t^t)$ and the shortest
H path on $\Lambda/Q$. Let the V type $\mu$ be **any**
constituent of $s_Q^2$. Each occurs once, with
$$
        \mu=(2t-\ell_t,\ldots,2t-\ell_1,\ell_1,\ldots,\ell_t),
               \qquad \ell\subseteq Q .
$$
This note treats an **input of independent physical squares**.
On a $2t$ by $2t$ array the two column blocks are in their
separate determinant lines of weight $t$. The common row
representation has type $\mu^\top$ and arbitrary index,
possibly entangled with other systems. The task replaces the
two-square column vector by the normalized two-color vector
of the actual descent, leaving that row index alone. Use the
geometric equal-count polar identification of the squares.
We take the phase that has positive projection back to the
input for every $\mu$. The [equal-count identity](color-polar.md#3-identifying-the-actual-equal-count-map)
fixes any common overall sign.

**Reduction.** One matrix coefficient on $U(2t)$ suffices.
Its preparation uses the [matched two-color transform](color-hahn.md),
a square lift and group resets. Its erasure uses one **scalar**
spherical function. There is no projection onto a rare $\mu$
and no LR basis to compute inside a multiplicity. In §5 we
give a proposed subcubic chart construction for this scalar
step. The gate bound uses the physical Bell and collective
reset proposals and the additional continuous-coordinate
argument in that section. It has not been implemented end to end.

This result does not convert an arbitrary supplied skew tableau
copy $|I\rangle$ to independent squares. Nor does it show that
a succession of such pair isometries gives the many-color map.
In particular, after one interaction the two incoming independent
determinant constraints need no longer hold at the next pair.

## 1. The two representations

Use $G=U(2t)$, $K=U(t)\times U(t)$, $A=S_Q(\mathbb C^{2t})$,
$D=\dim A$, and
$$
          Z=\det^t\otimes\bar A\simeq A .
$$
The isomorphism is ordinary Hodge duality, with an overall
sign specified below. All coefficients are in real forms
extended complex linearly. Write $V_\mu=S_\mu(\mathbb C^{2t})$
and $D_\mu=\dim V_\mu$. Exterior duality on the bottom
$2t$ by $2t$ array gives sectors
$V_{\mu^\top}^{\rm row}\otimes V_\mu^{\rm col}$.
The input vector on the column factor is the unique $K$ line
$v_\mu$ of character $\det^t\boxtimes\det^t$. The new vector
will be called $w_\mu$. Its two columns of blocks, in order,
are color one and color zero, keeping ordinary row-major
occupation coordinates.

Complete the array by putting $t$ prefix rows on top. Their
column representation is $A$, with the row group in its
determinant line. In the whole array the prescribed H path has
column weights $(t^t,(2t)^t)$, the block interchange of the
highest weight at $\Lambda$. Thus the column vector at that
peak is $e$ in $\det^t\otimes A$, where $e\in A$ fills the
**second** block. The common row index is a spectator.
Decomposition by the two sets of rows therefore implements
the unique unitary-group inclusion
$$
             I_\mu:\det^t\otimes A\longrightarrow A\otimes V_\mu
$$
on this vector, up to the real phase of the row copy. Here
and below inclusion means an isometric embedding. The
multiplicity is one by disjointness and the rectangle rule.
This is a statement about the target, with no call to a
general unitary-group CG circuit.

## 2. A single functional removes the prefix

For $\xi\subseteq Q$ write $E_\xi=S_\xi(\mathbb C^t)$,
$r_\xi=\dim E_\xi$. Restriction to $K$ gives
$$
 A=\bigoplus_{\xi\subseteq Q}
             (\det^t\otimes\bar E_\xi)\otimes E_\xi,
      \qquad \sum_\xi r_\xi^2=D .
$$
There are real unit vectors $a_\xi$ in the corresponding
diagonal determinant lines such that
$$
      a=\sum_\xi r_\xi a_\xi,\qquad
      w_\mu=(\langle a|\otimes1) I_\mu e .                       \tag{1}
$$
The second identity uses a consistent choice of the phase of
$I_\mu$. The functional in isolation has norm $\sqrt D$.
It will never be implemented by postselecting a normalized $a$.

To see this, consider the physical [bottom-up reassembly](joint-seed.md#6-a-sufficient-fast-circuit-on-the-paths-alone)
at the single nonempty anchor $Q$. Keep the color-zero table
fixed. The remaining table $L$ has $t$ columns, with original
slot names restored. The reassembly map $R$ inserts the top
array and replaces $L$ by the bottom left quadrant, leaving
the bottom right quadrant unchanged. It acts independently
of that quadrant in the ordinary tensor order. On color-one
type $\xi$ it has the form
$$
 R |i,j\rangle_L =
       \frac1{\sqrt{r_\xi}}\sum_{l=1}^{r_\xi}
             |a^\xi_{l,j}\rangle_A\ |i,l\rangle_L .             \tag{2}
$$
Here $i$ is a row index, $j,l$ are indices of $E_\xi$,
and the $a^\xi_{l,j}$ are orthonormal in the indicated $K$
summand. The first index transforms in the twisted dual.
Set $a_\xi=r_\xi^{-1/2}\sum_j a^\xi_{j,j}$. Contracting
(2) proves (1).

For detail on the wires and phases in (2), undo the open
grid before finishing the two exterior inversions. The old
column block is in the determinant line, so its top and
bottom column indices contract by normalized duality. The
input column index now sits on the upper right array.
The V slot action on the surviving names goes to the same
action on the lower left. On the new H names the portion
surviving this level goes to the upper right. These are the
two [cut intertwiners](band-grid.md#action-of-a-whole-band-at-a-cut).
They extend to the unitary mode groups by the tensor-slot
description. Take the row and column name alphabets as free
tensor factors, apply the permutation intertwiner, and
antisymmetrize the paired slots. This gives the same map on
each occupancy sector, with the sign of sorting within each
V run. With original names restored, survivors precede hits
in each run, exactly the order of the two bottom quadrants.
There is no exchange of two occupied modes left to perform.
Equivalently the split, the two normalized bends, and the
join in the reassembly act on the two indices separately.
They never use a color-zero bit. In particular one can
define $a^\xi_{l,j}$ using only empty color zero. Any overall
sign in the $\xi$ block is then fixed by the actual circuit,
not by choosing signs of independent Clebsch–Gordan tables.
One can use the same $2t$ V modes throughout this definition.

The following circuit gives access to the full $K$-module
identification with those exact phases. Supply $j$ in a
physical $E_\xi$ and prepare $L$ with index $j$ and fixed
highest $i$ by the [index transfer](joint-seed.md#2-splitting-the-child-and-bending-both-legs).
Apply $R$ with no early hits. Swap a
supplied $k$ with the first factor of $A$, leaving the old
pair of indices $l,l$ on the extra register and $L$. Erase
that Bell pair. This yields $a^\xi_{k,j}$. The swap of the
first factor is implemented by resetting its group and the
supplied group to highest and interchanging their histories
before undoing the resets. Remove the determinant twist and
conjugate the group argument on the dual factor. The defining
representation of the resulting action in the $l$ basis is
then precisely $E_\xi$. The two matrix-unit systems agree
because (2) is a normalized invariant pairing. This works in
direct sum with $\xi$ available and uses a constant number
of physical transfers. In particular $a_Q$ is, up to a
fixed sign, the full second block of the top array.

## 3. The normalized coefficient instead of a projection

Bend the $A$ leg of $I_\mu$ over to its input. The result
is a map $Z\otimes A\to V_\mu$. Its squared Hilbert–Schmidt
norm is $D$, since bending permutes the entries. Hence for the
coisometric version $p_\mu$,
$$
      w_\mu=\sqrt{D/D_\mu}\ p_\mu(\bar a\otimes e).
                                                                  \tag{3}
$$
Twirl $|\bar a\rangle\langle\bar a|$ over just the **first**
$U(t)$ in $K$. In $Z$, its $\xi$ block is a maximally
entangled vector times $r_\xi$ between $E_\xi$ and
$\det^t\otimes\bar E_\xi$. The twirl is therefore the identity.
This subgroup fixes $e$. Also the partial trace of
$p_\mu^\dagger p_\mu$ over $Z$ is $(D_\mu/D)I_A$, by Schur's
lemma and trace. Thus
$$
          \|p_\mu(\bar a\otimes e)\|^2=D_\mu/D .
$$
Only $\bar a_Q$ contributes to the desired $K$ character in
(3), by the central weights. Set
$$
 X_\mu=\frac{p_\mu^\dagger p_\mu(\bar a_Q\otimes e)}
                {\|p_\mu(\bar a_Q\otimes e)\|},
           \qquad v_\mu=p_\mu X_\mu.
$$
Then $\langle v_\mu,w_\mu\rangle>0$. The denominator is
nonzero by the direct sum placement rule for the two rectangles.

There is already a preparation of $X_\mu$ from $\mu$.
Identify $Z$ with $A$ by Hodge, with sign chosen so that
$\bar a_Q$ fills the first block positively. Stacking the two
row arrays, the reference $\bar a_Q\otimes e$ fills the
two diagonal quadrants. Its normalized projection to $\mu$
is the **double** determinant line on the rows and columns.
Use [matched rectangles §3](color-hahn.md#3-the-physical-output-without-a-symmetric-group-fourier-inversion)
with $p=q=w=b=t$ and peak $T=\mu$, then reassemble the two
squares. Both copies have their prescribed determinant indices,
and the total column type is $\mu$, which uniquely specifies this
line. Its overlap with the diagonal reference is positive in
ordinary Ferrers coordinates. Indeed inverting the reassembly
on the reference gives the all-early-hit table with the prefix
and straight Ferrers phases, and the empty-survivor coefficient
of the matched transform is positive. Any fixed convention sign
can thus be calibrated on the two full squares alone. Unstack
and undo Hodge. The amplitude of the reference in $X_\mu$
can be extremely small. This construction never divides by it
in a circuit.

Now consider the map to Haar wavefunctions
$$
  (\mathcal S X)(g)=\sqrt D\,
      \langle \rho_Z(g)\bar a\otimes\rho_A(g)e\mid X\rangle .
$$
Equations (1)–(3) give
$$
   (\mathcal S p_\mu^\dagger x)(g)
       =\sqrt{D_\mu}\langle\rho_\mu(g)w_\mu\mid x\rangle .
                                                                  \tag{4}
$$
This is an isometry on the **entire** tensor product by
orthogonality. In particular $\mathcal S X_\mu$ has indices
$v_\mu,w_\mu$. Swap the second index with the column index
of the physical input, by [collective reset](collective-reset.md)
on the right regular action and on that column group. Conjugate
the group argument as needed for the dual index, using real
matrix units throughout. This leaves $w_\mu$ on the physical
array, and on the group register leaves just
$$
       \sqrt{D_\mu}\langle\rho_\mu(g)v_\mu\mid v_\mu\rangle .    \tag{5}
$$
Reverse a preparation of (5) and clear the retained $\mu$ by
reading the physical column type. All operations preserve
arbitrary superpositions of the free row index. Changing the
phase convention of $p_\mu$ changes both $v_\mu,w_\mu$ by
the same phase, leaving this operation unchanged.

## 4. Implementing the isometry

Disintegrate Haar measure by writing
$g=g_0\,\mathrm{diag}(k,I_t)$. Choose the section by QR,
taking the **second** block of columns first. The residual $k$
is an independent Haar $U(t)$. In the [Gaussian realization](physical-bell.md)
all functions include the square root Gaussian factor, with
the triangular QR variables independent.

1. Apply the highest coefficient embedding of that construction
   to the $A$ leg, with right index $e$, using the conjugated
   coefficient convention. This supplies
   $\sqrt D\langle\rho_A(g_0)e\mid\cdot\rangle$. In the
   rotation chart the trailing $U(t)$ factors do not occur
   in this coefficient. Unprepare those independent factors.
2. Controlled by $g_0$, apply $\rho_Z(g_0)^\dagger$ on the
   other leg using the dense action. Resolve its two $K$
   indices as in §2, conjugating (2) and twisting by $\det^t$.
3. The remaining coefficient against
   $\rho_Z(\mathrm{diag}(k,I))\bar a$ is exactly the ordinary
   $U(t)$ Fourier embedding
   $$
        |\xi,l,j\rangle\longmapsto
             \sqrt{r_\xi}\,\overline{\rho_\xi(k)_{l,j}} .
   $$
   Prepare the diagonal highest coefficient by the tilted
   product law of the Gaussian realization. Transfer both
   physical indices by identical resets on the two actions.
   A right reset is a left reset conjugated by reversed chart
   inversion before and after the whole reset, as detailed below.
   Clear $\xi$ by the left type read. Orthogonality is across
   **all** $\xi$, so there is no remaining label in this chart.
4. Insert this residual rotation chart into the first panel,
   with the independent triangular factors, to get the full
   Gaussian chart of $g$. A fixed permutation of the column
   order can equivalently be absorbed in the right action and
   in the preparation of (5).

### Right resets without an extra chart assumption

Let $J$ reverse the coordinate order. The map
$g\mapsto Jg^\dagger J$ intertwines right translation with
left translation, with the argument conjugated by $J$.
In the Gaussian rotation chart $g=G D$, reverse the list of
rotations, take adjoints, and send $(i,j)$ to
$(d+1-j,d+1-i)$. The resulting order is by second index then
first index. It agrees with lexicographic order up to disjoint
commutations. Reversing the two axes of an adjoint rotation
negates its phase. Commute the new diagonal $J D^\dagger J$
from left to right by adding $\arg(JD^\dagger J)_{jj}-
\arg(JD^\dagger J)_{ii}$ to the phase of rotation $(i,j)$.
The beta parameters $j-i$ are
unchanged. This is a permutation of angle registers and modular
phase arithmetic, leaving the independent $R$ variables alone.

To extend [the Gaussian accuracy estimates](physical-bell.md#good-sets-and-norms)
to both free indices, the rotation chart must handle normalized
matrix coefficients of polynomial tensor degree $b$ with
arbitrary spectators. The group derivative bounds there still
hold by orthogonality, including the full direct sum. The
following small-ball argument replaces the product-law estimate
for the angles. Fix all earlier pivots. The remaining unitary
is Haar on $U(s)$ weighted by the squared norm of a polynomial
of degree at most $b$ in entries and conjugates. For each
entry of its first column, pair that coordinate with any other
such that their joint norm is at least $1/\sqrt s$. Take a
union over partners. Along the real two-row rotation of this
pair, the fraction of angles with first coordinate of modulus
below $\rho$ is $O(\rho\sqrt s)$, by using the larger of
the real and imaginary two-vectors. The weighting amplitude
along that rotation is a trigonometric polynomial of degree at
most $b$. Its pointwise squared norm is bounded by $2b+1$
times its mean squared norm, by Cauchy–Schwarz. Haar invariance
now gives polynomially small weighted tails. For $s=1$ the
entry has modulus one.

In particular every partial pivot is bounded below by the
diagonal radius times the modulus of the first such entry,
since the full product of cosines is that modulus. Every sine
dominates the modulus of its corresponding other entry. Phase
seams satisfy the same trigonometric estimate under phase
shifts. These bounds use the untilted independent triangular
law and extend the guarded panel estimates to the needed
coefficient spaces. Thus right resets use the existing QR
decoder and its inverse a constant number of times.

## 5. A scalar chart and the remaining numerical assumption

Use a cosine–sine decomposition $g=U C(x)V^\dagger$ with $U,V$
independent Haar in $K$, $C$ the paired rotations of the
[radial identity](../recoupling/crossed-spectral.md), and
$0<x_1<\cdots<x_t<1$. The Haar density of $x$ is proportional
to the squared Vandermonde. In these coordinates (5), including
the square root of the radial density, is exactly
$$
     \overline{\det(U)^t}\det(V)^t
         \det[j_{n_i}(x_l)]_{i,l=1}^t ,
     \qquad  \{n_i\}=\{\mu_i-i:1\le i\le t\}
                      \subseteq\{0,\ldots,2t-1\},
$$
with the degrees sorted increasingly and
$j_n(x)=\sqrt{2n+1}P_n(2x-1)$ the orthonormal shifted Legendre
polynomials. The denominator in the radial identity cancels.
Normalization follows by integrating the determinant squared on
the sorted chamber. The sign follows by continuity at $x_i=1$,
where the original diagonal coefficient is one.

### Preparing the determinant

Use $x=(1+\cos\theta)/2$. The one-particle wavefunctions
$j_n(x)\sqrt{\sin\theta/2}$ are bounded by an absolute constant.
For a direct estimate, expand the Legendre generating function,
$$
    P_n(\cos\theta)=
       \sum_{j=0}^n c_j c_{n-j}e^{i(2j-n)\theta},
       \qquad c_j=4^{-j}\binom{2j}j\le(j+1)^{-1/2}.
$$
If $n\sin\theta\le 4$ use the sum of the coefficients, one.
Otherwise the two ends of length $\lceil1/\sin\theta\rceil$
give $O((n\sin\theta)^{-1/2})$ by summation. So does the middle
by partial summation on each monotone half, using the geometric
sum bound $1/\sin\theta$.

Prepare a uniform angle cell, rotate a flag by the bounded
function and undo the arithmetic. Projecting the degree onto
the uniform vector on $2t$ labels gives the desired isometry
divided by $O(\sqrt t)$. Oblivious amplification costs
$\widetilde O(\sqrt t)$ queries. The Fourier sum costs
$\widetilde O(t)$ operations per query with polylogarithmic
precision, since the coefficients use a stable product of
ratios at most one. Cell isometry error can be made arbitrarily
small with logarithmically many bits by the polynomial derivative
bound on the sum and the square root modulus of continuity on
the Jacobian factor. Antisymmetrize the degree list, apply this
map on each particle and sort the resulting $x$ list, clearing
the signed permutation. This costs $\widetilde O(t^{5/2})$.
The four Haar blocks and determinant phases use the independent
Gaussian QR laws.

### Moving the continuous coordinates

Here is the additional condition for a gate bound. Require a
subcubic coherent change of variables, with square root Jacobian,
for the following map on this input family. Take four
independent complex Gaussian matrices with QR factors
$(U_1,U_2,V_1,V_2)$ and triangular parts $R_i$, the sorted
radial variables, and an extra independent triangular $R$
for dimension $2t$. Map them to $gR$, the same $R_i$, and
the $t$ phases of the first row of $U_1$.

The phases fix the simultaneous diagonal
column gauge of the four blocks. Away from collisions and
zero entries this makes the map invertible. The phases remain
independent uniform variables because both the product measure
and coefficient are gauge invariant. Thus they and the $R_i$
can be erased independently.

One possible implementation avoids any determinant evaluation
for the Jacobian. For a smooth invertible change $F$ on real
coordinates append a standard real Gaussian wavefunction $u$.
First implement $v=DF(x)u$ as a controlled linear change,
including its normalization. Then perform the scaled shears
$$
           y=F(x)+h v,\qquad z=(x-F^{-1}(y))/h.
$$
These last two steps have total absolute Jacobian one and
can use translations with scaled cell sizes. In the inverse,
$x=x_0+h z$ with $x_0=F^{-1}(y)$, so
$u=-z+O(h)$ and the amplitude factor tends to
$|\det DF(x_0)|^{-1/2}$. On bounded guarded regions with
polynomial derivative, inverse derivative and second derivative
bounds, the error constants are polynomial, by Taylor expansion
and the log determinant derivative. An $L^2$ gradient bound on
the input controls translation by $hz$. This suggests a way to
uncompute all the extra variables using a single Gaussian.

The differential has a useful structure. For QR use
$U^\dagger dX R^{-1}=U^\dagger dU+dR R^{-1}$. Separating a
skew-Hermitian matrix and an upper triangular one with real
diagonal uses constant size blocks. For the cosine–sine map use
$$
 V^\dagger g^\dagger dg V
      =C^\dagger (U^\dagger dU) C+C^\dagger dC-V^\dagger dV .
$$
This separates by unordered pairs of column numbers. The
remaining gauge derivative is a diagonal phase plus a shear
from the off-diagonal entries of $U_1^\dagger dU_1$.
Triangular multiplications admit recursive block shears,
and a unitary multiplication can be paired with its inverse
on a spare isotropic Gaussian and factored into three shears
and a signed swap. Thus fast matrix products are relevant even
to the differential step.

The subcubic cost of this implementation remains open.
In particular one must account
for the reversible inverse eigensystem including its gauge,
cell errors of the high-dimensional differential circuit, and
uniform tail and seam estimates on the coefficient images.
For the radial part the one- and two-point densities are bounded
by the products of diagonal projection kernels
$\sum_i |j_{n_i}(x)|^2\le 4t^2$, so inverse-polynomial guards
on gaps and endpoints suffice. These bounds alone do not
establish all the numerical conditions.

If the additional change costs $\widetilde O(t^{3-\eta})$
and the physical Bell and reset saving is $\delta$, the resulting
pair cost is $\widetilde O(t^{3-\min(\eta,\delta,1/2)})$.
The exact reduction to (5) is independent of these gate hypotheses.

## Checks

The finite experiment in `experiments/color_pair.py` constructs
the old-prefix lift by the actual open grid and exterior
inversions. `tests/test_color_pair.py` checks (1) sector by
sector for $t=1,2$ and one or two bottom rows. It also checks
the predicted squared norms of the projected tracial tensor
using the mixed quadratic Casimir, grouping tied eigenvalues.
The reversed-inverse rotation identity is checked in dimensions
2, 5 and 9. These checks do not simulate the full continuous circuit.
