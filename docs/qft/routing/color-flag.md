# What a normalized scattering step has to do

The [four-site obstruction](color-braid.md) rules out one natural
memoryless completion of the two-square filters. Here is an
alternative with a memory. Work directly on the
[determinant seed](determinant-seed.md#1-sufficient-target) that
the colored descent was meant to implement. This includes unequal
bands and overlapping tiles. We use ordinary tensor slots on the
tail. The known carrier adapters convert the result to the
prescribed signed paths.

* The full physical output, including every phase, follows from
  the [projected matrix](color-tiles.md) by a product of upper
  triangular matrices. Each new band interacts with all earlier
  bands in a frame determined by earlier rotations.
* The product admits an exact normalization by **conditional
  matrices**. Equations (7)–(8) specify the unitary steps, including
  the input copy convention. They have no postselection parameter.
  Taking the square root of each individual pair filter misses
  the conditional matrix even in a three-coordinate example.
* [A rotating frame](#4-a-fixed-gate-at-each-band-by-rotating-the-tail)
  makes the normalization independent of earlier sampled angles.
  Equations (12)–(13) need one fixed operator per cut.
* The remaining problem is efficient synthesis of these steps.
  A fixed subcubic bound per band, in the ambient side length,
  suffices after choosing the rounding exponent small enough.
  The finite construction below evaluates dense matrices. It
  establishes no such bound.

### Which circuit to build next

| Milestone | What is known | What remains |
|---|---|---|
| [Last band of height one](#an-explicit-final-gate-for-a-band-of-height-one) | Quasilinear for [one old plateau](color-harmonic.md) and for [symmetric powers and their duals](color-symmetric.md), with growing $t$. | Normalize coupled copies for several old plateaus. |
| [Earlier and taller bands](#fixed-normalization-matrices) | One fixed isometry (13) at each cut. All earlier angles are spectators. | Synthesize both neighboring normalizations together, including the input alignment at the first cut. Preserve the allowed subspaces at overlaps. |
| [Physical output](#5-a-sufficient-gate-target-and-the-physical-decoder) | Finite accuracy and a sufficient budget under the Bell and reset hypotheses. | Give uniform bounded-arity circuits with a fixed power saving per band and justify the physical subroutines. |

## 1. Reconstruct all of the old index from one projection

Let $\theta$ have $q$ padded rows in $k$ constant bands, let
$\Lambda=\theta+(t^q)$, $m=qt$, and put $W=(\mathbb C^q)^{\otimes m}$.
Write $\pi_\theta$ for the old $U(q)$ action,
$\rho(g)=g^{\otimes m}$ and $h=e_\theta$ for the old highest
vector in the signed convention. Denote the desired isometry by
$T:[\Lambda/\theta]\to V_\theta\otimes W$. Define
$$
                   A=(\langle h|\otimes1)T .
$$
The [rectangle calculation](color-tiles.md#1-the-physical-projection)
gives $A=b_0L^\dagger$ with $b_0>0$ in the sorted-word gauge.
Thus $A$ is explicit in skew Young actions, with full column rank.
Here $A$ denotes the old highest projection. The
[equal-count projection](color-polar.md#3-identifying-the-actual-equal-count-map)
of the colored transform is a different operation.

Let $D_\theta=\dim V_\theta$ and give $U(q)$ probability Haar
measure. Instead of the old register use its coefficient functions
$$
 F(g)=\sqrt{D_\theta}\,
    (\langle h|\pi_\theta(g^\dagger)\otimes1)T .
$$
Schur orthogonality gives $\int F(g)^\dagger F(g)\,dg=1$.
For almost every $g$ write
$$
        g^\dagger=L_g D_g U_g,\qquad N_g=U_g^{-1},                \tag{1}
$$
with unit lower and unit upper factors and a diagonal middle
factor. Then the **entire matrix** of the answer is
$$
 \boxed{\displaystyle
       F(g)=\sqrt{D_\theta}\,(D_g)^\theta\,\rho(N_g)\,A .}         \tag{2}
$$
Here $(D_g)^\theta=\prod_i(D_g)_{ii}^{\theta_i}$.
The lower factor disappears against the highest bra. Every
output of $T$ is jointly highest, so applying $U_g$ on both
old and tail registers fixes it. Moving the upper factor from
the old register to the tail therefore inverts it. The identities
hold in the complexified polynomial representations, or directly
by exponentiating the annihilating raising operators. This proves
(2). The apparent poles on the right cancel on the actual input
space. The left side is polynomial in the conjugate entries of $g$.

The scalar alone has squared norm one. Under the tilted law
$d\nu(g)=D_\theta |(D_g)^\theta|^2\,dg$ one obtains the inverse
Gram identity on $E=\operatorname{ran} A$,
$$
  \left.\int (\rho(N_g)|_E)^\dagger (\rho(N_g)|_E)\,d\nu(g)
                         \right.=(AA^\dagger)^+|_E .             \tag{3}
$$
Indeed sandwich the left side between $A^\dagger$ and $A$.
The restriction **before** integration matters at overlapping
endpoints, where excluded directions can have divergent moments.
This is a norm identity for the product. Preparing the small
component $A$ separately and then amplifying would retain the
conditioning problem.

## 2. One band at a time

Use the [rotation chart](physical-bell.md#2-two-product-inputs-in-one-chart)
$g=G\,\mathrm{diag}(e^{i\omega_i})$. The torus contributes only
$e^{-i\sum_i\theta_i\omega_i}$ in (2). Rotations $B_{ij}$
have independent phases, with $x_{ij}=\cos^2\chi_{ij}$
of density $a x^{a-1}$ on $[0,1]$. In Haar measure $a=j-i$,
and in the tilted law $a=j-i+\theta_i-\theta_j$.
The tilt follows from the product of leading minors in the
chart. The diagonal phase can be installed separately.

Order the rotations by adding one whole band at a time.
If the first $p$ coordinates have already been processed and
the next band has size $b$, the enlarged rotation is
$$
     G_{p+b}=(G_p\oplus 1_b)\ R\ (1_p\oplus V_b),               \tag{4}
$$
where $R$ contains just $i\le p<j\le p+b$ in lexicographic
order, and $V_b$ contains the rotations internal to the new
band. This regrouping only commutes disjoint rotations.
Block $R_{11}$ is upper triangular. In fact a single sweep of
one old coordinate into the fresh ones cannot send that old
coordinate into a later old coordinate, since the latter has
already acted in the action on column vectors.

Define a shear on the first $p+b$ coordinates, extended by the
identity thereafter,
$$
  S=\begin{pmatrix}1&G_p X\\0&1\end{pmatrix},
                 \qquad X=R_{12}R_{22}^{-1}.                  \tag{5}
$$
Then
$$
       N_{G_{p+b}}=S\,(N_{G_p}\oplus N_{\rm fresh})
$$
for some unit upper $N_{\rm fresh}$. For the upper left block
of (1), multiplication of $G_p^\dagger$ on the left by the
lower triangular $R_{11}^\dagger$ leaves the inverse upper
factor unchanged. For the last $b$ columns, use
$N_g=g L_g D_g$. Their span is the span of the last $b$
columns of $g$, so their upper part is $G_p X$ times their
lower part. This proves the factorization.

The input $A$ transforms by $\det^t$ on each fresh band.
Thus $\rho(N_{\rm fresh})$ acts trivially there, since the
earlier shears do not touch it. Starting at the first band,
where the same observation applies, we get
$$
                \rho(N_G)A=\rho(S_k)\cdots\rho(S_2)A .         \tag{6}
$$
Each shear is an exponential of commuting transfers $E_{ij}$
from the fresh to the previous coordinates, with coefficients
$(G_pX)_{ij}$. The rotation $G_p$ is indispensable in the
identity. It involves *earlier* choices and can be controlled by
their still coherent angle registers. None of the shears in
isolation is required to be unitary.


## 3. A normalized unitary with a memory

Here is a concrete specification using only (2) and the input
paths. Take a product partition of the angles into cells, grouped
by the $k$ stages in (4). Write $F_y$ for the coefficient of
the normalized indicator of a final cell $y$ in the wavefunction
$F$. Use ordinary Lebesgue cell codes with the square root Haar
density included. Alternatively use the finite quadrature below
for an exact algebra test.

For a prefix $s$ of cells put
$$
       H_s=\sum_{y\supset s} F_y^\dagger F_y,\qquad
       H_s=\sum_a H_{sa} .                                      \tag{7}
$$
These are operators on the **original input**, including the copy
space. They commute with slot permutations, since (2) intertwines
the two slot actions. In particular the same construction works
directly on any fixed column-reading sector. For a child label
$a$ use the following isometry on $\operatorname{supp}H_s$:
$$
 \begin{array}{ll}
 \displaystyle |v\rangle\mapsto
  \sum_a |a\rangle H_{sa}^{1/2}H_s^{-1/2}|v\rangle
    &\text{at an internal step},\\[5pt]
 \displaystyle |v\rangle\mapsto
  \sum_a |a\rangle F_{sa}H_s^{-1/2}|v\rangle
    &\text{at the last step}.
 \end{array}                                                    \tag{8}
$$
All inverse roots act on supports only. Each step is controlled
on the stored prefix and can be extended to a unitary with padding.
Indeed the sum of the branch Grams is the support projector by
(7). The successive roots cancel in this order, including when
they do not commute. The output is
$\sum_y |y\rangle F_y H_\varnothing^{-1/2}|v\rangle$.
The last step consumes the input and supplies the actual tensor
slots, so it fixes the phases between all copies. Reversing (8)
works on its image.

In particular this prescription has no repeated probability
of accepting the equal-count branch. **Synthesizing** (8)
is the open part. The formula is an exact target for a unitary,
not an instruction to approximate inverse roots by generic
polynomial filters. The latter can have very poor conditioning.
Nor is a scalar sampler for each input basis word enough in
the presence of off-diagonal effects.

### One step that can be normalized explicitly

Take two individual coordinates with gap $d=\theta_1-\theta_2$
and equal tail weight $(t,t)$. In a tail spin-$u$ summand let
$|u,r\rangle$ have magnetic weight $r$, in positive ladder
convention. Start with $|u,0\rangle$ in the projected space,
using the polar identification of the input. Here
$0\le u\le\min(t,d)$. The old spin is $d/2$ and $|d;r\rangle$
denotes its state $r$ steps below highest. The unitary column
restoring the old index is
$$
  \sum_{r=0}^u (-1)^r
     \sqrt{\frac{\binom d u}{\binom{d+u+1}u}
           \frac{\binom u r\binom{u+r}r}{\binom d r}}\,
        |d;r\rangle |u,r\rangle .                              \tag{9}
$$
To verify it use $N_{12}=-e^{-i\phi}\tan\chi$ in (2).
The $r$th raising coefficient divided by $r!$ is
$\sqrt{\binom u r\binom{u+r}r}$.
The old coherent basis functions divided by the highest one
are $\sqrt{\binom d r}(e^{-i\phi}\tan\chi)^r$.
The zero-transfer probability is exactly the [pair value](color-tiles.md)
$\binom d u/\binom{d+u+1}u$. The coefficients also satisfy
the joint highest raising equation, fixing their signs.
This gives a direct normalized row in spin labels, even if its
zero-transfer probability is tiny. It assumes the input is already
on this spin line. At larger heights the
[two-square reduction](color-pair.md) addresses a related
multiplicity-free case in the colored coordinates.

### What changes at the next band

At $\theta=(2,1,0)$, $t=1$, expose $B_{12}$ first. Keep
$x_{12}=3/4$, $\phi_{12}=0$ and integrate $F^\dagger F$
over $B_{13},B_{23}$ in Haar measure. This gives the density
of the first effect in (7) relative to its Haar law. On the
six skew paths its numerical eigenvalues are
$$
          0.788889,\quad 0.877778\ (\times2),\quad
          1.500000\ (\times3).
$$
Identify the input with the projected words by $u(A)$, the polar
factor of $A$. Under that identification let $P$ exchange the
first two **coordinate names**. The Frobenius norm of the
commutator between this density and $P$ is about $0.288365$.
Thus even the first conditional matrix in this convention mixes
the two local pair channels. This check is separate from the
[four-site probability obstruction](color-braid.md), which
permits arbitrary input coordinates within a fixed gate model.

### Exact small tests

In the numerical reference, with torus phases suppressed, use
$2w+1$ equally spaced phases and $\lceil(w+1)/2\rceil$
Gauss–Jacobi points in squared cosine per rotation, with
$w=\theta_1-\theta_q$. Use the Haar weight of that squared
cosine. These grids integrate the **full Gram** exactly in
exact arithmetic. To see this, realize the old irrep in the
product of its column wedges. Full-height columns contribute
only a determinant. On the other $w$ columns each rotation
contributes either one, cosine, or a phased sine per column
in a basis term. Phase averaging of a bra and ket enforces
equal net transfers at every rotation. Reading the rotations
from the highest input, the two terms therefore have the same
total occupation of the two coordinates at each crossing.
The number of singly occupied column pairs has the same parity
in both terms. The sine powers have even sum by phase averaging,
so the cosine powers also have even sum. This leaves polynomial
degree at most $w$ in each squared cosine. The same argument
integrates a suffix when a left prefix of rotations has been
fixed, as the suffix acts first on the old highest ket.

The [reference](../../../experiments/color_flag.py) implements
(1), (2), (5), (8) and (9) with explicit matrices. The
[tests](../../../tests/test_color_flag.py) compare (2) against
all old-index coefficients from the independent physical inverse
grid, including complex phases and overlapping bands. They check
the shear for unequal block sizes, both normalized steps in a
three-band example, their product, the commutator and the two-spin
raising recurrence. The full product grid grows exponentially.


## 4. A fixed gate at each band by rotating the tail

There is a stronger factorization. The angle history can be left
untouched until **one final controlled unitary**. In particular
the normalization at a given band can be the same on every
branch of the earlier angle registers.

Define
$$
             B(g)=g^\dagger N_g=L_gD_g .
$$
For $g=(G_p\oplus1)Y$ with $Y=R(1\oplus V_b)$ in (4),
$$
 \boxed{\quad B(g)=B(Y)\,(B(G_p)\oplus1_b).\quad}                \tag{10}
$$
This is a restricted multiplication rule. To verify it use
$N_Y=\left(\begin{smallmatrix}1&XH\\0&H\end{smallmatrix}\right)$,
with $H$ unit upper. The top-left identity follows from
$R_{11}^\dagger$ lower triangular. Then
$$
 (G_p\oplus1)\,N_Y\,(B(G_p)\oplus1)=
       \begin{pmatrix}N_{G_p}&G_p XH\\0&H\end{pmatrix}
$$
is unit upper, and left multiplication by $g^\dagger$ gives
the lower triangular right side of (10). Uniqueness of elimination
proves the claim, including unchanged $H$ and multiplicative
diagonals. No disjointness of tiles was used.

Write $Y_j$ for the factors adding successive bands, extended
by identity, so $G=Y_1\cdots Y_k$. Let $c_j^2$ be the product
of $(\theta_i-\theta_l+l-i)/(l-i)$ over the rotations $(i,l)$
first included at band $j$. Thus $\prod c_j=\sqrt{D_\theta}$
by the dimension formula. For independent Haar chart variables
in these factors put
$$
       Z_j(Y_j)=c_j(D_{Y_j})^\theta\,\rho(B(Y_j)).
$$
The torus factor is suppressed as before. Equations (2) and
(10) give
$$
      F(G)=\rho(G)\ Z_k(Y_k)\cdots Z_1(Y_1)\,A .                 \tag{11}
$$
The rotation in front is unitary. The leftmost physical group
action can be implemented after the angles have all been prepared.
The order of the remaining factors is exactly the order in which
the bands are added. On the initial determinant line $Z_1$
acts trivially. Its internal angles are still needed for $G$.

### Fixed normalization matrices

Let $E_0=\operatorname{ran} A$ and let $E_j$ be the span of
$Z_j(Y_j) E_{j-1}$ over the nonsingular angles. Set $M_k=I$ on
$E_k$. Working backwards on these spaces, define
$$
  M_{j-1}=\int Z_j(Y)^\dagger M_j Z_j(Y)\,d\mu_j(Y),              \tag{12}
$$
where $\mu_j$ is the product Haar law of the new rotations.
Equivalently the quadratic form is the norm after all remaining
factors. These integrals are finite on the specified spaces.
Indeed any vector at a cut is a finite linear combination of
prefix images. On each such image the entire remaining product
equals $\rho(G)^\dagger F(G)$ with fixed earlier variables.
This is bounded by continuity of the original group coefficient
on the compact group. The matrices are positive definite there
because each remaining factor is injective almost everywhere.
Use the restrictions throughout, particularly when boxes overlap.

The **same gate** at step $j$ on all preceding branches has
coefficient
$$
       V_j(Y)=M_j^{1/2} Z_j(Y) M_{j-1}^{-1/2} .                  \tag{13}
$$
Here a gate maps its input to a wavefunction of the new angles with
a residual quantum register. By (12), $\int V_j^\dagger V_j=1$.
Absorb $M_0^{1/2}A$ into the first nontrivial step, so the first
coefficient is $M_j^{1/2}Z_j(Y)A$ if the preceding trivial step
is omitted. It is normalized since $A^\dagger M_0 A=1$.
For one band the old register is a determinant and the task is
just the straight tensor embedding. In general the factors telescope
to (11) after the final rotation, with no surviving path copy.
This version still carries a quantum memory, now in $E_j$.
It only needs one matrix $M_j$ per cut, independent of the
angles. This is stronger than constructing a new inverse root
for each prefix in (8).

In the three-band example the first map sends six input coordinates
to nine memory coordinates per angle. **One** next map, from nine
to 27 tensor coordinates per angle, works for all the earlier
branches. The [tests](../../../tests/test_color_flag.py) compose
the same second gate on each of the ten first-angle grid points
and check every coefficient after the last rotation against
independent old-register minors. They also check (10) for four
bands with unequal heights. These checks are finite matrix
calculations.

### What arithmetic is inside a band

For the crossing part alone $R_{22}$ is upper triangular.
A fresh coordinate can transfer through an old one to an earlier
fresh coordinate in reverse action order. Block elimination gives
$$
 B(R)=
 \begin{pmatrix}R_{11}^\dagger&0\\R_{12}^\dagger&
               \operatorname{diag}(R_{22})^{-1}\end{pmatrix}.
$$
Indeed the Schur complement of the top left in $R^\dagger$
is the inverse of $R_{22}$. Removing its unit upper factor
leaves just the diagonal. On $E_{j-1}$ the
new band still transforms by $\det^t$, so that lower right block
can be replaced by identity at scalar cost $\det(R_{22})^{-t}$.
For $Y=R(1\oplus V_b)$, the same formula on $E_{j-1}$ acquires
the unitary $(1\oplus V_b^\dagger)$ on the output, since in
$N_Y$ the internal unit upper factor has determinant one.
Combining this scalar with $(D_Y)^\theta$ changes the power of
$\cos\chi_{il}$ at each cross rotation to
$\theta_i-\theta_l-t$. This is nonnegative at separated bands.
At overlaps a negative exponent is possible, and cancellation
on the allowed subspace is essential.

There is a simple interpretation before the normalization. On
a fixed set of fresh tensor slots the old letters move by the
first $p$ columns of $R^\dagger$, an isometry. The fresh letters
stay in the last $b$ coordinates. These output alphabets overlap.
Keeping the original allocation of slots would distinguish terms
that must interfere. Thus coherent erasure of that allocation
matters even after all ordinary rotations are available. A singular
value decomposition of the small matrix $B(R)$ alone does
not account for the two many-particle factors in (13).

### A one-sided bound on all the normalization matrices

In fact $M_j\ge I$ on $E_j$. Multiply all remaining factors in
(12) before integrating. By (10)–(11) their Gram is
$\rho(N_Y)^\dagger\rho(N_Y)$ under the normalized tilted law
for the remaining rotations, where $Y$ is their product.
The law is invariant under conjugation by a diagonal torus.
Under this action the inverse upper factor also conjugates.
In the tensor action a unit upper matrix has identity on
each weight's diagonal block. Every other term strictly raises
the weight and vanishes on torus averaging. Thus
$\mathbb E_\nu[\rho(N_Y)v]=v$ for each $v\in E_j$.
Integrability follows from (12), and the mean square dominates
the squared mean. The proof allows $\rho(N_Y)v$ outside $E_j$.

In particular the inverse roots in (13) are contractions.
The other factors can still be large. Already $M_0$ equals
the inverse Gram in (3), which can have exponentially large
eigenvalues. The target is the combined normalized operation.

### An explicit final gate for a band of height one

Let $b=1$ at the last cut. Set
$a_i=q-i+\theta_i-\theta_q$ and $x_i=\cos^2\chi_{iq}$.
After removing the output rotation the inverse upper matrix
has just one changed column. Above the diagonal it reads
$$
   X_i=-e^{-i\phi_{iq}}\sqrt{1-x_i}\,\prod_{l\le i}x_l^{-1/2}.
$$
For $\mathbf r\in\mathbb N^{q-1}$ with $|\mathbf r|\le t$ put
$s_i=\sum_{l\ge i}r_l$ and
$C_{\mathbf r}=\prod_i E_{iq}^{r_i}/r_i!$ on the tail,
where $E_{iq}$ sums the replacements of one letter $q$ by $i$.
The $t$ bound holds because there are exactly $t$ fresh letters.
The transfers commute. Distinct powers are orthogonal in the
independent phases. Consequently, writing $C_{\mathbf r}'$
for restriction to $E_{k-1}$, we obtain
$$
 \begin{split}
 M_{k-1}&=\sum_{\mathbf r}
    w_{\mathbf r}\,(C_{\mathbf r}')^\dagger C_{\mathbf r}',\\
 w_{\mathbf r}&=\prod_{i=1}^{q-1}
             a_i\,\mathrm B(a_i-s_i,1+r_i).                     \tag{14}
 \end{split}
$$
Here $\mathrm B$ is the beta integral. If some $a_i\le s_i$,
omit that term. Its squared scalar integral diverges, so
orthogonality and finiteness of (12) force $C_{\mathbf r}$ to
vanish on the reachable space. No divergent scalar is evaluated.

The gate in transfer-count coordinates is precisely
$$
  v\longmapsto
   \sum_{\mathbf r} (-1)^{|\mathbf r|}
     |\mathbf r\rangle\sqrt{w_{\mathbf r}}\,
               C_{\mathbf r}M_{k-1}^{-1/2} v .                  \tag{15}
$$
For the angular output use independent phases of Fourier frequency
$-r_i$ and square roots of beta densities with parameters
$(a_i-s_i,1+r_i)$ in $x_i$, then apply the output rotation
$\rho(Y_k^\dagger)$. The distinct frequencies carry the count
labels and allow them to be cleared by Fourier conversion.
For two coordinates this reduces to (9). Already at $t=1$ the
normalizer is the compression of
$$
 I+\sum_{i<q}
 \frac{1}{a_i-1}\left(\prod_{l<i}\frac{a_l}{a_l-1}\right)
                      E_{qi}E_{iq}
$$
to the reachable memory. Thus the last cut exposes a collective
weighted exchange operator even for single letters.

### Erasing one marked position

There is a bounded-arity construction for the **count map (15)**
when $t=1$ and $\theta_1>\cdots>\theta_q$. In the ordinary
word encoding it costs $\widetilde O(q^{7/4})$ gates for
$q\ge2$. This is a test family outside the large-$t$ rounding
regime. The construction needs no earlier band angles or
physical reset.

First check the domain of the polar factor. At the start,
$E_0$ spans every permutation of the word $1,\ldots,q$.
Indeed all tiles are disconnected singletons and (4) of the
[tile calculation](color-tiles.md#2-the-product-formula-including-singular-overlaps)
has full rank. Just before the last band, $E_{q-1}$ spans exactly
the words with one $q$ whose sorted old letters satisfy
$y_i\ge i$ for $1\le i<q$.

To see this, (10) allows the action of a lower triangular matrix
on the first $q-1$ letters, so only the stated words occur.
Conversely any invertible lower triangular matrix $L$ with
positive diagonal is available up to scaling each column.
Write $L=U R$ by QR with positive diagonal in $R$.
Then $U=L R^{-1}$ has lower-diagonal-upper decomposition with
$B(U^\dagger)=L\operatorname{diag}(R)^{-1}$. Here
$\operatorname{diag}(R)$ denotes the diagonal matrix.
The chart for $U^\dagger$ has trivial torus since its leading
principal minors are positive. Equivalently each leading minor
of the rotation product is positive by the
[minor formula](physical-bell.md#2-two-product-inputs-in-one-chart),
so the successive torus products are one. Limits are allowed
in this finite-dimensional span. Column scales give only a scalar
since each old letter occurs once on input. Take limits to the
lower matrix with column $i$ equal to $e_{y_i}$ and permute slots.
This proves the converse.

Let $w_i=w_{\mathbf e_i}$ and $W_*=\sum_{i<q}w_i$. On all words
with exactly one $q$ form the rectangular map
$$
 Xv=|0\rangle v-\sum_{i<q}\sqrt{w_i}\,|i\rangle E_{iq}v .
 \tag{16}
$$
Its Gram preserves every input weight, hence preserves
$E_{q-1}$ by the domain calculation. Its polar isometry on
the larger space therefore restricts to exactly (15).
In particular we need no projector onto an unknown memory.

Here is a unitary with success block $X/\alpha$,
$\alpha=\sqrt{1+qW_*}$.

1. Prepare label zero with amplitude $1/\alpha$ and labels
   $i>0$ with amplitudes $-\sqrt{qw_i}/\alpha$.
2. For a nonzero label, reversibly record the unique position
   of $q$ and replace that letter by $i$. The position and label
   make this an injection even if $i$ already occurred.
3. On that branch undo uniform preparation on $q$ positions.
   Take the zero position register as the success subspace,
   leaving the zero-label branch untouched. Every replaced term
   acquires $1/\sqrt q$, exactly as required in (16).

The success block has least singular value at least $1/\alpha$
because the zero-label part alone is $I/\alpha$. Use the
[sign of the sum of the two projectors minus identity](tableau-reset.md#2-a-reflection-removes-the-small-leakage)
to obtain the polar isometry in $\widetilde O(\alpha)$ uses.
The input projector checks clean work and a unique $q$, and
the other projector checks success after the unitary. On a
singular pair the sign exchanges the aligned unit vectors,
so even degenerate singular spaces have the required phase.

By (14) the $w_i$ are successive increments of the partial
products of $a_i/(a_i-1)$. Since $a_i\ge2(q-i)$,
$$
       1+W_*=\prod_{i<q}\frac{a_i}{a_i-1}
        \le \frac{4^{q-1}}{\binom{2q-2}{q-1}}=O(\sqrt q).
$$
Thus $\alpha=O(q^{3/4})$. Each use costs $\widetilde O(q)$
by scans of the word and of the $a_i$. For coherent $\theta$,
compute the partial products to guard precision and prepare
the label by a binary tree of sums, then clear the arithmetic.
The products are polynomially bounded. Absolute errors inverse
polynomial in $K/\epsilon$ in the probabilities suffice by the
square-root bound on amplitude error and telescoping over uses.
Use a common upper bound on $\alpha$ for the sign resolution.
This proves the claimed count cost. The independent angle
densities in (15) here have second beta parameter one or two,
so interval masses reduce to differences of powers. The output
rotation is accounted for separately.

### What breaks for many fresh letters

For $t>1$ the count weights have a simple suffix expression.
Write $(d)_{\underline s}=d!/(d-s)!$. Expanding the beta
integrals and grouping equal suffixes gives, on finite moments,
$$
 \frac{w_{\mathbf r}}{\prod_i r_i!}
   =\frac{1}{(a_1-1)_{\underline{s_1}}}
       \prod_{i=2}^{q-1}
       \frac{(a_{i-1})_{\underline{s_i}}}
            {(a_i-1)_{\underline{s_i}}}.                         \tag{17}
$$
Even equal row lengths do not make these coefficients symmetric
within a band in this chart. For $\theta=(3,3,3,0)$ the moments
of one transfer to coordinate one and three are $1/5$ and $1/2$.

There is a sharper obstacle than the number of count labels.
Take $q=2$, $\theta=(t,0)$. On the full incoming weight $(t,t)$
the unnormalized stack in (15) has least singular value one.
The zero-transfer row is identity, and a product of $t$ singlets
is killed by every positive transfer. But $w_t=1$ and $C_t$
sends every one of the $\binom{2t}{t}$ basis words to the same
word. Thus the condition number is at least
$\sqrt{\binom{2t}{t}}$. Any single common scaling of this stack
into a contraction gives exponentially small minimum overlap.
The generic sign bound for (16) then becomes exponential.
Equation (9) gives the normalized column directly in spin labels
on this very example. The [many-destination spin law](color-spherical.md)
extends it to a growing number of destinations on one plateau.
The [physical circuit](color-harmonic.md) also implements the full
column-reading seed there. Several old plateaus generally require
a matrix normalization.

The [checks](../../../tests/test_color_flag.py) compare the
marked-position polar isometry with independent angular
quadrature at two and three coordinates, check the domain
restriction through four coordinates, and compare (17) to
the individual beta integrals using exact rational arithmetic.

## 5. A sufficient gate target and the physical decoder

Use the [physical Bell coefficient chart](physical-bell.md)
with its Gaussian QR variables and the collective reset assumption,
with common saving $\delta>0$. The cost target uses finite
**cell** outputs of (8) or (13). The quadrature serves only as
a finite test. The independent triangular variables of QR
can be prepared separately. Decode to the Gaussian matrix register,
then transfer the old irrep index to an ordinary physical copy
by the same reset on that register and the physical array.
The highest coefficient can be removed by the tilted product law.
In the convention of (2) the coefficient is
$\sqrt{D_\theta}\overline{\langle i|\pi_\theta(g)|h\rangle}$.
Use left translation on the matrix argument, or conjugate the
chart if using the opposite coefficient convention. This gives
the original physical isometry $T$, including its phase.

**Accuracy of finite cells.** The scalar output here can be any
superposition of the old coefficient functions with vector
spectators. A justification for using the chart on this larger
family is needed, since the original product input bound does
not directly apply. The following gives the guard argument.

* The triangular Gaussian coordinates still have their ordinary
  law independent of the unitary. Group derivatives in any fixed
  unit Lie direction have $L^2$ norm bounded by $|\theta|$
  times the input norm, by the tensor realization and Schur
  orthogonality. This holds with spectators.
* Each marginal density in a squared cosine, after phase
  integration, is a nonnegative polynomial of degree at most
  $w+q$ by the quadrature argument. A nonnegative polynomial
  density of degree $D$ on $[0,1]$ has maximum $O((D+1)^2)$,
  by the polynomial derivative bound on an interval, integrating
  over distance of order $(D+1)^{-2}$ from a maximum. A phase
  marginal is a nonnegative trigonometric polynomial of degree
  $O(|\theta|)$ and is bounded by the number of Fourier modes
  times its mean. These bounds control all angle endpoints
  and phase seams with inverse-polynomial guards.
* Bound a partially decoded pivot by its **least** modulus in
  the sweep. At row $i$ this is the diagonal triangular radius
  times $\prod_{j>i}\cos\chi_{ij}$. Given all earlier completed
  rotation groups in lex order, the remaining Haar variable is
  in $U(n)$, $n=q-i+1$, and the square of this product is the
  squared modulus of its first entry. Its weighted density for
  $n>1$ is again a polynomial of polynomial degree. Indeed a
  Haar matrix conditional on this squared modulus $x$ is a real
  two-plane rotation of cosine $\sqrt x$ between independent
  left and right Haar factors of $U(1)\times U(n-1)$. This
  follows by the transitive action on that level set, eliminating
  the rest of the first row and column. Averaging over the
  factors makes the polynomial in $\sqrt x,\sqrt{1-x}$ even
  in each variable, since either sign is absorbed by diagonal
  unitaries. The original density is $(n-1)(1-x)^{n-2}$.
  This gives the same polynomial marginal bound without multiplying
  a long list of individual cutoffs. The case $n=1$ has product
  one. The independent triangular radii have the usual gamma
  bounds.

Consequently the discarded norm at all guards can be made
arbitrarily inverse polynomial in $K/\epsilon$ with polynomial
thresholds. The remaining intermediate derivative and cell
estimates of [the chart analysis](physical-bell.md#4-precision-and-finite-registers)
use only the group derivative, Gaussian singular value and these
guards. In particular one can choose a common inverse-polynomial
mesh for error $\zeta$ in norm on the whole desired image.
The cell projection $F_{\rm cell}$ then satisfies
$1-\zeta^2\le H_\varnothing=F_{\rm cell}^\dagger F_{\rm cell}
\le1$. The polar correction in (8) costs $O(\zeta^2)$ in norm.
This argument controls the output discretization. It gives no
numerical stability guarantee for evaluating intermediate inverse
roots by dense arithmetic.

**Finite fixed gates.** One can instead discretize (13) separately,
without identifying those finite steps with (8). On the allowed
support every vector wavefunction in (13) is a trigonometric
polynomial of degree at most $|\theta|+m$ per angle before
including the Haar weight. Expand $M_{j-1}^{-1/2}v$ in preceding
prefix images. Set later rotations to identity in (11), absorbing
their constant factors. This gives the polynomial
$\rho(G)^\dagger F(G)$, followed by the constant matrix
$M_j^{1/2}$. The isometry already gives unit norm, regardless
of the size of the coefficients in that expansion.

Here is a uniform cell estimate for this assertion. In a single
angle with Haar density $2a\cos^{2a-1}\chi\sin\chi$, absorb
$\sqrt{2a}\cos^{a-1}\chi$ in the polynomial, treating all other
variables as Hilbert space spectators. For degree $D\ge1$,
substitute $y=\tan(\chi/2)\in[0,1]$. The result is a polynomial
of degree at most $2D$ divided by $(1+y^2)^D$. On an interval
of length $1/D$ that denominator varies by a bounded ratio.
The ordinary polynomial Markov inequality on that interval
bounds the derivative by $O(D^3)$ times the global supremum,
also for vector values by duality. Hence the maximum persists
up to a factor of two on length $\Omega(D^{-3})$. That interval
has $\cos\chi\sin\chi$ mass $\Omega(D^{-6})$ even at an
endpoint. Thus the supremum and derivative are polynomially
bounded by the weighted norm. Multiplying back by
$\sqrt{\cos\chi\sin\chi}$ gives a polynomial Hölder bound
of order $1/2$ in the ordinary flat cell code. Uniform phases
use the finite Fourier expansion directly. Telescoping over
coordinates now gives inverse-polynomial mesh for each gate,
including near vanishing pivots. Take the polar isometry of
each projected gate, whose singular values on its domain are
within $O(\zeta^2)$ of one.

The last controlled rotation can use cell representatives, with
operator error $O(mq^2)$ times the angle mesh by telescoping
individual rotations. It acts in the compressed tail array after
one carrier substitution since every map intertwines the slot
actions. Its cost fits the [dense action and rotation products](physical-bell.md#3-gates-for-dense-actions-and-the-change-of-variables)
bound. The work registers for the matrix are cleared against
the angles before decoding. All these are output accuracy
estimates, leaving implementation of each rounded gate open.

**Budget.** Suppose for some fixed $\xi>0$ one can implement
each **whole normalized band step** of (8) or, alternatively,
each fixed step of (13) with the fused input, to clean error
$\epsilon/\mathrm{poly}(K)$ at cost
$\widetilde O(K^{3-\xi})$. This includes coherent control by
the earlier cells, any work cleanup, and the last conversion
to the tail slots. The input can be restricted throughout to
the column-reading lines, and steps need only work on the ideal
incoming supports with reference systems. There are at most
$O(K^\gamma)$ bands. Including decoder and carrier adapters gives
$$
 \widetilde O\big(K^{3-\xi+\gamma}
            + K^{3-\delta}+K^{3-4\gamma/3}\big)
$$
per determinant seed. Take
$0<\gamma<\min(\delta/12,3\xi/7)$. This fits the
[seed budget](joint-seed.md#the-remaining-exponent) with
$\tau=1/3$, under the original hypotheses. More generally
$O(K^{c\gamma})$ such subcubic calls suffice for any fixed
$c$, by shrinking $\gamma$ further. A $K^3$ charge at every
band fails this test.

**What this would buy for the full transform.** To track the
losses explicitly, take lattice exponent one in the
[determinant reduction](determinant-seed.md#1-sufficient-target).
The seed bound gives $\sigma=\gamma/3$ and the closed saving
$\Delta=\gamma/3$. Take exterior exponent $\rho=\gamma/12$
in the [four-call enlargement](collective-reset.md#4-four-closed-calls-for-arbitrary-old-chains).
Then
$$
 (1+\rho)(3-\Delta)=3-\gamma/12-\gamma^2/36 .
$$
The layout fits as well. Under all the gate hypotheses of the
[rounded reduction](rounded-target.md), its equation (1) thus
gives the sufficient full exponent
$$
       \frac32-\frac{\gamma}{12\cdot16\cdot512\cdot64}
          =\frac32-\frac{\gamma}{6{,}291{,}456}.
$$
This is a conservative implication. For example, if the savings
permitted $\gamma=1/100$, the power alone would improve the
bound by a factor of only $10^{6/629145600}\simeq1.000000022$
at $n=10^6$. Constants and logarithms are omitted. This is
neither a gate estimate nor a prediction of a crossover.

The [individual pair costs](color-tiles.md#3-all-pair-readouts-within-the-gate-budget)
already allow repeated readouts on a common physical encoding.
The missing operation is to synthesize the conditional transfer,
including its terminal phase, within that budget. Formula (7)
still sums over all future cells in the finite reference.
Equation (12) replaces this sum by one fixed recursion on the
memory, but the matrices can still be exponentially large. No
strict unrestricted exponent saving is established here.
