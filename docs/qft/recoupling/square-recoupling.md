# The entire open square as a crossed 9j transform

15 December 2026. **Exact algebraic factorization.** Work in the
real Young orthogonal convention of the [open grid](../routing/band-grid.md).
The two incoming edges may be nonempty. All internal match bits,
including superpositions of different total counts, are consumed.

The central operation is one recoupling of four representations with
a change of which labels are inputs and a specific dimension factor.
The usual four-factor recoupling is often called a unitary $9j$
coefficient. Here the nine shapes are representations of symmetric
groups combined by **outer** products. We define every coefficient
below. No formula for an $SU(2)$ symbol is assumed.

For every rectangle the result is
$$
 \boxed{\displaystyle
 G= B_{\rm out}
   \left(\bigoplus_{\alpha,\beta}
             I_{\rm signed\ indices}\otimes K_{R,S}^{\alpha,\beta}
   \right) B_{\rm in}^{\mathsf T}.}                         \tag{1}
$$
Both frames are orthogonal. The central blocks are orthogonal and
independent of the number of runs, their subdivision and the
chosen signed carrier vectors. They use **no internal grid shapes**.
The [two-tree construction](recoupling-tree.md) uses these same
blocks directly to implement the full Fourier transform in coupled
bases. The [exterior Hahn factorization](crossed-hahn.md)
gives a near-linear circuit for two families of rectangular
margins. A sub-three-halves circuit for general blocks remains open.

## 1. The nine shapes and the six multiplicity indices

Write $[\lambda]$ for the real irrep of the symmetric group on
$|\lambda|$ letters, $d_\lambda=\dim[\lambda]$, and
$\Delta_\lambda=d_\lambda/|\lambda|!$. Use $\Delta_\varnothing=1$.
For each triple choose once and for all a real orthonormal set of
Littlewood–Richardson (LR) embeddings
$$
 C^{\lambda,e}_{\mu,\nu}:[\mu]\otimes[\nu]\longrightarrow [\lambda]
       \quad\text{for restriction to }S_{|\mu|}\times S_{|\nu|}.
$$
Their ranges form the full decomposition as $\mu,\nu,e$ vary at
fixed subgroup sizes. Equivalently the same embedding uses a map
$[\nu]\to[\lambda/\mu]$ on the skew suffix and is the identity on
the prefix $[\mu]$. Empty factors use the identity. All six
embeddings below must use consistent bases, including the indices
of repeated copies.

Let the active V and H axes have lengths $h=\sum h_i$, $k=\sum k_j$.
The southwest and northeast shapes $R,S$ satisfy
$|R|+k=|S|+h=N$. The last row and column of the following array
record how the two outgoing axes are coupled.
$$
 \begin{array}{cc|c}
  \kappa & \eta & S\\
  \xi    & \omega & \alpha\\ \hline
  R & \beta & T
 \end{array}                                                  \tag{2}
$$
Every row and column has a binary LR embedding. In particular
$|\alpha|=h$, $|\beta|=k$, and $|T|=N$. The upper left square
has respective sizes $r,c,a,z$ in reading order, with $z$ the
number of hits, $a=h-z$, $c=k-z$, $r=N-h-k+z$. Name its maps
$$
 \begin{array}{lll}
 u:\kappa,\xi\to R,&v:\kappa,\eta\to S,&
 p:\xi,\omega\to\alpha,\qquad q:\eta,\omega\to\beta,\\
 X:S,\alpha\to T,&& Y:R,\beta\to T .
 \end{array}
$$
A letter such as $u$ stands for the selected embedding and its copy
index, and a shape in a map denotes its carrier space.

The **ordinary** recoupling is the scalar $W$ defined by
$$
 [X(v\otimes p)]^\dagger \rho_T(w)[Y(u\otimes q)]
                  = W\, I.                                  \tag{3}
$$
Identify the leaf factors across the swap in this display.
The permutation $w$ carries the four consecutive groups of letters
from $[\kappa,\xi,\eta,\omega]$ to $[\kappa,\eta,\xi,\omega]$,
preserving order within groups. The operator on the left, after
this tensor identification, intertwines an irreducible product.
Schur's lemma proves it is scalar. A **single** choice of unit
basis vector in each of the four leaves evaluates it. It is the
overlap of two ways to couple four leaves into $T$.

Now fix $R,S,\alpha,\beta$, keeping the four outside shapes in
(2) constant. The input is $(\kappa,\xi,\eta,\omega,u,v,p,q)$,
and the output is $(T,X,Y)$. The required **crossed** block is
$$
 \boxed{\displaystyle
 K_{(T,X,Y),(\kappa,\xi,\eta,\omega,u,v,p,q)}
  =\left(\frac{\Delta_T\Delta_\kappa\Delta_\xi
                     \Delta_\eta\Delta_\omega}
                    {\Delta_R\Delta_S\Delta_\alpha\Delta_\beta}
    \right)^{1/2} W .}                                       \tag{4}
$$
This changes which entries of the array are summed in an inner
product. Orthogonality in the ordinary orientation does not prove
orthogonality in (4). In particular treating (3) as an oracle and
renaming its wires would miss the normalization.

## 2. Proof in the unrestricted open rectangle

First take all steps to be singletons. Keep the two outer shapes
fixed and write $A=S_h\times S_k$. At input, choose a partial
matching of size $z$, an incoming V word in $[R/\kappa]$, and an
incoming H word in $[S/\kappa]$, with old positions taken in
increasing order. These singleton axes carry ordinary symmetric
group actions on active ranks. The group $A$ transports matchings.
At the canonical matching the old positions come first and the last
$z$ positions are matched in order. Its stabilizer and orbit size are
$$
 H=S_a\times S_c\times\operatorname{diag} S_z,\qquad
 L=[A:H]=\frac{h!k!}{a!c!z!}.
$$
Consequently the input and output unitary representations are
$$
 \begin{aligned}
 {\cal I}&=\bigoplus_{z,\kappa}
  \operatorname{Ind}_H^A\big([R/\kappa]\otimes[S/\kappa]\big),\\
 {\cal O}&=\bigoplus_{T}[T/S]\otimes[T/R] .
 \end{aligned}                                               \tag{5}
$$
The diagonal subgroup acts trivially at the canonical matching.
The cut action in [the grid proof, §2](../routing/band-grid.md) shows
that $G:{\cal I}\to{\cal O}$ is a unitary $A$-intertwiner.
This also follows by applying the complete group Fourier transform
to the last rectangle with any two straight exterior paths.

### The two frames

On the output use the skew suffixes of $X\otimes Y$. On the input
use the skew suffixes of $u,v$ and define
$$
 D=(u_{\rm skew}\otimes v_{\rm skew})
   (I_\xi\otimes I_\eta\otimes\langle\Phi_\omega|)
   (p^\dagger\otimes q^\dagger),\qquad
 \Phi_\omega=\frac1{\sqrt{d_\omega}}\sum_l |l,l\rangle ,
$$
with factors grouped by name. This is the canonical-matching map
from $[\alpha]\otimes[\beta]$ to $[R/\kappa]\otimes[S/\kappa]$.
The vector $\Phi_\omega$ is the unit invariant of the diagonal
$S_z$. Distinct hit irreps on the two sides have no invariant.
All possible $H$-intertwiners are obtained in this way, by
decomposing each restriction into its LR factors. In particular
$\|D\|_F^2=d_\xi d_\eta$ and distinct channel maps are orthogonal
in the Frobenius inner product.

For one representative $g$ per left coset, transport the fiber by
$g$ and set
$$
 J b=\sqrt{\frac{d_\alpha d_\beta}{L d_\xi d_\eta}}
       \sum_{gH} g\cdot D\,\rho_{\alpha,\beta}(g^{-1})b .
                                                               \tag{6}
$$
Each summand lies over its own matching. The $H$ intertwining
makes it independent of representative. By Schur's lemma the
cross-products $J^\dagger J'$ on a fixed carrier are scalar.
Taking traces using the norm of $D$ gives the identity for equal
channels and zero for different ones. Completeness follows from the
same restriction decomposition, or Frobenius reciprocity. Thus
(6) and the output embeddings give unitary frames. In these frames
$G$ is the identity on the two carrier factors times a unitary
between their multiplicity spaces.

### Computing that unitary

On the canonical matching, for old skew words $f,g$ and new
skew words $x,y$ in the V and H directions, respectively, the
uncompressed grid coefficient is
$$
 \sqrt{\frac{\Delta_T\Delta_\kappa}{\Delta_R\Delta_S}}\,
      \langle g,x|\rho_{T/\kappa}(w)|f,y\rangle .             \tag{7}
$$
To check the factor, complete the rectangle to $S_N$ and apply
the canonical permutation $w$ to the Fourier transform. Fix any
common tableau of $\kappa$ and test the exterior words extending
it to $R$ and $S$ against $f$ and $g$. The northwest identity
gives $\sqrt{\Delta_\kappa}$, and the two identity-representative
inductions copy the old words with multipliers
$\sqrt{\Delta_R/\Delta_\kappa}$ and
$\sqrt{\Delta_S/\Delta_\kappa}$. In the full transform one gets
$\sqrt{\Delta_T}$ times the Young matrix element. Division gives
(7). The canonical singleton matching is a basis label, so no
orbit multiplier belongs in (7).

Take the trace of $(X_{\rm skew}\otimes Y_{\rm skew})^\dagger G J$
on $[\alpha]\otimes[\beta]$ and divide by $d_\alpha d_\beta$.
All $L$ summands in (6) give the same trace by equivariance.
Insert (7) and $D$. The remaining contraction is
$d_\xi d_\eta d_\omega$ identical diagonal elements of (3),
each divided by $\sqrt{d_\omega}$. The product of all factors is
$$
 \sqrt{\frac{\Delta_T\Delta_\kappa}{\Delta_R\Delta_S}}\,
 \sqrt{\frac{L d_\xi d_\eta d_\omega}{d_\alpha d_\beta}}\,W,
$$
which is (4). This proves both the value and orthogonality of
the realigned matrix for every size. Orthogonality sums over
**all** admissible $z$, including the variable matching sector.

## 3. Compressing both signed edges

Restrict $[\alpha]$ to the prescribed character on
$\prod_i S_{h_i}$ and $[\beta]$ to that on $\prod_j S_{k_j}$.
Choose their normalized signed chain bases. These are exactly the
spectator indices in (1), with one copy per compatible pair.
Projecting the frames to these characters preserves their unitarity
between the corresponding bases. On a smaller promised carrier,
only the selected spectator vectors are needed.

For an explicit incoming frame entry take the canonical location
in each signed run, old positions first and then hits ordered by
partner. Let $a_i,c_j$ be its old lengths and choose $g$ carrying
the single global matching in (6) to this runwise placement,
keeping old ranks in order. Pair $D\rho(g^{-1})$ on the chosen
spectator vectors with the two incoming signed skew vectors.
Multiply by the prefactor of (6) and by
$$
                  \sqrt{\frac{\prod_i h_i!\prod_j k_j!}
                               {\prod_i a_i!\prod_j c_j!}} .
$$
Indeed this is the square root of the number of placements.
The opposite signs permit at most one hit in each cell. The
incoming signed shuffle and the projected carrier have the
same character phases on every placement, so their inner
product collects them constructively. The outgoing frame uses
just the two signed-chain overlaps with the skew suffixes of $X,Y$.
The prescription keeps the exterior-hole conventions of
[the open grid](../routing/band-grid.md). It requires neither a choice
of unrecorded hit order nor a surviving copy of the hit table.

### Closed case and particle–hole symmetry

If $R=S=\varnothing$, only
$\kappa=\xi=\eta=\varnothing,\ \alpha=\beta=\omega=T$ survive.
The central block is the identity. The conversion from the binary
table to the carrier basis is still a nontrivial part of the work.

More precisely, for $p$ V runs and $q$ H runs the simultaneous
fixed-margin space is the weight space in
$\bigwedge^m(\mathbb C^p\otimes\mathbb C^q)$, $m$ the hit count.
Map a sorted list of distinct pairs to its normalized alternating
tensor. Factoring the sorting into the two lists of repeated letters
gives the signed orbit basis, up to a phase per table. To see the
Fourier side, apply Schur–Weyl on each tensor power before projecting
onto the diagonal sign of $S_m$. The two Specht labels must be
transposes and contract against a unit invariant, leaving
$\bigoplus_T Q_{T^\top}(\mathbb C^p)\otimes Q_T(\mathbb C^q)$.
Equivalently one can twist the V Specht action by the sign first.
It transposes tableaux, turning the run signs into trivial
characters on both letter lists. The normalized contraction is
the same Fourier identification, by Schur orthogonality. Successive
letter-prefix restrictions give the two GT patterns. At each
step Pieri is multiplicity free, so the two signed chain bases
and these patterns agree up to phases. One can also fix the
patterns by the commuting centers on the successive letter
prefixes, after fixing the weight.

Hodge duality takes a sorted table to its bitwise complement up
to sign, interchanging the exterior degrees $m$ and $pq-m$.
For a prefix of $i$ rows the determinant twist on its unitary
group is $\det^q$, and for $j$ columns it is $\det^p$. Dualizing
and adding the determinant weight complements each GT shape
in the corresponding rectangle, reversing its order of parts.
This proves the absolute-value identity used in the
[determinant obstruction](square-gaussian.md).

## 4. The rescaling can be exponential even for balanced carriers

Let $\nu=(b^b)$ and take
$$
 \kappa=\xi=\eta=\alpha=\beta=\nu,\quad\omega=\varnothing,
 \quad R=((2b)^b),\quad S=(b^{2b}),\quad
 T=((2b)^b,b^b).
$$
All four added skew shapes are translated squares. $R\cap S=\nu$
forces $\kappa$ and zero hits by sizes. $R\cup S=T$ forces the
outgoing shape. Each coupling has multiplicity one. The crossed
block has modulus one. In contrast (3) has squared modulus
$$
 |W|^2=\frac{\Delta_R\Delta_S}{\Delta_T\Delta_\kappa}
  =\prod_{1\le i\le b<j\le2b}
       \left(1-\frac{b^2}{(b+j-i)^2}\right)
  \le (8/9)^{b^2}.                                         \tag{8}
$$
For the product, use the hook formula in Vandermonde form with
coordinates $\lambda_i+2b-i$. The individual factorials cancel.
Only pairs of rows across the halfway point contribute, with
initial gap $b+j-i$ and shifts $+b,-b$ in the numerator.

This example is deliberately a one-dimensional crossed sector.
It is easy to implement directly. It rules out a uniform inverse
polynomial success estimate for **postselecting the ordinary
overlap** and then amplifying it. It gives no lower bound on a
direct implementation of (4).

## 5. Validation and remaining costs

The [reference](../../../experiments/square_recoupling.py) constructs LR
maps by resolving one tableau's joint Jucys–Murphy eigenspace,
then transporting it along adjacent swaps. It evaluates (3) on
one set of leaf indices and builds both boundary frames directly.
The comparison sweep uses separate exterior cells. The
[tests](../../../tests/test_square_recoupling.py) include the following.

* A $3\times3$ rectangle with $R=S=(2,1)$ and lengths $(2,1,1)$
  and $(1,2,1)$ has dimension 135. The maximum entry discrepancy
  was below $7\cdot10^{-16}$ in the reference run.
* With all four outside shapes $(2,1)$ the crossed block is
  $10\times10$, mixes all hit counts from zero to three and
  has four outgoing channels at $T=(3,2,1)$ because each LR
  multiplicity is two. The unweighted realignment fails
  orthogonality. Varying the leaf indices leaves (3) unchanged.
* The rectangular example checks (8) independently by the Young
  matrix element for $b=1,2$ and by exact products at larger sizes.

The dense bases are validation tools. Efficient coherent synthesis
of the crossed block and, for (1), the boundary frames remains
open. A [binary-tree schedule](recoupling-tree.md) bypasses
the general signed frames when building the QFT from scratch.
A separate [stable-limit factorization](square-duality.md)
replaces the open problem by a closed hit transform and a
compressed skew panel exchange.
