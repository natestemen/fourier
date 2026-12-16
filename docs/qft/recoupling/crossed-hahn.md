# An exterior Hahn factorization of the crossed 9j

15 December 2026. **Result for two growing multiplicity-free
families.** A single exterior power gives the entire crossed
matrix, including the dimension factors. Its determinant size is
the smaller of the number of particles and holes if complementary
minors are used. A direct spin circuit has near-linear gate count
in the number of letters. A recent quantum Hahn transform gives
an even smaller bound for compact subset inputs.

This is a result for the **central block** of the
[open-square factorization](square-recoupling.md). The
[two-tree QFT](recoupling-tree.md) needs other blocks as
well. Its general exponent is unchanged.

## 1. Statement

Use the following array, with the orientation of the crossed
transform fixed throughout.
$$
 \begin{array}{cc|c}
 \kappa&\eta&S\\
 \xi&\omega&\alpha\\ \hline
 R&\beta&T
 \end{array}
 \qquad
 R=(r^p),\quad S=(s^p),\quad \alpha=(a^q),\quad\beta=(b^q).
$$
Assume $q=p+e$, $p\ge1$, $e\ge0$, $r+b=s+a$ and, if $e>0$,
$r=s$ and $a=b$. These conditions include four different
widths of a common height, as well as two matched pairs of
different heights. The total letter count is $m=pr+qb=ps+qa$.

Put
$$
 \begin{gathered}
 h=\min(r,s,a,b),\quad u=\max(0,r-a),\quad N=h+p-1,\\
 r_1=r+p-1,\quad s_1=s+q-1,\quad
 a_1=a+p-1,\quad b_1=b+q-1,\qquad M=r_1+b_1.
 \end{gathered}
$$
The one-particle transform $H$ has $N+1=p+h$ sites. It is the
ordinary **one-row** crossed matrix on the four effective widths
$r_1,s_1,a_1,b_1$. Its columns $t=0,\ldots,N$ have physical
positions $x=u+t$. Its rows $y=0,\ldots,N$ are the positive-leading
orthonormal polynomials in $x$ multiplied by the square root of
the weight
$$
             w(x)=\binom{r_1}x\binom{b_1}{s_1-x}.
$$
Equivalently, in terms of normalized Hahn functions including
their own weights,
$$
       H_{y,t}=(-1)^{t+y}\widehat Q_{N-y}
                            (t;|r-a|, |r-s|+e, N).
$$
See [the one-row derivation and circuit](hahn-circuit.md).
In particular the degree reversal and signs matter.

Pad the shapes with trailing zeros. The two subset labels are
$$
 \begin{aligned}
 X(\kappa)&=\{\kappa_i+p-i-u:1\le i\le p\},\\
 Y(T)&=\{T_{q+i}+p-i:1\le i\le p\}.
 \end{aligned}
$$
Take both subsets in **increasing** order. Then in the coherent
line convention of §3,
$$
 \boxed{\displaystyle
               K_{T,\kappa}=\det H[Y(T),X(\kappa)] .}          \tag{1}
$$
This includes the complete signed amplitude and its normalization.
In another real LR gauge, apply the signs of the four incident
input embeddings and the two output embeddings. No entry-by-entry
gauge choice is being made.

For example if all four margins are $(d^d)$, this is a
$\binom{2d}d$-dimensional transform on $m=2d^2$ letters, implemented
by $d$ copies of a $2d$-site Hahn transform in the antisymmetric
subspace. At $d=32$ there are $1,832,624,140,942,590,534$ channels
but only 64 one-particle sites.

### Why these are coordinates on all channels

For a diagram $\nu$ inside $(w^l)$ let $\bar\nu^{w,l}$ denote
the rotated complement, with parts $w-\nu_{l+1-i}$.
Coupling into a rectangle is determinant duality and forces
$$
 \xi=\bar\kappa^{r,p},\qquad \eta=\bar\kappa^{s,p},\qquad
 \omega=\bar\xi^{a,q}=\bar\eta^{b,q}.
$$
Thus $u\le\kappa_p\le\cdots\le\kappa_1\le u+h$ and every such
shape occurs. The output has the form
$$
 T=(r+b-\delta_p,\ldots,r+b-\delta_1,\ b^e,\
              \delta_1,\ldots,\delta_p),\qquad \delta\subseteq(h^p).
$$
Here $b^e$ means $e$ consecutive middle rows and disappears for
$e=0$. The [spectral lemma, §§1 and 5](crossed-spectral.md)
proves the output classification. Both labels therefore range
over every $p$-subset of $0,\ldots,N$ exactly once. All six LR
multiplicities are one.

## 2. A polynomial identity for the crossed normalization

The following step works before restricting to rectangles.
Write $Q_\lambda$ for the polynomial Schur functor, $[\lambda]$
for the Specht factor and $\Delta_\lambda=d_\lambda/|\lambda|!$.
Use real orthonormal Schur–Weyl identifications, extended to
complex coordinates. In tensor products of Schur functors use
the LR maps dual to the chosen Specht subductions. These maps
can be defined by decomposing the tensor powers first in two
consecutive groups and then all together.

Take a matrix $Z$ between two direct sums of vector spaces with
row and column block sizes $p,q$. Label the four blocks in
reading order by $\kappa,\eta,\xi,\omega$. For the rectangle
margins the four external vectors are unit determinant vectors.
Let $v_{R,\beta}$ and $v_{S,\alpha}$ be their embeddings into
$Q_T$ for the **direct sum** decomposition. Define
$$
     G_T(Z)=\sqrt{\Delta_T}
               \langle v_{S,\alpha},Q_T(Z)v_{R,\beta}\rangle .
$$
For an input define $F_\kappa(Z)$ as follows.

* Split the two column determinant vectors by the tensor product
  couplings $R\to\kappa,\xi$ and $\beta\to\eta,\omega$.
* Apply the four $Q_\nu(Z_{ij})$ to the resulting factors.
  Pair the two rows against the determinant vectors split by
  $S\to\kappa,\eta$ and $\alpha\to\xi,\omega$.
* Multiply by $\sqrt{\Delta_\kappa\Delta_\xi\Delta_\eta\Delta_\omega}$.

In a general sector one retains the four external carrier vectors
and every multiplicity index. The exact change of polynomial basis is
$$
                  G_T(Z)=\sum_\kappa K_{T,\kappa} F_\kappa(Z).
                                                               \tag{2}
$$
In particular it is the **crossed** coefficient of the square note,
not the unweighted ordinary overlap.

Here is a normalization proof. Realize $Q_T(Z)$ on $m$ tensor
slots and take the normalized trace on its Specht index. Projecting
a unit direct-sum vector of type $R,\beta$ to the canonical slot
placement uses
$$
 \sqrt{\frac{d_T}{\binom m{|R|}d_Rd_\beta}}\ C_{R,\beta}^{T\dagger}
             =\sqrt{\frac{\Delta_T}{\Delta_R\Delta_\beta}}\,
                              C_{R,\beta}^{T\dagger}
$$
on the Specht factor. Indeed summing its squared norm over the
$\binom m{|R|}$ congruent placements gives the identity by
Schur orthogonality. This also specifies the phases of the
direct-sum identification. The other endpoint has the analogous
factor. Group terms by the simultaneous row and column placement
of each tensor slot. There are $m!/\prod_\nu |\nu|!$ placements
at given corner sizes. In any such term split into the four
Specht types. The remaining Specht contraction is
$W\prod_\nu d_\nu$ by the scalar identity (3) of the
[recoupling proof](square-recoupling.md), with the middle
two blocks interchanged. Here and below a product over $\nu$
runs over the four corners. Including the trace $1/d_T$, but
before the square-root normalizations of $F,G$, leaves
$$
                 W\,\frac{\prod_\nu\Delta_\nu}
                    {\sqrt{\Delta_R\Delta_S\Delta_\alpha\Delta_\beta}}.
$$
Multiplying by $\sqrt{\Delta_T}$ and dividing by
$\sqrt{\prod_\nu\Delta_\nu}$ gives exactly (4) of that proof.
This establishes (2) without a sum over the interior growth shapes.

## 3. Fixing the lines and evaluating the corner polynomials

In the column-wedge realization of $Q_\nu(\mathbb C^l)$ take
unit highest and lowest vectors with every individual wedge in
increasing coordinate order. For a tensor coupling into a determinant
choose the splitting with positive coefficient at the first
factor's highest and the second factor's lowest vector. For the
two outgoing direct-sum lines use the common extremal-vector
orientation of [the spectral lemma, §4](crossed-spectral.md).
The same line convention is used for all widths with a given
$T,p$ in the equal-height case. The orientation of the shared
extremal vector cancels from $G_T$. For $e>0$ both lines are
identical and any common sign cancels.

These prescriptions are compatible on their overlaps. For two
nonempty rectangles of common height whose product couples to a
rectangle, the target is the horizontal sum or the vertical stack
of equal widths. For the horizontal sum choose the common highest
vector to be the product of the initial column wedges. Apply the
fold map $[I_p\ I_p]$ from the two alphabets onto one. Project
onto the target highest vector. In the normalized trace model
of §2, on the direct-sum line this gives the tensor coupling
of the two determinant vectors times a positive placement factor
(the two Specht maps contract to the identity). On the required
weight space the adjoint fold applied to the highest vector is a
positive multiple of the paired lowering vector. Indeed it
replaces every $e_i$ by $e_i+e_{p+i}$, and the weight projection
selects exactly $b$ lowerings in each pair. Thus the two sign
tests agree. For the vertical stack the ordered full determinant
has first the initial and then the terminal coordinates, as in
the high-first, low-second test.
For an empty source use the identity embedding. This specifies
one consistent choice, without claiming that every software
implementation of subduction makes the same choices.

Restrict $Z$ to $p$ rotations
$\left(\begin{smallmatrix}c_i&-s_i\\s_i&c_i\end{smallmatrix}\right)$
and $e$ identity directions, with $c_i^2=z_i$, $s_i^2=1-z_i$,
$c_i,s_i>0$, and distinct $z_i$. Write $C=\operatorname{diag}(c_i)$,
$D_s=\operatorname{diag}(s_i)$ and $B=C^2D_s^{-2}$.
For $d_l(\nu)=\dim Q_\nu(\mathbb C^l)$ the result is
$$
 F_\kappa =
 (-1)^{|\eta|}\frac{\sqrt{\prod_\nu\Delta_\nu}}
                       {d_p(\xi)d_q(\xi)}
 \begin{cases}
 \displaystyle
    \prod_i c_i^{a-r}s_i^{r+s}\ s_\kappa(B),&e=0,\\
 \displaystyle
    \prod_i c_i^{r+b}\ s_\xi(B^{-1}), &e>0 .
 \end{cases}                                                 \tag{3}
$$
Here $s_\lambda$ is a Schur polynomial. The apparent negative
powers are harmless on the open set used for comparison.

To derive (3), the splitting of a determinant line is a normalized
dual pairing. The two $p$-dimensional pairings contribute
$1/d_p(\xi)$ and the two $q$-dimensional pairings contribute
$1/d_q(\xi)$. In the equal-height case use $Q_\kappa$ as the
carrier around the contraction loop. Its two neighbors are
$Q_\kappa^*\otimes\det^r$ and $Q_\kappa^*\otimes\det^s$,
and the opposite factor is $Q_\kappa\otimes\det^{a-r}$.
The diagonal blocks act by $C$, the off-diagonal blocks by
$D_s$ after extracting the sign $(-1)^{|\eta|}$. Dual actions
invert the blocks on the loop. Taking the trace gives $s_\kappa(B)$.

For $e>0$ take $\xi=\eta$ around the loop. The off-diagonal
blocks include the inclusion into, and projection from, the
first $p$ coordinates in dimension $q$. The two other factors
are the determinant duals of $\xi$ in dimensions $p$ and $q$.
The diagonal operators there give the respective determinants
to powers $r,b$ times inverse actions. The whole composition
on $Q_\xi(\mathbb C^p)$ is $Q_\xi(B^{-1})$, giving the second
formula.

For clarity about the pairing signs, reversing the alphabet
takes the highest vector of $Q_\nu$ to the ordered lowest
vector with sign $(-1)^{n(\nu)}$, where
$n(\nu)=\sum_i(i-1)\nu_i=\sum_j\binom{\nu'_j}2$.
For a determinant of width $w$ in dimension $l$ the low-first,
high-second coefficient relative to high-first, low-second
has sign $(-1)^{w\binom l2-n(\nu)-n(\bar\nu)}$.
In the first loop the last two couplings use this reversal.
Their signs multiply to $+1$ since
$n(\xi)-n(\eta)=(r-s)\binom p2$ and $r+b=s+a$.
One can check the scalar identifying the loop on the ordered
extreme vectors, since the determinant-twisted dual identifications
are unique up to scalar. For $e>0$ each pairing is used twice
in the same orientation, and the inclusion sends the highest
vector to the highest vector. This leaves just the displayed
off-diagonal sign.

## 4. The determinant collapse

Let $\Phi_x(z)$ be the one-row input polynomial for the effective
widths, and $\Psi_y(z)$ the corresponding normalized output
coefficient. Explicitly
$$
 \Phi_x(z)=\frac{(-1)^{s_1-x}
          c^{2x+a-r}s^{r_1+s_1-2x}}
       {\sqrt{x!(r_1-x)!(s_1-x)!(x+a-r)!}},
       \qquad c=\sqrt z,\quad s=\sqrt{1-z}.
$$
By (2) in rank one and the [one-row Hahn identity](hahn-circuit.md),
$\Psi_y=\sum_{t=0}^N H_{y,t}\Phi_{u+t}$. Let
$V(z)=\det[z_j^{p-i}]$ and $\gamma_l=\prod_{i=0}^{l-1}i!$.
Then for $X=X(\kappa)$, with rows in increasing order,
$$
 F_\kappa(z)=
 \frac{(-1)^{pe}\gamma_p\gamma_q}
      {\sqrt{\gamma_e\prod_{j=0}^{e-1}(b+p+j)!}}\,
 \frac{\det[\Phi_{u+t}(z_j)]_{t\in X}}
      {V(z)\prod_js_j^e}.                                    \tag{4}
$$

Here are the cancellations giving (4). Put $x_i=\kappa_i+p-i$
in decreasing order. In the common-height case the four shifted
coordinate lists are $x$, the reversals of $r_1-x,s_1-x$, and
$x+a-r$. The hook formula $\Delta_\nu=V(l)/\prod l_i!$ in
the decreasing shifted coordinates $l$ cancels the Weyl factors
$d_p(\xi)^2=V(x)^2/\gamma_p^2$. In the extra-height case set
$t_i=\xi_i+p-i$ in decreasing order. The shifted coordinates
of $\omega$ consist of $b+q-1,\ldots,b+p$ followed by the
reversed list $b+p-1-t_i$. Thus
$$
 V(\omega_i+q-i)=
   \gamma_e V(t)\prod_i (t_i+e)!/t_i!,
 \qquad
 d_q(\xi)=\gamma_e V(t)\prod_i[(t_i+e)!/t_i!]/\gamma_q.
$$
Using $t_{p+1-i}=r_1-x_i$ gives the four factorials in $\Phi$.
Also $s_\xi(B^{-1})=\det(B)^{-r}s_\kappa(B)$.
Now use the Schur alternant and
$V(z/(1-z))=V(z)/\prod_i s_i^{2(p-1)}$.
The total exponent in the one-variable signs is
$|\eta|+pe+\binom p2$. Reversing the alternant rows removes
$\binom p2$. This gives (4), including the factor from the
unpaired coordinates.

On the other side the [Jacobi determinant](crossed-spectral.md)
implies that $G_T$ is proportional to
$$
               \frac{\det[\Psi_y(z_j)]_{y\in Y(T)}}
                    {V(z)\prod_js_j^e}.                       \tag{5}
$$
Indeed the effective one-particle Jacobi degrees are $N-y$,
the required decreasing degrees. The Jacobi exponents are
$|r-a|,|r-s|+e$. When $e>0$ the factor $s_j^e$ belongs to
the one-row coefficient but comes from Haar measure in the
higher-rank identity. The ratio of the signs in §4 of the
spectral lemma is $(-1)^{pe}$ in both cases. Thus the row
constant in (5) has precisely the sign of the common constant
in (4).

Expand (5) by Cauchy–Binet. Independence of the input polynomials
in (4) follows from the distinct Schur alternants. Comparing with
(2) gives a **positive row scaling** of the exterior transform in
(1). Both matrices are orthogonal, so every row scaling is one.
This avoids computing a small or oscillatory normalization on the
circuit. The argument also resolves spectral degeneracies that a
single quadratic Casimir cannot distinguish.

## 5. Multivariate polynomials and gates

The first row, $Y=\{0,\ldots,p-1\}$, is positive on every subset.
Its squared entries are the discrete orthogonal polynomial ensemble
$$
 \Pr(X)=\frac1Z
        \prod_{t\in X}w(u+t)\prod_{t<t'\in X}(t'-t)^2 .
$$
Dividing any row by the first gives a symmetric multivariate
polynomial, namely the alternant of the corresponding degrees
divided by the ground-state alternant. Its total degree is
$\sum_{y\in Y}y-\binom p2$. This yields a unitary factorization
of the entire multivariate transform despite the dependent weight.

Convert between partitions and the shifted subsets by reversibly
adding the offsets. The other corners and upper output rows are
determined, so erase their redundant encodings before mixing or
reconstruct them afterward. The [Hahn circuit](hahn-circuit.md)
uses a signed superposition of the orderings, applies $H$ to
each register, and erases the order registers by antisymmetry.
Taking complementary minors costs just the two index parities
and reversible complementation because $\det H=1$.

* The elementary half-spin circuit on $v=\min(p,h)$ particles
  or holes costs $\widetilde O(1+v(p+h))=\widetilde O(1+ph)$
  including the list conversions for $h>0$. When $h=0$ the
  subset is full and the block is trivial. This is
  $\widetilde O(1+m)$, including when the shape labels are
  processed by linear scans.
* Taking the clean parameter-controlled Hahn circuit of
  [Prakash et al., Theorems 7.6 and 7.9](https://arxiv.org/pdf/2612.17727)
  gives $\widetilde O(p)$ with the $p$-entry sorted lists and
  compact exterior controls. It does not require a scan of the
  whole one-particle lattice. For four equal squares this is
  $\widetilde O(\sqrt m)$. Charge any longer input encoding
  separately.

For the extra-height case, the effective four widths in the
circuit note before adding $p-1$ are $r,s+e,a,b+e$. Their minimum
is still $h$. Large offsets only affect the bit precision.
The [reference](../../../experiments/crossed_rectangles.py) checks all
matrix entries against Young subduction in small examples. It
also evaluates the Haar-normalized Jacobi determinant and the
four-corner contraction independently in larger ones.
The [tests](../../../tests/test_crossed_rectangles.py) include the
eigenvalue collision at two particles on seven sites. The
separate [spin tests](../../../tests/test_hahn_circuit.py) include
full-output path cleanup and finite-angle perturbations.
These are numerical checks of a circuit derivation. They do
not compile the full network to a finite gate set.

## 6. What is still missing for the full QFT

The four rectangles are a restriction on the **outer shapes**
of a node. An unrestricted balanced tree has no such promise.
For instance $R=S=\alpha=\beta=(2,1)$ already has two copies
in each outgoing coupling to $T=(3,2,1)$. Their $2\times2$
copy labels cannot be removed by a phase convention. This is
a [verified ten-channel example](../../../tests/test_square_recoupling.py).
There are seven distinct $T$ labels. Any construction with
rows $K_{(T,i,j),X}=c_{T,i,j} f_T(X)$ has rank at most seven,
so its operator distance from a unitary is at least one, by
testing on a unit vector in its kernel. In particular even an
arbitrary function of all the central characters of $T$ cannot
resolve the four rows at $(3,2,1)$ without additional labels.

A separate [Pieri determinant](crossed-pieri.md) handles two
single-row factors with arbitrary remaining shapes. Its determinant
is a scalar formula and currently lacks a fast unitary realization.
The polynomial identity (2) survives arbitrary margins with vector
and copy indices. Extending the determinant collapse to those
matrix-valued coefficients, or decomposing their unitary transform
into a controlled sequence of such scalar blocks, would address
the general case. The gate bounds above imply no saving on a
tree node with unconstrained margins.

### A growing family with bounded copy counts

**Follow-up.** The [exact classification](../marks/box-channels.md)
sharpens the preliminary bound below to two. The
[asymmetric circuit](../marks/box-balanced.md) uses the
[rectangular predecessor](../marks/box-decoder.md) to handle
both copies at near-linear cost for balanced shapes.
The [hook circuit](../marks/box-hook.md) handles
width one. The [auxiliary column factorization](../marks/box-closure.md)
works algebraically at all aspect ratios.

There is a controlled first step beyond the determinant lines.
Take all four margins equal to $\rho=(r+1,r^{p-1})$ with $r\ge1$.
At $p=2,r=1$ this is exactly the ten-channel example. In $p$
dimensions $Q_\rho=\det^r\otimes\mathbb C^p$. Every input
coupling to $\rho$ is still multiplicity free. For instance
$c_{\kappa,\xi}^\rho$ counts $Q_\xi$ in
$(\det^r\otimes Q_\kappa^*)\otimes\mathbb C^p$, so $\xi$ is obtained
by adding one box to the shifted dual weight
$(r-\kappa_p,\ldots,r-\kappa_1)$. Pieri applies after a common
determinant shift if that weight has a negative part.

Each output multiplicity $c_{\rho,\rho}^T$ is at most **eight**,
independent of $p,r$. Indeed $\rho$ occurs in $(r^p)$ times a
single box. Couple the two rectangles first, then add two boxes
in order. Any predecessor $\nu$ before the additions has
$\nu_i+\nu_{2p+1-i}=2r$ and contributes once. Thus the counts
$T_i+T_{2p+1-i}-2r$ in the $p$ row pairs are nonnegative and
sum to two. There are at most two orders of the affected pairs
and two choices of row at each step. This bounds the larger
product, hence also the desired multiplicity.

The continuous orthogonality problem now has an explicit size.
Let $A_i:W\to Q_T$ be orthonormal copy embeddings with
$W=Q_\rho\boxtimes Q_\rho$ of dimension $p^2$. On the paired
rotations $g(z)$ of §3 form
$$
 \mathcal G_{Tij}(z)=
 \frac{\sqrt{\dim Q_T}}{p^2}\,A_i^\dagger Q_T(g(z))A_j .
$$
These functions are orthonormal with the Hilbert–Schmidt inner
product integrated against $V(z)^2/Z$ from the spectral lemma.
Indeed the inner product is invariant under both block unitary
actions, and Schur orthogonality on the full group gives one
contribution $1/\dim Q_T$ for each of the $p^4$ matrix entries
before rescaling, with cross terms zero between different labels.
The normalization here is for Haar integration. Equation (2)
instead uses $\sqrt{\Delta_T}$ for the crossed change of basis.

Since $g(z)$ commutes with the same diagonal unitary in both
alphabets, an entry from $(a,b)$ to $(c,d)$ vanishes unless
the two unordered pairs agree with multiplicity. Thus the radial
matrix has $p$ scalar blocks and $\binom p2$ two-by-two blocks,
at most $2p^2-p$ entries. The next question is whether these
blocks can be expressed using a bounded number of modified Hahn
minors with a clean unitary change of copy basis. The size bounds
alone do not supply that change of basis.
