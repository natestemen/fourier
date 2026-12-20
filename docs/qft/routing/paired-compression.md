# Extracting all pair multiplicities and a spin transport for the output

The [pair-polar construction](pair-polar.md) changes two V lengths
cheaply when their type $(2^e,1^{L-2e})$ has small $e$. Here there
is **no restriction on $e$**. With $L$ slots in a pair of V runs,
set $J=L/2-e$. Keep the two lengths $k,L-k$ as controls.

* On the closed input grid the type and a complete orthonormal
  multiplicity coordinate can be extracted in $\widetilde O(K)$
  gates for a pair meeting $O(K)$ columns and $L=O(K)$.
  All pairs together at area $K^2$ cost $\widetilde O(K^2)$.
* On the output of a closed **or open** grid the analogous conversion
  reduces to an explicit orthogonal transport independent of $k$.
  It acts on the $a\le L$ singly occupied rows of the two-strip
  skew interval. Its elementary insertion changes one spin by
  exchanges with single earlier spins. The proposed sequential
  cost is $\widetilde O(K+a^2)$ per pair. The whole spin transport,
  including any high-$e$ multiplicities, is given in §3.
* Once converted, the type and multiplicity are spectators for
  changing the split to any other weight on the same spin ladder.
  The two multiplicity bases on opposite sides of the grid are
  generally **different**. The compressed grid still has to
  implement the unitary between them.
* For a **type readout or change of split** a Wigner probe in §5
  gives a faster $\widetilde O_\eta(K^{5/3+\eta})$ circuit on
  the output for every fixed $\eta>0$, using the cited $SU(2)$
  Fourier preprint and the project's skew spin simulation. It
  keeps the multiplicity in an implicit quantum encoding.

The transport gives a specific collective circuit target for the
output. A fresh scan per insertion still costs quadratic gates at
$a=\Theta(K)$. The resulting unrestricted grid estimate remains
cubic in $K$. All circuit estimates use bounded arity and suppress
logarithms of $(K+2)/\epsilon$ for clean operator error $\epsilon$.

## 1. Extracting a pair on the input

Fix all spectator rows and the multiset of column names hit by the
pair. A name can occur twice, once or not at all. Let $c$ count
doubles and let $s=L-2c$ count singletons. Keep $s$ bits indicating
membership in the first row in increasing order of singleton name.
Use the phase
$$
 (-1)^{\#\{(u,v): u\text{ in the first row},\
                 v\text{ in the second row},\ u>v\}} .
$$
The multiset and bits can be converted back to the two rows, so
nothing else is retained. In this gauge the raising from split $k$
to $k+1$ is ordinary collective spin raising on the $s$ bits.

Indeed the raising matrix is $\sqrt{(k+1)(L-k)}$ times the
[overlap of the two normalized split bases](pair-polar.md#1-overlap-on-a-fixed-group-module).
A nonzero overlap transfers one singly occurring name $v$ from
the second row to the first. In the common ordered word $v$ must
end the new first segment and begin the old second one. The remaining
two signed orders coincide up to the sign of moving $v$ through
the larger names in the first row and the smaller names in the
second. Its magnitude is $1/\sqrt{(k+1)(L-k)}$. The inversion
phase cancels this sign. This calculation permits arbitrary doubles,
including the case $s=0$.

Apply the ordinary qubit Schur transform on these bits by appending
one spin at a time. At each step the prior spin and weight are
known and the two half-spin Clebsch–Gordan coefficients are signed
square roots of rational numbers with $O(\log K)$ bits in numerator
and denominator. Choose phases for positive ladder coefficients
on each copy. The output records the successive spins and final
weight $k-L/2$, which can be cleared against the split. Thus $e=L/2-J$
is known and the earlier spins distinguish all copies at fixed
multiset. Sorting, arithmetic and synthesized rotations cost
$\widetilde O(K)$ including padding to coherent $s$. There is no
threshold testing or rare postselection. Inverting with a new
weight $l-L/2$ gives the polar change of split whenever
$|l-L/2|\le J$.

## 2. The output representation

For fixed endpoints of the skew interval use the
[transposition gauge and forced-column rule](square-batch.md#1-a-single-spin-rotation-exchanges-both-runs).
On transposing for negative strips, $f$ double rows of the original
interval are forced. The $a=L-2f$ remaining cells have distinct
integer transposed contents $x_1<\dots<x_a$. Use the corresponding
first-strip indicators $z_i$. The phase is the parity of cross-strip
inversions in original increasing content order, breaking ties by row.
Legal strings are prefixes of ones on each consecutive content chain.

For $s_i=1-2z_i$ the raising operator $E$ has single-bit terms
$E_i$ sending zero to one with coefficient
$$
       h_i(z)=\prod_{j\ne i}\sqrt{1-s_j/(x_i-x_j)} .
$$
Write $F_i=E_i^\dagger$ and $F=\sum F_i$. Extend these operations
to all bit strings. The legal subspace reduces both operators
since a forbidden flip has coefficient zero. The goal is a
weight-preserving unitary $U_x$ satisfying
$$
                E=U_x\Big(\sum_i |1\rangle\langle0|_i\Big)U_x^\dagger .
                                                               \tag{1}
$$
Then $U_x^\dagger$ followed by the same qubit Schur transform
as above extracts $J$ and the multiplicity. For a nontrivial
prefix constraint the multiplicity lives in a known **subspace**
of the full spin paths. We allow this redundant encoding. The
legal projector commutes with the three spin operators, so on
each spin sector it cuts only the multiplicity. The allowed
multiplicity subspace is identical at every weight in that sector.
In particular changing the weight and reversing the conversion
has no leakage to illegal chains. This recovers the split polar
map by positivity of the ladder in (1).

## 3. One extra site by triangular intertwining

Take an existing list $x$ of $b$ sites and append $y>x_b+1$.
Write $d_i=y-x_i$, and define diagonal operators on old bits by
$$
       A(z)=\prod_{z_i=1}\sqrt{1+1/d_i},\qquad
       B(z)=\prod_{z_i=1}\sqrt{1-1/d_i},\qquad
       \beta=\prod_i\sqrt{1-1/d_i}.
$$
Set $D=\sum_i F_i/d_i$ and $C=\beta A B^{-1}$. The new raising
operator in last-bit order zero, one is
$$
     E_y=\begin{pmatrix} A E A^{-1}&0\\ C&B E B^{-1}\end{pmatrix}.
$$
Let $E_\infty$ be its limit, ordinary addition of one spin.
An invertible **simultaneous** intertwiner of raising and lowering is
$$
 M_y=\begin{pmatrix}\beta A&0\\-BD&B\end{pmatrix},\qquad
 E_y M_y=M_y E_\infty,\qquad E_y^\dagger M_y=M_y E_\infty^\dagger .
                                                               \tag{2}
$$
Both parts matter when using the orthogonal transport below.

To verify (2), first note the identities
$$
               [E,D]=C^2-I,\qquad [F,D]=D^2 .
$$
For $i\ne j$, raising $i$ commutes with lowering $j$ since the
two varying factors have product $\sqrt{1-1/(x_i-x_j)^2}$ in
both orders. The equal-index commutators sum to
$-\sum_i s_i h_i^2/d_i$. These are the partial fractions of
$\prod_i(1-s_i/(y-x_i))-1$. For two distinct lowerings the two
orders have factors $1\mp1/(x_i-x_j)$ times the common spectator
product. Use $1/d_j-1/d_i=(x_j-x_i)/(d_i d_j)$ to get the second
identity. Finally $A^{-2} F A^2=F+D$ and $B^{-2}F B^2=F-D$.
Substituting these four identities proves both block equations.

Do not implement $M_y$ by postselection. Put
$L_y=(\partial_y M_y) M_y^{-1}$ and $G_y=(L_y-L_y^\dagger)/2$.
Differentiating (2) gives $\partial_y E_y=[G_y,E_y]$ and the same
for lowering. The diagonal blocks of $L_y$ are real diagonal.
The lower off-diagonal block is $-B(\partial_y D)A^{-1}/\beta$.
Consequently $G_y$ moves an occupied old site $i$ to an empty
last site with real coefficient
$$
 g_i(y,z)=
 \frac{h_i(z)}
 {2 d_i\sqrt{d_i^2-1}\ \prod_{j\ne i}\sqrt{1-s_j/d_j}},
                                                               \tag{3}
$$
and the reverse move has the negative coefficient. Here $h_i$
uses just the old list. The value is independent of bit $i$ and
of the last bit. Solve $\partial_y V_y=G_y V_y$ from identity at
$+\infty$ **downwards** to the desired $y$. This unitary
intertwines both operators by uniqueness of the differential
equation. It preserves Hamming weight. The endpoint $y=x_b+1$
is allowed by continuity as shown below. Starting at one qubit,
apply each $V_{x_{b+1}}$ after the previous transport to give (1)
on the entire space. The construction fixes a multiplicity gauge
without diagonalizing any large matrix.

## 4. Normalization for one insertion

Here are details of a direct gate bound and where fresh scans
remain. Put $u=y-x_b$. For $u\ge2$,
$$
          \sum_i g_i(y,z)
       \le C_0\log(2b+2)\min(1/u,b/u^2).                       \tag{4}
$$
For $1<u<2$ the sum is at most
$C_0\log(2b+2)/\sqrt{u-1}$. Both bounds hold on every string.

To see this, group indices with $D_0\le d_i<2D_0$ for dyadic
$D_0\ge2$. In the numerator and denominator of (3) the products
from $d_j>4D_0$ have ratio $O(1)$, since the absolute log
differences sum to $O(\sum_{d_j>4D_0}D_0/d_j^2)=O(1)$.
The near sites have cardinality $m\le\min(b,4D_0+1)$. On their
sublist the sum of the numerator products is
$O(m\log(2m+2))$ by the [absolute spin estimate](skew-uniform.md#1-the-generator-and-an-absolute-bound-on-every-string).
For the denominator product on the near sublist, replace every
factor by $\sqrt{1-1/d_j}$ and insert the missing index $i$.
Since $d_j$ start at $u$ and are separated by at least one, this
gives a lower bound $\sqrt{(u-1)/(u+m-1)}$. Each shell therefore
contributes at most
$$
        O\left(\frac{m\log(2b+2)}{D_0^2}
                \sqrt{\frac{u+m-1}{u-1}}\right).
$$
Summing from $D_0\ge u/2$ gives (4) and the corresponding bound
near $u=1$. When $1<u<2$ the sole remaining index $i=b$ has the
same near-endpoint bound since its denominator omits this site
and the far products still have bounded ratio.

Cut off infinity at a power of two larger than both the coordinate
span plus two and $C b\log(2b+2)/\eta$ for desired error $\eta$.
The neglected unitary error is $O(\eta)$ by (4) and the row and
column sum bound. On dyadic panels of $u\ge2$ rescale time to
unit length, giving polylogarithmic row sums. For $1\le u\le2$
use $u=1+t^2$. The factor $2t$ cancels the only possible
singularity, either from $\sqrt{d_b^2-1}$ or from
$\sqrt{1-1/d_b}$. Use the cancelled formulas at zero. All
rescaled first derivatives are polynomially bounded in the
coordinate cap and $1/\eta$, since the remaining positive factors
have inverse polynomial lower bounds by the same products.
Clip panels to the actual endpoint and bypass empty panels.

Each normalized generator has a block encoding by the
[incoming and outgoing proposals](skew-uniform.md#1-the-generator-and-an-absolute-bound-on-every-string)
using absolute exchange weights divided by the row-sum cap,
with the swap direction giving the sign. A fresh scan computes
all $h_i$ by the dyadic log-potential method of
[the spin circuit](square-batch.md#2-a-bound-on-interacting-pauli-terms),
flagging zero factors exactly. The $y$ products are one log sum
and omitted-factor corrections, with the cancellation just
described on the first panel. This costs $\widetilde O(b)$
gates and qubits per call. Absolute errors inverse polynomial
in the coordinate cap and $1/\eta$ suffice for the proposals,
including square-root errors. Use the
[truncated Dyson implementation](square-batch.md#3-correcting-each-product-step-at-logarithmic-precision-cost)
with polynomial mesh and logarithmic order, including synthesis
and amplification. The polylogarithmic panel count and normalized
times give $\widetilde O(b)$ gates for this insertion. Reuse
the workspace between insertions and allocate error by a hybrid
on ideal prefixes. The sum is $\widetilde O(a^2)$.

This places all the nontrivial output work into one ordered
product of star exchanges (3). A polylogarithmic call count per
inserted spin alone does not remove the repeated scans. Moreover
recovering a common type label on both sides does not detach the
input multiset and its earlier spins from the grid. Those degrees
of freedom still participate in the change of multiplicity basis.
The [small checks](../../../tests/test_paired_compression.py)
test the input gauge, both identities in (2), the differential
generator and its integrated action against physical split
overlaps including unit content gaps. They do not compile the
discretized time evolution.

## 5. Reading the type without choosing a basis of copies

There is a shortcut when one only needs to read $e$, act on
the spin weight, or retain a common encoding of its multiplicity.
Let $m=k-L/2=|z|-a/2$ and use the spin-$J$ matrices in the
positive ladder convention. For a copy $\gamma$ act by the skew
spin representation $R(g)$ under control of a Haar sample and
Fourier transform that sample. In the continuum this is the map
$$
 |J,m,\gamma\rangle\longmapsto
 \frac{1}{\sqrt{2J+1}}
 \sum_{r=-J}^J |2J,2r,2m\rangle\,|J,r,\gamma\rangle.            \tag{5}
$$
Indeed $R(g)$ gives the coefficient $D^J_{rm}(g)$ and the normalized
Fourier functions are $\sqrt{2J+1}\,D^J_{rm}$ in
[Prakash et al., §2.1](https://arxiv.org/html/2612.17727v1#S2.SS1).
This follows from (1) without implementing $U_x$. The positive
ladder fixes the relative phases as $m$ varies, independently of
the choice of basis of copies. The label $m$ separates exactly.
Use $2J$ to compute $e=L/2-J$, then reverse (5) to retain just
the type flag. Alternatively replace $2m$ by $2l-L$ for an allowed
split $l$, then reverse. Use a controlled weight permutation such
as swapping the two labels, using the original split and desired
split as controls. On incompatible types bypass the move. Each
copy receives the positive polar change of weight. No inverse spin
overlap is paid, including for $J=0$.

**Controlled action.** In the ordered basis of up then down,
write $g$ with top row $(u,v)$, bottom row
$(-\bar v,\bar u)$. Set $u=e^{i\alpha}\cos\theta$,
$v=e^{i\beta}\sin\theta$, $0\le\theta\le\pi/2$. With
$Z(t)=\operatorname{diag}(e^{it},e^{-it})$ and
$X=\exp(i\pi\sigma_x/4)$, use the exact matrix identity
$$
 g=Z((\alpha+\beta)/2)\, X Z(\theta)X^\dagger\,
   Z((\alpha-\beta)/2).
$$
Implement each $Z(t)$ by the diagonal phase
$\exp(it(2|z|-a))$. The forced pairs have zero weight and
transform by the determinant, which equals one. Use
$\exp(i\pi(E+F)/4)$ for $X$, with **no** scalar from the
stable-exchange permutation. The fixed-time simulation in
[skew spin §§1–6](skew-uniform.md#1-the-generator-and-an-absolute-bound-on-every-string)
has cost $\widetilde O_\eta(K^{5/3+\eta})$ using the same
step schedule as for time $\pi/2$ with halved steps. The only
continuously variable operations are the diagonal phases. Apply
the §2 parity conversion once at entry and undo it after reversing
(5) on the final split. This retains the $SU(2)$ sign on half
integer spins.

**Preparing and erasing the sample.** Use [Theorem 6.1(ii)](https://arxiv.org/html/2612.17727v1#S6.SS1)
of the preprint with one public degree cutoff $D\ge a$, even
for a superposition of $a$. Run its inverse on the zero-spin
coefficient, apply the controlled action, then run it forward.
The [stereographic grid of §5.3](https://arxiv.org/html/2612.17727v1#S5.SS3)
has polylogarithmic address length. Compute the point $Q(x)$
of their equation (2.1) by the inverse stereographic formula and
the displayed Euler angles by elementary reversible arithmetic.
If an entry is below threshold its argument may be set to zero,
with matrix error at most twice that threshold. Choose the
threshold and angle errors $O(\delta/(D+1))$ for spin-action
error $O(\delta)$ by telescoping on the tensor powers.

The paper's Fourier circuit uses **polar** grid encodings. Let $S$
be raw weighted sampling and $P$ the polar encoding. On the chosen
degree space $\|S-P\|\le\delta$ by [Lemma 5.2 and the grid
estimates](https://arxiv.org/html/2612.17727v1#S5.SS1), taking
sufficiently small internal error. Raw sampling of the constant
function times the controlled action is exactly raw sampling of
the desired vector of matrix coefficients. That vector has
normalized $L^2$ norm and bandwidth at most $D$, including an
arbitrary reference. Replacing $P$ by $S$ before the action and
back afterwards thus costs at most $2\delta$. Add the forward,
inverse and action errors by a hybrid on ideal images. This
avoids any assumed circuit for an arbitrary continuous input.
The finite checks integrate (5) by Gauss–Legendre quadrature
after both azimuthal Fourier indices are fixed, and compare the
resulting changes of weight against the direct polar factors.

For $O(K)$ pairs this gives a proposed
$\widetilde O_\eta(K^{8/3+\eta})$ bound for these readouts or
split changes across the entire output. It does not implement
the remaining transformation of the multiplicities between the
two sides of the grid.
