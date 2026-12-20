# A clean joint row circuit by inverting the raises together

Let $p\le q$, $m=pq$ and use the explicit tensor of $m$ sites
with colors in $[p]$ and a spin as in the [higher-row carry](higher-carry.md).
A dummy spin axis is allowed when $m$ is odd. On the full
$GL_p$ determinant sector of width $q$, the normalized product
of **all** positive odd roots in lexicographic application order
and its adjoint on the image admit clean bounded-arity circuits of
gate count
$$
                \boxed{\widetilde O(m p^3)}.
$$
A single row with $d$ source colors costs
$\widetilde O(m d^2)$. The tilde includes powers of
$\log((m+2)/\epsilon)$ for operator error $\epsilon$. Workspace
$\widetilde O(m)$ suffices. The estimates allow unrestricted
multiplicity, spin and reference states. They are upper bounds
for a construction, without attempts to optimize constants.

The circuit realizes the exact phase of the
[ordered product](triangular-gauge.md#5-the-exact-normalization-of-every-partial-product).
A step uses all earlier colors of that row together with its
new color. In addition to the row's odd operators it uses **even
raises into the first color**, outside the
[collective walk algebra](row-walk.md). This bypasses the
[two-color loss](pair-filter.md). The inverse identifies the
kernel of a matrix between
the last two levels of a first-color count. One reflection about
this kernel does the transfer, without testing the prepared prefix
or applying the rectangular converter recursively.
The [multicolor loss formula](row-incidence.md) explains why the
active set includes every earlier color when the other operations
are restricted to this color algebra.

This removes the exponential height factor for the **explicit
raising product**. The input is a colored determinant tensor
and the output a colored highest vector. The [compact carry](shifted-readout.md)
uses this circuit a constant number of times and gives a separate
polynomial-height bound for the tableau conversion.
At $p=\Theta(\sqrt m)$ even
the displayed product bound itself is superlinear.
The [spectral measure of the actual input](row-gap.md) shows that
at high precision the filter needs order $h$ walk queries up to
logarithms at step $h$. Cutting the cost further may require
changing the block or the operations between queries.

## 1. The domain of a single step

In row $a$ (one-based) set $w=q-a+1$. Previous rows leave the
remaining colors in the ordinary determinant of width $w$ by the
[cut argument](triangular-gauge.md#2-the-cut-argument).
For the $h$-th step of this row, rename the active colors
$a,a+1,\ldots,a+h$ as $0,1,\ldots,h$. Thus $1\le h\le p-a$
and $w\ge h+1$. Split by the **positions** of these colors, leaving
all other factors alone. Their number is $(h+1)w$, and at the start
of this row they are a determinant of width $w$. Indeed the
$GL_{h+1}$ restriction has that character and acts inside each set
of positions. The first $h-1$ operations do not change these sets.
All arguments apply in their coherent direct sum. One may order
the active axes first by a controlled Clifford permutation with
spares, using the inverse ordering on return.

On this subalphabet write $b=w+h$, $s=b-1$, and
$$
 \beta=(b,b-2,\ldots,b-2h),\qquad \theta=(b-2,\ldots,b-2h).
$$
Work in the entire shifted $\beta$ sector of the colored tensor.
This promise follows from the
[rectangular identity and highest frames](higher-carry.md#4-carry-columns-and-the-terminal-unitary)
before this row. It is preserved by all $E_{ij},Q_{ij}$ since they
commute with the squared shifted JM elements. For odd active size
keep all the remaining spin axes as spectators, exactly as in the
[partial product proof](triangular-gauge.md#5-the-exact-normalization-of-every-partial-product).
In particular there is no step that tests $\beta$ physically.

Let $\mathcal T$ be count $b$ of color zero inside this sector and
$\mathcal S$ count $s$. No larger count than $b$ is possible by
the lowering description of the highest frames. On $\mathcal T$ the
remaining colors carry only the shifted shape $\theta$.
Indeed a vector highest for those colors is automatically highest
for the full alphabet since raises into zero vanish. Conversely the
top is spanned by lowerings internal to the remaining colors from
full highest vectors. Projecting onto fixed positions of color
zero commutes with all residual operators, so the same residual
shape statement holds at fixed positions. These arguments use the reducing decomposition
into path spaces from [§2 of the carry](higher-carry.md#2-highest-frames-with-a-fixed-spin-gauge).

Write $\mathcal W\subseteq\mathcal T$ for the ordinary determinant
of width $w-1$ on colors $1,\ldots,h$. This is **exactly** the
image of the complete normalized row on the original active
determinant. Inclusion follows from the counts and residual
determinant character. For the reverse dimension inequality apply
the remaining triangular product on colors $1,\ldots,h$.
It is injective on that determinant, preserves the sector and
ends at weight $\beta$, hence in the full highest space. This space
has the original active determinant dimension by the rectangular
bijection. This proves equality without any identification of its
individual copies.

## 2. The joint raising map

Stack $2h$ operators in a column from $\mathcal S$ to
$\mathbb C^{2h}\otimes\mathcal T$, first even, then odd,
$$
 R_0=\binom{(E_{0j})_j}{(Q_{0j})_j},\qquad
 R=\binom{(E_{0j}/\sqrt h)_j}{(Q_{0j}/\sqrt s)_j},\quad
 1\le j\le h.
$$
Let $J$ insert a vector of $\mathcal T$ at the last odd coordinate.
For $v$ the normalized prefix through $h-1$ and $u=Q_{0h}v/\sqrt s$
the next normalized prefix,
$$
                              Rv=Ju.                          \tag{1}
$$
All $E_{0j}$ kill the initial determinant and commute with earlier
$Q_{0i}$. All earlier $Q_{0j}$ anticommute with the others and square
to zero. The remaining component gives (1), including sign. The
norm is the [exact prefix norm](triangular-gauge.md#5-the-exact-normalization-of-every-partial-product).

$R_0$ is injective. A nonzero joint kernel at count $s$ would be
stable under the remaining color operators by the
[supercommutators](higher-carry.md#1-a-colored-tensor-used-only-to-derive-local-gates).
A maximal weight there would be full highest below count $b$.
We next prove surjectivity and the quantitative bound
$$
               \|R\|=O(1),\qquad \|R^{-1}\|=O(\sqrt h).      \tag{2}
$$
Thus we can obtain $v$ from $u$ without knowing how to prepare $v$.

## 3. A shifted JM square gives the gap

On the $h$ components in the target put
$A_{ij}=E_{ji}$, $B_{ij}=Q_{ji}$, $D=I_h\otimes Q_{00}$.
These matrices are Hermitian. $D^2=bI$, $[D,A]=0$ and
$\{D,B\}=0$. Directly commuting the raises past their adjoints,
which lower a top vector, gives
$$
 R_0 R_0^\dagger=bI-X,\qquad
 X=\begin{pmatrix}A&B-D\\ B-D&-A\end{pmatrix}.
$$
For example $E_{0i}Q_{j0}$ reduces to
$\delta_{ij}Q_{00}-Q_{ji}$ since $E_{0i}$ kills the top. The
odd-odd entry uses the anticommutator and gives $b\delta_{ij}+E_{ji}$.

Write $\sigma_x,\sigma_z$ for Pauli matrices on the even/odd
index. Then
$$
 X^2=bI+(\sigma_z\otimes A+\sigma_x\otimes B)^2.              \tag{3}
$$
Interpret the $h$-component index as an appended color among the
remaining $h$ colors. At fixed positions of those colors, $A$ is
the sum of exchanges of this new color with an old one, and $B$
weights each by its old Majorana. Use $-\sigma_x\otimes\gamma_j$
for the old spin axes and $\sigma_z\otimes I$ for the new one.
The operator in parentheses in (3) is precisely $\sqrt2$ times the
last shifted JM operator on these sites. Old squared JM operators
are unchanged. On the old top the old shape is $\theta$, so
the new content is one of $b-2,b-4,\ldots,b-2h$. This use of
branching involves no new color outside the $h$-letter alphabet.
It follows that
$$
 X^2\preceq (b+(b-2)(b-1))I,
 \qquad
 R_0 R_0^\dagger\succeq
   (b-\sqrt{(b-1)^2+1})I\succeq I/2.                         \tag{4}
$$
This proves surjectivity. It also explains why a height-uniform
gap is possible despite the total number of sites.

### Rescaling independently of the width

All ordinary $GL_h$ types of the residual $\theta$ sector have
parts between $w-h$ and $b-2$. Indeed every weight is obtained
from $\theta$ by lowerings, and permutation of the colors preserves
the sector. Bound its largest component by the first part and
its smallest by the last using the corresponding partial sums.
The ordinary JM content of the appended color therefore lies
between $w-2h+1$ and $b-2$. In particular
$$
 (b-A)/h\preceq3I,\qquad
            I/2\preceq (b+A)/s\preceq 2I .
$$
The last upper bound uses $b+(b-2)=2s$. These are the diagonal
blocks of $G=RR^\dagger$. Positivity gives $\|G\|\le5$ and
off-diagonal norm at most $\sqrt6$. In the quadratic form on
$(y,z)$, (4) bounds the form below by $\|y\|^2/(2h)$.
Completing the square in $z$ bounds it below by
$\|z+Ky\|^2/2$, where $\|K\|\le2\sqrt6$. Combining as
$\|z\|^2\le2\|z+Ky\|^2+48\|y\|^2$ gives, conservatively,
$$
                        G\succeq I/(104h).                    \tag{5}
$$
This proves (2). In contrast, the unscaled column has norm
of order $\sqrt w$.

## 4. Average the output address and reflect about a graph

For $u\in\mathcal T$ let $J_j u$ insert it at odd coordinate $j$,
and set $M_j=R^{-1}J_j$. From (1) and §1 the restriction of $M_h$
to $\mathcal W$ is an isometry onto the prefix space, with the
specific desired phase. We need its adjoint on that image. A
left inverse on just those columns would not suffice, because
$M_h^\dagger$ could leak to $\mathcal W^\perp$.

Use an extra $h$-state address and the isometry
$$
 J_*u=h^{-1/2}\sum_{j=1}^h J_j u\otimes|j\rangle,\qquad
 M=(R^{-1}\otimes I)J_* .
$$
For $g\in U(h)$ acting on colors $1,\ldots,h$, denote its tensor
action by $V(g)$. The column $R$ intertwines $V$ with the product
of $V$ and the defining action on its $j$ index, by the matrix-unit
rule. In particular
$$
                   V(g) M_j=\sum_k g_{kj} M_k V(g).
$$
Thus $M$ intertwines $V$ with $V\otimes\bar g$, so $M^\dagger M$
commutes with $V(g)$ and preserves the entire determinant subspace
$\mathcal W$ of $\mathcal T$. On that subspace every $M_j$ is
isometric by permuting $j$ with $h$. Consequently
$M^\dagger M u=u$ for $u\in\mathcal W$, now as an equality in the
full top. The address is crucial for this conclusion.

Moreover $Mu$ is easy to obtain from the current prefix $v=M_h u$.
Prepare a uniform $j$ and apply to $v$ the residual color
transposition $g_j=(j\ h)$ (identity at $j=h$) and the compensating
phase $\det(g_j)^{w-1}$. Indeed $V(g_j)u=\det(g_j)^{w-1}u$.
This is a controlled renaming of explicit colors with a known sign,
costing $\widetilde O(m)$.

Consider the block row
$$
 L=\begin{bmatrix} R\otimes I&-J_*\end{bmatrix}
 : (\mathcal S\otimes\mathbb C^h)\oplus\mathcal T
 \longrightarrow \mathbb C^{2h}\otimes\mathcal T\otimes\mathbb C^h.
$$
Its kernel is the graph $\{(My,y):y\in\mathcal T\}$. For
$u\in\mathcal W$, $(Mu,u)$ lies in this graph and $(Mu,-u)$
is orthogonal to it by $M^\dagger Mu=u$. Hence
$$
       \boxed{\displaystyle
       (2\Pi_{\ker L}-I)(Mu,0)=(0,u).}                        \tag{6}
$$
The left slot includes the address. The right slot has the address
blank. Only a public direct-sum tag remains to be reset. This gives
the clean forward step and its inverse without a test for
$\mathcal W$, a determinant sampler, or amplification of a small
inverse amplitude. The gap follows directly from (5),
$$
              LL^\dagger=G\otimes I+J_*J_*^\dagger
                             \succeq I/(104h).                 \tag{7}
$$

## 5. Implementing the blocks in the color tensor

### A column query in quasilinear area

Prepare the uniform address on the $2h$ components and retain that
address as the output of the column. Implement each component
of $R$ divided by $\sqrt3$ as a contraction with a common good
flag. This realizes $R/\sqrt{6h}$. Project onto the source and
target counts at the respective boundaries.

For the even component, group the sites of colors $0,j$ stably
by a reversible sort and run the ordinary binary Schur transform
there. On a string of length $l$ this is the successive spin
addition with one spin-$1/2$ at a time. Each step uses only the
current spin and magnetic number, and the binary square-root
Clebsch–Gordan rotation, costing polylogarithmically many gates.
A public size-$m$ scan handles variable lengths. In these
coordinates $E_{0j}$ raises the magnetic number $z$ by one with
coefficient $\sqrt{(l'-z)(l'+z+1)}$ at spin $l'$. Rotate a flag
by this coefficient divided by $\sqrt{3h}$, capped at one, and
perform the partial shift on success. It can be completed with
a cyclic shift since the endpoint coefficient is zero. Reverse
the Schur change and grouping. On the promise no capping occurs,
since $E_{0j}E_{j0}=b-E_{jj}$ on the top and $E_{jj}\ge w-h$.
Equivalently the block in the full tensor is the singular-value
clipping of this raising map. This explains why the extension
and its adjoint still preserve the shifted sector. The binary
chain must use the ordinary ladder convention for the magnetic
index, which is fixed by the elementary spin-addition rule.

For the odd component use the [two-color Majorana block](triangular-gauge.md#what-is-still-missing-in-the-circuit)
with a flag factor $\min(1,\sqrt{n_{0j}/(3s)})$, where $n_{0j}$
is the count of the two active colors. It gives
$Q_{0j}/\sqrt{3s}$ on the required inputs since $n_{0j}\le s+b$.
The two-color total commutes with this operator and the JM squares.
Zero-size branches are assigned zero block. Relative address
phases are fixed by using the ordinary positive ladder coefficient
and the literal signed Majorana sum, never a projective replacement
of either. The selected pair can be identified by comparing every
color with the address. The pair mask is unchanged by both maps.
One column call costs $\widetilde O(m)$ gates and workspace.

### Encoding the graph and detecting its kernel

Write $\alpha=\sqrt{6h}$. Using the direct-sum tag, apply
the column block or the negative isometry $J_*$, then project
the tag onto $(\alpha|0\rangle+|1\rangle)/\sqrt{\alpha^2+1}$.
This gives the block $L/\sqrt{\alpha^2+1}$. The right input slot
uses a blank address and $J_*$ makes a correlated uniform pair,
one odd coordinate and one address. The auxiliary registers are
chosen so that both branches share the same good output space.
Implement the domain and codomain count tests and all blank tests
by reversible scans. These subspaces exist on the full tensor.
All ideal block maps and their adjoints commute with the shifted
shape tests, including on the clipped blocks. Thus (7) is needed
only on the promised reducing sector, even if a block-encoding
unitary itself goes outside that sector.

For completeness let $U$ be this unitary, $P$ its good input
projector, $Q=U^\dagger P_{\rm out} U$ the pulled-back success
projector. On clean right singular vectors with nonzero singular
value $x$ of the encoded block the two-reflection walk
$$
                   (I-2Q)(2P-I)
$$
has eigenphases $\pm2\arcsin x$. Indeed the $P$-line and the
$Q$-line in each singular plane have overlap $x$, and the endpoint
$x=1$ has phase $\pi$. A clean kernel vector has phase zero.
For nonzero $x$ in our sector,
$x\ge\delta=1/\sqrt{104h(6h+1)}$.

Apply a uniform superposition of the first $N$ powers of the walk
and unprepare the time register, where $N$ is a power of two between
$4/\delta$ and $8/\delta$. On either nonzero eigenphase the
zero-register amplitude is at most $1/(Nx)\le1/4$ by the geometric
sum. Repeat with $O(\log(1/\eta))$ fresh time registers, give
sign $+1$ to an all-zero result and $-1$ otherwise, then undo.
This gives precisely the desired sign on the kernel. On nonzero
phases the vector error relative to sign $-1$ is at most twice
the joint zero-register amplitude. Orthogonality extends the
error $\eta$ to any input on the promised clean subspace. Binary
controlled powers use $O(N)$ walk steps per register, including
the controls, with no phase estimation to inverse-$\eta$ accuracy.

## 6. Total cost and checks

The single reflection needs $\widetilde O(h)$ uses of the
quasilinear-area block. Summing over the steps gives
$$
 \widetilde O\left(m\sum_{a=1}^{p-1}\sum_{h=1}^{p-a}h\right)
   =\widetilde O(m p^3).
$$
This includes the controlled relabelings, scans, block inverses
and all unpreparations. Allocate $O(\epsilon/p^2)$ output error
per step. Counts have $O(\log m)$ bits. Binary spin rotations,
flag amplitudes, signed Majorana rotations and uniform address
preparations use elementary square roots and angles at
$O(\log((m+2)/\epsilon))$ bits with guard bits. For example use
bisection for square roots, and inverse trigonometric rotations
with squared absolute tolerance on the amplitude near endpoints.
The comparisons for clipping use exact integer squares and
products. Divide each step's remaining error among its elementary
gates, reverse the arithmetic and telescope by a unitary hybrid.
All loops have public lengths and all work except the logarithmic
number of time registers is reused. This gives the stated clean
error and workspace also for the reverse on its ideal image.
The product has quasilinear cost for polylogarithmic height.

The [sparse checks](../../../tests/test_row_inverse.py) compare
the Gram action against actual lowerings and raises, verify the
shifted spectral polynomial and recover the prefix on different
determinants entangled with spin and reference. The
[circuit checks](../../../tests/test_row_circuit.py) test the
scaled gap, address averaging, graph reflection, its absolute
phase and the finite walk filter. These are finite checks of the
construction.
