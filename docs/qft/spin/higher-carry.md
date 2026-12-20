# A bounded carry at every fixed height

The [two-row converter](two-row-converter.md) generalizes to any
fixed number $p$ of rows. Let $m$ be even, $q\ge p$ and $m=pq$.
For $R=(q^p)$, $\beta=(q+p-1,q+p-3,\ldots,q-p+1)$, the full
[rectangular basis change](mixed-spin.md#1-the-two-maps)
$$
 B_R:[R]\otimes\overline A_m\longrightarrow V_\beta
$$
and its inverse cost $m\,\mathrm{poly}_p(\log(m/\epsilon))$ gates
to operator error $\epsilon$. At even $p$ this supplies the missing
basis change for the [fixed-height physical swap](swap-gauge.md).
The [dense compilation](carry-cost.md) refines the gate cost to
$m\,2^{O(p^2)}\operatorname{polylog}((m+2)/\epsilon)$.
The [compact implementation](shifted-readout.md) of the same
frame gives $m\,\operatorname{poly}(p,\log((m+2)/\epsilon))$
gates, quasilinear for polylogarithmic height.
The [triangular gauge argument](triangular-gauge.md) uses the
specific phases below to decode the physical axes without calibration.

The algorithm converts arbitrary intermediate ordinary shapes. Beyond
the shifted path and the full spin, it uses at most $\binom p2$ carry
bits and row counts. Intermediate legal states can occupy a proper
subspace of the carry times spin. At the rectangle the carry is fixed
and every spin state is legal. The procedure below uses dense matrices
whose order depends strongly on $p$. The dense bound allows
$p=O(\sqrt{\log\log(m+4)})$ at quasilinear cost. The balanced case
and the staircase converter remain open.

## 1. A colored tensor used only to derive local gates

Use the [difference lift](mixed-spin.md#4-a-quasilinear-circuit-for-any-disjoint-matching)
$v_i=(\gamma_{i+1}-\gamma_i)/\sqrt2$ and the full $m$-axis irreducible
Clifford spin $D$, even on odd prefixes. Introduce the auxiliary space
$$
 H_k=(\mathbb C^p)^{\otimes k}\otimes D,
 \qquad t_i=v_i S_{i,i+1},
$$
where $S_{ij}$ exchanges two colors. This exponentially large tensor
will **never** be built by the circuit. Use the even and odd operators
$$
 E_{ab}=\sum_{j\le k}e_{ab}(j),\qquad
 Q_{ab}=\sum_{j\le k}\gamma_j e_{ab}(j)
$$
for matrix units $e_{ab}$. The $E$ commute and the $Q$ anticommute
with every $t_i$ on the prefix. Direct multiplication gives
$$
 [E_{ab},F_{cd}]=\delta_{bc}F_{ad}-\delta_{ad}F_{cb}
 \quad(F=E,Q),\qquad
 \{Q_{ab},Q_{cd}\}=\delta_{bc}E_{ad}+\delta_{ad}E_{cb}.
 \tag{1}
$$
Adjoints exchange indices. Call a vector at weight $\sigma$
(the eigenvalues of $E_{aa}$) **highest** if killed by $E_{ab},Q_{ab}$
for $a<b$, and **ordinary highest** if only the $E$ conditions are
imposed.

The ordinary highest space of weight $\lambda$ is the Young carrier
$[\lambda]\otimes D$ by ordinary Schur–Weyl duality. Its basis can be
built by projecting an old ordinary highest vector tensored with color
$j$ onto the new ordinary highest space of weight $\lambda+e_j$,
then normalizing by a positive scalar. Here and below $e_j$ denotes a
weight vector when no matrix indices are present. To see the sign
convention, the largest possible last color of an ordinary highest
extension in a given old irreducible is $j$. Indeed its last nonzero
component is old highest by the raising equations. Projection onto
that component determines the extension, and the one-box rule gives
existence. Its normalization is independent of the copy by acting
within a single old irreducible. The resulting color word for a
tableau is triangular in last-letter-first order, with positive
leading coefficient. For two legal box orders the larger word is
absent from the smaller column. Swapping letters of the smaller
column gives a positive coefficient there, so the Young off-diagonal
has the usual positive sign.

We will use the same construction with both sets of raising operators.
A highest weight is a strict partition with trailing zeros allowed.
It is dominant by the ordinary raising rule. If neighboring entries
$a,b=a+1$ were equal and positive, the norm identity for
$E_{ba}$ would force $E_{ba}$ to annihilate the highest vector.
Commuting with $Q_{ab}$ then forces $Q_{aa}-Q_{bb}$ to annihilate it,
impossible since its square is $E_{aa}+E_{bb}$.

## 2. Highest frames with a fixed spin gauge

In $H_k$ the shifted JM elements are
$$
 L_n=\frac{1}{\sqrt2}\sum_{j<n}(\gamma_n-\gamma_j) S_{jn}.
$$
This follows from $L_1=0$, $L_{i+1}=t_i-t_iL_it_i$.
The $L_n$ commute with $E$ and anticommute with $Q$. They anticommute
with $t_i$ for $i\notin\{n-1,n\}$, directly by exchanging the summands
or by disjoint support. In particular $L_n$ anticommutes with earlier
$L_j$ by the recurrence. Their squares commute.

Inductively split $H_k$ by shifted paths $T$ of shapes $\sigma$ with
at most $p$ rows. On each present path the whole highest space is
one isometric frame $V_T:D\to H_k$ of weight $\sigma$. For row $a$
let $d_a$ be the label of its first box, and put $q_x=x(x+1)/2$.
The frame satisfies
$$
 Q_{aa} V_T=V_T\sqrt{\sigma_a}\gamma_{d_a},\quad
 L_j V_T=V_T\sqrt{q_{c_j}}\gamma_j,\quad
 \gamma_l V_T=V_T\gamma_l\quad(l>k),                         \tag{2}
$$
omitting axes with zero coefficient. Here $c_j$ is the shifted
content at $j$. The whole path space is spanned by applying lowerings
$E_{ba},Q_{ba}$, $a<b$, to the frame. Different paths have different
joint eigenvalues of $L_j^2$, since at each step the possible new
contents are distinct. Start at the empty path with $V_\varnothing=I$.

To prove the induction, keep a fixed old path and append one color
at $n=k+1$. An extended highest vector $w=\sum_a w_a\otimes|a\rangle$
satisfies, for old operators and $i<j$,
$$
 E_{ij}w_a=-\delta_{ia} w_j,\qquad
 Q_{ij}w_a=-\delta_{ia}\gamma_n w_j.                          \tag{3}
$$
Its largest nonzero component $w_t$ is old highest. Thus the weight
is $\nu=\sigma+e_t$, and evaluation $A:w\mapsto V_T^\dagger w_t$
is injective on this highest space. In computing $L_n w$ at color $t$
one gets
$$
 \sqrt2 (L_n w)_t=\sum_a(\gamma_n E_{at}-Q_{at})w_a
                 =(x\gamma_n-Q_{tt})w_t,\qquad x=\sigma_t,    \tag{4}
$$
since every $a<t$ term cancels by (3).

The extended highest space is invariant under the old $L_j$,
the new $L_n$, the new diagonal $Q_{aa}$ by (1), and all future axes.
All these operators are Hermitian. Under $A$ their images are the old
nondiagonal and future axes, the unchanged old diagonal axes outside
row $t$, and for $x>0$ the normalized pair
$$
 \frac{\sqrt x X+Z}{\sqrt{x+1}},\qquad
 \frac{\sqrt x Z-X}{\sqrt{x+1}},\qquad
 X=\gamma_{d_t},\quad Z=\gamma_n .
$$
The first is the new Cartan axis and the second is $L_n/\sqrt{q_x}$.
At $x=0$ the new Cartan axis is $Z$ and $L_n=0$. They therefore
generate the full Clifford matrix algebra on $D$. Consequently
$AA^\dagger$ is scalar, and if nonzero then $A$ is a positive scalar
times a unitary. Let $P_\nu$ project to this new highest space within
the old path times the new color. Set
$$
 R_{t,n}=\frac{(1+\sqrt{x/(x+1)})I+ZX/\sqrt{x+1}}
                   {\sqrt{2+2\sqrt{x/(x+1)}}}\quad(x>0),
 \qquad R_{t,n}=I\quad(x=0).
$$
For each nonzero branch take
$$
 V_{Tt}=\operatorname{polar}\left(
   P_\nu(V_T\otimes|t\rangle) R_{t,n}\right).                  \tag{5}
$$
The polar part divides by a positive scalar here. Its color $t$
component is a positive multiple of $V_T R_{t,n}$. Conjugation by
$R_{t,n}$ takes $X,Z$ to the displayed pair, proving (2).

To see completeness, the module generated by all these highest
spaces is invariant under adjoints. Its orthogonal complement, if
nonzero, would contain a highest vector by taking a maximal weight.
Reordering products using (1) puts lowerings first, diagonal operators
next and raisings last. Diagonal operators preserve the highest spaces.
Thus lowerings alone span. Each branch has its own $L_n^2=q_x$
throughout, completing the induction. This argument permits zero
projections in (5), which are simply omitted.

## 3. The adjacent signs on the frames

On highest frames the action of $t_i$ is precisely the
[redundant seminormal rule](mixed-spin.md#2-a-prefix-compatible-shifted-convention).
Indeed $t_i$ preserves highest vectors and
$$
 t_i L_i+L_{i+1}t_i=t_iL_{i+1}+L_it_i=I .
$$
Subtracting after multiplication by the corresponding $L$ gives
$t_i L_i^2-L_{i+1}^2 t_i=L_i-L_{i+1}$ and its exchanged version.
Thus only the two orders of the same pair can mix. The diagonal
is $(L_{i+1}-L_i)/(q_{c_{i+1}}-q_{c_i})$. For a legal swap the
remaining squared norm $1-(q_{c_i}+q_{c_{i+1}})/(q_{c_{i+1}}-q_{c_i})^2$
is positive. This also forces the swapped path to occur whenever the
original one does.

In reverse lexicographic order (last letter compared first) the
leading color word of $V_T$ is the row word of $T$, with coefficient
$h_T G_T$, where $h_T>0$ and $G_T$ is the product of the rotations
(5) in step order, earliest on the left. This follows recursively
from (3) and (5). For a legal swap write $T$ for the larger word
and $T'$ for the smaller. The coefficient of $T$ in $t_i V_{T'}$
is $h_{T'}v_i G_{T'}$. Moreover $v_i G_{T'}=G_T v_i$.
Conjugation by $v_i$ negates and exchanges the two axes and negates
the rest, so every rotation transports with both signs cancelling.
The two rotations whose order changes act on disjoint axes and
commute. This argument includes the subsequent uses of a moved
diagonal label. As $T$ is absent from $V_{T'}$, the off-diagonal
is $(h_{T'}/h_T)v_i$, fixing the positive sign and hence the full
generator.

## 4. Carry columns and the terminal unitary

Fix a common order of the pairs $a<b$ (lexicographic below).
For a subset $J$ use $M_J=\prod_{(a,b)\in J} Q_{ba}$, written
left to right in that order. Let $\Pi_\lambda$ project to ordinary
highest vectors of weight $\lambda$. In path $T$ with shape $\sigma$
form columns
$$
 F_{T,J}=\Pi_\lambda M_J V_T\gamma_1^{|J|},
 \qquad \lambda=\sigma-\sum_{(a,b)\in J}(e_a-e_b).             \tag{6}
$$
The empty initial path uses just the identity. By (1) every lowering
word can be sorted with even lowerings to the left and odd ones in
fixed order, without repeating an odd root. Words with any even
lowering at the left are killed by $\Pi_\lambda$ by adjointness.
Hence these columns span all ordinary highest vectors on the path.
In particular at most $2^{\binom p2}$ labels suffice. The weighted
distance to the top satisfies
$$
 h(\sigma,\lambda)=\sum_i i(\lambda_i-\sigma_i)
 \le \sum_{a<b}(b-a)=\binom{p+1}3=:H .                         \tag{7}
$$

Use the polar part $C_T=F_T(F_T^\dagger F_T)^{+1/2}$ on the support
of the Gram matrix and zero on its kernel. The legal carry and spin
subspace is the initial space of $C_T$. All labels determine
$\lambda$ from $\sigma$ by (6), so one may take all weights together.
There is no need to choose a basis of a rank-deficient multiplicity
space. The correction by $\gamma_1^{|J|}$ is important. Each odd
lowering anticommutes with $t_i$ and $\gamma_1$ anticommutes with the
shifted action on the frame labels, because label one is diagonal.
Thus (6) intertwines the shifted generators with unchanged $J$.
The polar part also intertwines, by taking the Gram functional
calculus on the direct sum over $T$.

For the rectangle, [Bessenrodt, Theorem 3.2 and the accompanying
degree calculation](https://www.iazd.uni-hannover.de/fileadmin/iazd/Bessenrodt/Publikationen/mixkron.pdf#page=5)
give only the shifted label $\beta$ and $f^R=g^\beta$ for the ordinary
and shifted tableau counts. At odd $p$ and even $q$ the associated
pair has the same shifted label. Equivalently the JM squares of the
ordinary highest carrier with basic spin have only paths ending at
$\beta$, by the spin JM rule in [the shifted convention](mixed-spin.md#2-a-prefix-compatible-shifted-convention).
The single-row case is immediate. But $h(\beta,R)=H$, forcing
**all** roots in (6). Thus the dimension upper bound of one full $D$
per shifted path is attained in sum, hence on every path. The polar
frame for the full subset is a genuine isometry and the carry is
deterministic. This proves the terminal unitarity, including surjectivity.

## 5. The complete one-letter algorithm

At a fixed old shifted path $T$, and fixed new ordinary weight $\mu$,
use the following two frames in the old path space tensored with
one new color.

* For each incoming ordinary row $j$ take the old legal frame $C_T$
  at $\lambda=\mu-e_j$, append color $j$, project to ordinary highest
  weight $\mu$ for the enlarged tensor, and take the polar part.
  Skip invalid one-box steps. Concatenate over $j$ to form $A$.
* Form each new highest frame $V_{Tt}$ by (5), then its ordinary
  carry frame $C_{Tt}$ at $\mu$ by (6) and the polar rule.
  Concatenate over $t$ to form $B$.

Both are partial isometries onto the **same** space. For $A$ this
is ordinary one-box branching within the old path, which is a
reducing subspace for all old $E$. Orthogonality across old shapes
follows from the old ordinary isotypic decomposition. Within one
shape the normalized append is linear and isometric on its entire
highest space, so taking the polar part preserves the old legal
projector. For $B$ the claim is §§2–4 on the enlarged tensor, with
orthogonality from $L_n^2$. Hence the local gate on legal inputs is
$$
                         U=B^\dagger A.                       \tag{8}
$$
Place $(j,J)$ and $(t,J')$ in identically sized row and carry registers
and use zeros for unused slots. One possible unitary extension is
$$
 \begin{pmatrix}
 U&I-UU^\dagger\\ I-U^\dagger U&-U^\dagger
 \end{pmatrix}.
$$
Its extra bit returns to zero on legal inputs, also in reverse.
The common $\mu$ is computed from the old shifted counts, $J$ and
$j$, and erased from the old counts, $t$ and $J'$. Update the counts
by $t$ and continue. At fixed terminal rectangle the counts and carry
are known constants. Since $A$ is the positive ordinary append and
$B$ is the new coordinate frame, (8) telescopes to the ordinary-to-
shifted basis change. This shows coherence between different old
paths even though all local operations were derived on a single path.

### Computing (8) without the tensor

All the inner products needed in (8) come from the old highest frame.
For lowering words $P,P'$ evaluate $V_T^\dagger P^\dagger P' V_T$
by sorting via (1), discarding terms with a raising on the right or
a lowering on the left, and substituting the Cartan values (2).
Commutator terms shorten the word. At fixed length the swaps decrease
the number of inversions. This is a terminating computation.

To be precise about the sizes, at an old weight $\omega$ all lowering
words from $\sigma$ have length at most $h(\sigma,\omega)$, since
each lowering increases $h$ by at least one. At an enlarged weight
$\mu$ the old component at color $c$ has weight $\mu-e_c$.
For a contributing outgoing row $t$ the old distance is
$h(\sigma+e_t,\mu)+t-c\le H+p-1$. An incoming row $j$ gives the
same bound with $\mu-e_j$ in (7). At the highest projection in (5)
the bound is just $p-1$. Thus one may span each needed old component
by **all** lowering words up to length $H+p-1$, retaining only the
specified weight. Empty or zero-rank components are harmless.

Here are explicit instructions for the projections used above.

1. At a given weight, form columns for the images of all ordinary
   lowerings $E_{ba}$ acting from the corresponding higher weights.
   To project to highest in (5), also include all $Q_{ba}$. Use
   the old spanning words at those weights and all possible last
   colors when working in the enlarged space. The bounds just given
   also cover these higher weights.
2. For the resulting matrix $W$ the desired projection on this
   weight is $I-W(W^\dagger W)^+W^\dagger$, with Moore–Penrose
   inverse. This is the orthogonal complement of the sum of images
   by adjointness. New operators expand as old operators plus a
   matrix unit on the last color, with a factor $\gamma_n$ for
   the new odd summand. Move $\gamma_n$ to the right using the
   parity of the old words and (2). The projection therefore
   returns linear combinations of known columns, using only their
   Gram matrices. Apply the same rule to all polar factors and
   evaluate the final cross Gram matrix (8).
3. Each old word of odd parity can be given a right factor
   $\gamma_1$ as in (6). This leaves its image unchanged and makes
   it even as a map from spin to colored spin. All projections are
   even as well. The Gram and cross Gram entries after this convention
   are in the **even** Clifford algebra on the at most $p$ old
   diagonal axes and $\gamma_n$, by (1)–(2). The empty old path
   needs only the trivial first step. No coefficient sees the actual
   positions of the axes or any other part of $T$.

In particular all matrix orders, numbers of operations and algebraic
degrees are bounded by functions of $p$ alone. One may do matrix
operations in the faithful left regular representation of the small
Clifford algebra, extracting the coefficients from its identity
column. Spectral operations on its Hermitian matrices agree in all
representations, including the physical spin. The procedure does
not require a choice of independent columns in the physical spin.

### Precision and circuit implementation

For fixed $p$ all input counts have $O(\log m)$ bits. The entries
above are algebraic numbers of bounded degree and logarithmic height
$O_p(\log(m+1))$. For instance one may compute a positive
semidefinite matrix function by isolating the distinct real roots of
the characteristic polynomial and interpolating the requested values
on those roots, assigning zero at zero for the inverse square root.
Repeated eigenvalues need just one node. This uses only a bounded
number of arithmetic operations and bounded-degree algebraic
extensions. Clearing denominators and taking field norms at each
step gives polynomial-in-$m$ bounds (depending on $p$) for the
heights before taking logs. Equivalently eliminate each bounded
number of algebraic inputs by resultants. Distinct roots or nonzero
entries then have separation at least $(m+1)^{-O_p(1)}$ by the
integer root bound applied to their differences or reciprocals.
Square-free reduction and real root isolation by sign variations
and bisection therefore take polynomial time in $\log(m+1)$ and
the requested precision for fixed $p$. Exact zero tests cover the
branch and rank decisions. This argument tolerates arbitrarily
small *nonzero* singular values within the stated height bound.

The resulting constant-size unitary can be compiled by a bounded
number of complex Givens eliminations and phases. For example, on
the physical spin use a Clifford basis change to put the algebra of
the selected even products on a bounded number of qubits. Its Pauli
generators are products of pairs of selected axes. In a binary tree
of occupation parities these strings have support $O(\log m)$ each.
Symplectic elimination on their union maps anticommuting pairs to
single-qubit $X,Z$ and remaining commuting generators to distinct
single-qubit $Z$'s after dropping dependent strings. This uses only
$\mathrm{poly}_p(\log m)$ gates and the number of qubits acted on
after the change is bounded in $p$. The actual diagonal axes can
be parked in fixed spare axes by signed exchanges at their births
and restored by one reverse scan of the shifted row word, as in the
[two-row implementation](two-row-converter.md#4-gate-implementation).
Use spare pairs and a fixed order so all even products have the same
spin convention throughout. A birth is determined by the emitted
row and its old count, so no coherent indexed lookup is required.

Givens coefficients again use bounded algebraic operations. Reversible
evaluation of their angles to $O_p(\log(m/\epsilon))$ bits, binary
controlled rotations with ordinary finite-gate synthesis, and reversal
of the classical work give $\mathrm{poly}_p(\log(m/\epsilon))$
gates per step. The computation of the angles depends on the saved
counts and common $\mu$, unchanged during the local unitary. Control
invalid data by a fixed fallback unitary. Allocate error
$O(\epsilon/m)$ per step and use a hybrid on ideal legal states.
The reverse circuit has the same bound on the ideal image. Apart
from the path and spin registers, work space is
$\mathrm{poly}_p(\log(m/\epsilon))$ qubits.

## 6. How large can the legal carry be?

The exponential number of labels is attained. Fix $p$ and a strict
positive $p$-row shape $\tau$. For $\sigma=s\tau$ with integer $s$
sufficiently large depending on $p,\tau$, **all subsets** in (6)
give independent full-spin columns on one fixed shifted path.
Such a path can occur inside the rectangle problem. For sufficiently
large $s$ all the associated ordinary weights are partitions. Choose
even $q$ large enough that $\beta$ contains $\sigma$ and the ordinary
rectangle contains all these weights. Fill the remaining rows from
top to bottom to extend the path to $\beta$, and use the surjectivity
in §4. Each ordinary prefix likewise admits a suffix into the rectangle.

To check independence take all sorted lowering words of distance
at most $H$ from (7), dividing each letter by $\sqrt s$. Their
joint Gram matrix tends to a positive diagonal matrix tensored
with spin identity. In fact, in the sorting calculation of §5
a bracket of two rescaled off-diagonal letters gives one of the
following terms.

* For opposite roots of the same parity the result on the top is
  $\tau_a-\tau_b$ (even) or $\tau_a+\tau_b$ (odd), with $a<b$
  and the raising on the left.
* A diagonal odd operator divided by $s$ has size $O(s^{-1/2})$
  on the top. An off-diagonal operator divided by $s$ is
  $s^{-1/2}$ times a rescaled letter.

Moving $E_{aa}/s$ through the word costs only $O(1/s)$ times a
rescaled letter per commutator. Moving $Q_{aa}/\sqrt s$ through it
costs $O(s^{-1/2})$ times a rescaled letter per supercommutator.
Thus all error terms tend to zero by the same finite sorting
algorithm, uniformly in the spin dimension. Only pairings of
identical roots and parities survive. Distinct sorted words have
none. For the squared norm of one word the adjoint order is reversed,
so the odd pairings have positive sign. Each even root of multiplicity
$l$ contributes $l!(\tau_a-\tau_b)^l$ and each present odd root
contributes $\tau_a+\tau_b$. This proves positive definiteness for
large $s$. At each weight the image of all ordinary lowerings is
spanned by the sorted words starting with an even lowering. Indeed
one only needs to sort that first even lowering among the other even
ones. Projecting away this span leaves the pure odd words independent.

Each coordinate of $\lambda-\sigma$ takes at most $p$ values in (6).
Thus even at one fixed ordinary weight the legal space can have
dimension at least $2^{\binom p2}\dim D/p^p$. In particular the
carry bound is tight across the ordinary weights. This explains a
limitation of dense matrix compilation. The dimension argument
gives no gate lower bound for a structured implementation.

## 7. Checks

The [numerical reference](../../../experiments/higher_carry.py)
computes (8) through the Gram recursion alone. It uses the simple
negative roots in the enlarged highest projections, sufficient by
the brackets (1). The [tests](../../../tests/test_higher_carry.py)
check both legal projectors and the composition of two successive
gates against the adjacent generators for three and four rows.
They include a new diagonal, full and deficient multiplicity spaces
and all three last corners of the $3$ by $4$ rectangle. The numerical
rank cutoff is for these small examples only. The circuit bound uses
the exact rank decisions in §5.
