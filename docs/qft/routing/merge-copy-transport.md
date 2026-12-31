# A physical consistency test for all LR multiplicities

Consider the [replacement grid](merge-telescope.md) with **arbitrary**
ordinary margins. Suppose the proposed cell on a permutation of size
$m$ is unitary and commutes with the four child groups. It depends
only on $m$ and the two ordered cuts, and is identity at a degenerate
cut. Settle the cells through three letters using any one consistent
choice of the classical arrows and the two families of copy bases.

**Claim.** For each $m\ge4$ take two trees with root cuts $x$ on
values and $y$ on positions. Give each of their four children its
midpoint tree. Write $W_{xy}$ for the *whole physical grid*, with
the proposed cells on all its active subwords. Put $*=m-1$ and
$$
   N_x=W_{x*}W_{**}^\dagger,\qquad
   P_y=W_{*y}W_{**}^\dagger .
$$
The following equations for all $1\le x,y<m$ and all sizes through
the desired cap are **necessary and sufficient** for the proposed
cells to be matched replacements in some consistent LR bases.
$$
   \boxed{W_{xy}=N_xP_y W_{**}=P_yN_x W_{**}.}                 \tag{1}
$$
It even suffices to check the second ordering just at $x=1$.
There are no shape controls, LR matrices or Fourier transforms in
this test. The same seed convention of signed or unsigned arrows
is used throughout. The exact statement has a [stability version](#6-stability-without-a-dimension-factor)
using a larger family of tree comparisons.

Thus in a search for a fast physical transport one can replace
the additional equation for the internal multiplicities by a
consistency equation for changes of the two cuts. A proposal with
an arbitrary entangling rotation between the two outgoing LR spaces
can fail this test even if it gets every shape probability right.
Section 5 gives an example at the first repeated coupling.
Equation (1) is a verification criterion. It does not yet give an
efficient method for constructing the cells. The
[generator speed limit](#7-a-speed-limit-for-equivariant-transport-on-permutations)
rules out one natural direct implementation even at constant error.

## 1. Two local operators generate the recording algebra

Let $C$ be RSK on words, with the same signs as the classical network.
Call
$$
 \mathcal B_m=C^\dagger\left(\bigoplus_{T\vdash m}
           I_{[T]}\otimes\operatorname{End}([T])\right)C
$$
the recording algebra, with insertion first. Its commutant is the
corresponding insertion algebra. Signs depending on $T$ do not
affect either algebra.

On any consecutive positions use the descent projectors
$[w_i>w_{i+1}]$ and the three-position Knuth involutions
$$
      132\longleftrightarrow312,\qquad
      213\longleftrightarrow231
$$
on standardized patterns, fixing $123,321$. These generate
$\mathcal B_m$ as a complex unital algebra.

Here are details of the generation argument. A descent is a test
of the recording tableau on two letters. On three letters the
involution above exchanges the two recordings of shape $(2,1)$
with insertion unchanged, and is identity on both other shapes.
It acts only on recording on a longer word too. Indeed put the
interval in a position subtree by two binary splits. The
[binary RSK factorization](merge-six.md#3-making-all-the-deformed-labels-classical-at-once)
passes the child recording through the recording restriction and
uses only its shape, insertion and the mask on the other side.
Changing the child recording changes no higher copy index.
This proves containment including at the two ends of an interval.

For the reverse containment use induction. At sizes one and two
the assertion is immediate. In a fixed shape $T$, generators within
the first $m-1$ positions act as the full matrix algebras of the
possible predecessor shapes, one copy each, by ordinary recording
restriction. In particular their span of products includes every
individual recording projector *within* $T$. The Knuth moves
connect all words of given insertion tableau by Knuth equivalence.
Equivalently one may reduce every word by these moves to the
bottom-to-top row reading of its insertion tableau. For the latter
fact, appending a letter $x$ to an increasing row $A\,y\,B$, where
$y$ is the first entry larger than $x$, slides $x$ left through $B$
by $231\leftrightarrow213$, then slides $y$ left through $A$ by
$132\leftrightarrow312$. This gives $y\,A\,x\,B$, so the bump can
be processed in the preceding row of the reading word. Repetition
proves the reduction. Thus the projected moves give all matrix
units within $T$.

Different $T$ give inequivalent modules. Their predecessor sets
distinguish them for $m\ge3$. With two or more predecessors the
union recovers $T$. A single predecessor means a rectangle and
deleting its unique corner identifies that rectangle at these
sizes. The finite-dimensional double commutant theorem now gives
the whole direct sum. In particular this proof uses no assumption
about multiplicities at larger cuts.

## 2. Changing one cut is a convolution

Assume inductively that all smaller cells are matched, so the
[subword identity](merge-telescope.md#4-subword-actions-survive)
holds at smaller sizes for *every* tree pair. Denote left and right
translations by $L_g,R_g$. For a position permutation $h$ inside a
position child of $y$,
$$
                  W_{xy}^\dagger R_h W_{xy}
$$
is independent of $x$. Indeed the position-root operations cancel,
using just the four child symmetries, and the surviving grid is
on that ordered subword. Its induced value tree may vary with the
mask, but its pulled-back position action is independent of this
tree by the inductive hypothesis. The same argument works on the
value children with $x,y$ interchanged.

The first ordering in (1) says $N_x=W_{xy}W_{*y}^\dagger$ for
every $y$. Hence $N_x$ commutes with every position-child action
of every cut. Already $y=1,m-1$ together cover all adjacent swaps,
so it commutes with all right translations. It is a left convolution.
Similarly $P_y=W_{xy}W_{x*}^\dagger$ for $x=1,m-1$ by the second
ordering, and is a right convolution. These convolutions commute,
proving the reduction in the number of orderings to test.

## 3. All shapes and both factors from short intervals

It follows that $W_{xy}^\dagger L_g W_{xy}$ is independent of
$y$ even when $g$ crosses the value cut. To check that it commutes
with any one generator of $\mathcal B_m$, choose $y$ placing that
generator wholly inside a position child. This is possible because
its support is a consecutive interval of length at most three and
$m\ge4$. On that child the generator is a linear combination of
pulled-back right translations by induction. Indeed the smaller
grid is a rotated Fourier transform after $C$, so these translations
span its entire recording algebra. The *same* linear combination
works on every active alphabet by standardization and the subword
identity. The proposed pullback of $L_g$ commutes with all of them.

Therefore $W_{**}^\dagger \mathbb C[L_g] W_{**}$ is the insertion
algebra. Containment was just proved, and both dimensions are $m!$.
At first this leaves a permutation of central blocks of equal
degree. On a block $T$, restrict to the first $m-1$ values.
The subword action at the reference cut is the smaller insertion
action on the prefix of its insertion tableau. Thus the ordinary
shape assigned to $T$ must have precisely its predecessors, fixing
$T$ by the argument in §1. Conjugation on each matrix algebra
is inner. After undoing the resulting unitary on the first factor
the remaining map commutes with that whole factor and acts on the
second. With $F$ the ordinary Young transform this proves
$$
    F W_{**} C^\dagger=\bigoplus_T Y_*(T)\otimes Z_*(T).
$$
Since $N_x,P_y$ are left and right convolutions respectively, (1)
gives
$$
    F W_{xy} C^\dagger=\bigoplus_T Y_x(T)\otimes Z_y(T) .        \tag{2}
$$
In particular the dependence on the two cuts has separated,
including any central phases.

## 4. Returning from the grids to the cells

For a value cut $x$ use the smaller insertion rotations $Y_0,Y_1$
of its two prescribed children. Write $C_x^*$ for synthesis
from their classical fork basis and $C_x^{\rm ord}$ for
the corresponding ordinary synthesis, including all child shapes.
The value-child pullbacks in §2 determine the restriction of
$Y_x$ to the value subgroup. Consequently
$$
   Y_x=C_x^{\rm ord}
       \left(\bigoplus_{a,b}Y_0(a)\otimes Y_1(b)
                            \otimes M^{T}_{a,b}\right) C_x^{*\dagger}.
                                                                    \tag{3}
$$
In fact after removing the two child rotations the comparison
intertwines the same ordinary product representations. Schur's
lemma on each product leaves exactly a unitary on its copy
space. This argument uses the binary RSK restriction, since
permuting an ordered value subword acts on its own insertion
index and leaves the parent classical fork label alone. The
same construction supplies the position matrices from $Z_y$.
Each ordered triple fixes its root cut by size, so these
definitions are consistent across all perpendicular cuts.

Build the matched cells at size $m$ using (3) and the already
fixed smaller gauges. By [grid cancellation](merge-telescope.md#3-which-unitaries-can-be-dropped)
their canonical grids have precisely (2). In each such grid
the only nondegenerate cell of size $m$ is the root pair,
since proper subtrees have fewer leaves. The entire earlier
product agrees by induction. Cancelling that unitary proves
the original physical cell equals the matched one. This closes
the induction. Conversely, matched cells give (2) directly for
every tree pair by cancellation, and hence (1).

There is also a differential version for a continuous trial.
Set $H_{xy}=W'_{xy} W_{xy}^\dagger$. If the starting grids
satisfy (1), it suffices that at each time
$$
 H_{xy}-H_{x*}-H_{*y}+H_{**}=0,\qquad
 H_{xy}\in\mathbb C[L_g]+\mathbb C[R_g],
$$
with $H_{x*}-H_{**}$ a left convolution and $H_{*y}-H_{**}$
a right convolution, and the starting grids separated as in (2).
Decompose $H_{**}$ as two skew convolution terms and add the
respective differences. Independent left and right evolutions
commute across axes and preserve (2). Conversely differentiating
(2) gives these conditions locally, choosing continuous phases.
In particular a good trajectory may have arbitrary speeds on
the two copy spaces. Only their consistency matters.

## 5. A six-letter failure of the shape test

Cut both sides $3+3$ and fix all four margins to $(2,1)$.
For $T=(3,2,1)$ both outgoing LR dimensions are two.
The skew diagram $(3,2,1)/(2,1)$ is three separate boxes,
so each order of the boxes is allowed and the skew action is
regular. Equivalently the two LR words are $112,121$. Every
incoming coupling has parent size three and is a line.

After a matched cell apply a rotation on this one outgoing
block by $\pi/4$ between $|00\rangle$ and $|11\rangle$,
leaving $|01\rangle,|10\rangle$ fixed. Use the two matched
copy bases. This operation commutes with all four child groups
and every total shape projection. It preserves every total
shape probability even on coherent inputs. But a specific
incoming classical arrow now lands on
$(|00\rangle+|11\rangle)/\sqrt2$. Every matched cell must
send that arrow to a product of the two output copy states,
up to a phase. Hence its operator distance to the modified
cell is at least $\sqrt{2-\sqrt2}$ by the largest Schmidt
coefficient. This bound is attained by the original cell.

Only $W_{33}$ changes among the six-letter grids. The reference
cuts are both five, so the norm of the first defect in (1)
at $3,3$ is exactly $\sqrt{2-\sqrt2}$ too.

The [finite checks](../../../tests/test_merge_copy_transport.py)
use physical sweeps with nontrivial complex phase choices through
five letters, the local recording generators through six and
the six-letter rotation in ordinary matrix-unit coordinates.
The criterion covers all multiplicities. A fast transport
satisfying it and a [standard basis correction](merge-gauge.md)
are separate open steps toward a quasilinear Young transform.

## 6. Stability without a dimension factor

For an approximate criterion make two changes. First test the
grid identity for all pairs of trees $X,Y$ of height at most a
common $H\ge2+\lceil\log_2 n\rceil$ at all sizes $m\le n$.
Here $X$ is the value tree and $Y$ the position tree. Second,
take the reference tree $0$ on either axis to have cut
$a=m-\lfloor m/3\rfloor$ for $m\ge64$ and $a=m-1$ otherwise,
with midpoint children. Use $b=m-a$ as the other test cut, also
with midpoint children. These two cuts can always put any one
three-position interval inside a child for $m\ge4$.

Keep exact unitary cells, child symmetries and matched bases up
to size three. Suppose both orderings of (1) have operator
error at most $\delta$, using $X,Y,0$ in place of $x,y,*$.
Then there exist rotations depending only on their own tree with
$$
 \sup_{m\le n,X,Y}\left\|
      F_m W_{XY} C_m^\dagger-
            \bigoplus_T Y_X(T)\otimes Z_Y(T)\right\|
      \le \exp\!\big(O(\log^2(n+2))\big)\,\delta .               \tag{4}
$$
Here $C_m$ denotes signed or unsigned RSK as in §1. It suffices
to prove this when the right side is small. In particular an
error $\epsilon\exp(-C\log^2(n+2))$ for a sufficiently large
constant $C$ costs only polynomial logarithmic precision. This
is a bound on the endpoint, without estimating each LR basis.

**Approximate convolutions.** Induct on size. Write $E$ for
the largest bound already obtained through size $a$. Induced
trees on subwords still have height at most $H$. In §2 use
only the two reference position trees when estimating the
commutator with a right adjacent swap. Its pullbacks under
$W_{XY}$ and $W_{0Y}$ agree within $4E$ since the smaller
ideal rotation on the position child is the same. Also
$N_X$ differs from $W_{XY}W_{0Y}^\dagger$ by at most
$\delta$. Thus the commutator norm is at most $4E+2\delta$.
Factoring an arbitrary permutation into fewer than $m^2$
adjacent swaps and averaging over right translations gives
a left convolution within $\eta=m^2(4E+2\delta)$ of $N_X$.
Its polar is a unitary left convolution $\widehat N_X$
within $2\eta$. The second order gives the corresponding
$\widehat P_Y$ on the right. Hence
$$
   \|W_{XY}-\widehat N_X\widehat P_Y W_{00}\|
           \le \rho=\delta+4\eta .                              \tag{5}
$$
At tree $0$ the corresponding convolution is identity.

For each left translation put $B_g=W_{00}^\dagger L_g W_{00}$.
Take one local recording generator $D$ from §1 and choose $Y$
to put it inside a child. By (5), $B_g$ is within $2\rho$
of the corresponding pullback under $W_{0Y}$. Under the
*ideal smaller* rotations $D$ is the pullback of an element
of the right group algebra of norm at most one. The element
is independent of the subword alphabet. This follows from
the equality of the recording and rotated right algebras
and unitary invariance of norm. The actual pullback, formed
with that same element on the physical child, differs from
$D$ by at most $2E$ and commutes with the pullback of $L_g$.
Thus
$$
                      \|[B_g,D]\|\le4\rho+4E.                  \tag{6}
$$
No bound on the sum of absolute group-algebra coefficients
is needed.

**A polynomial number of local requests.** Every unitary of
$\mathcal B_m$ can be performed with $O(m^4)$ controlled uses
of Knuth moves and binary descent tests, with unrestricted
work on an auxiliary register in between. This is a query
argument for (6). In particular the arbitrary auxiliary work
does not claim an efficient circuit for a general unitary.

Read the recording through label $j-1$ inductively. For every
removable row $h$ of this known prefix, use a sequence of Knuth
moves on the prefix to put $j-1$ in that row. Such paths of
length $O(j^2)$ follow by reducing two words with a common
insertion to the same row reading as in §1. The sequence
depends only on the old and new recordings. Copy the descent
at $j-1$ and undo the sequence. This bit says exactly whether
the row of $j$ is greater than $h$, since the prefix shape is
preserved and the new label is untouched. The answers determine
the row of $j$, as the row immediately above each addable row
other than the first is removable. Compute the new row, erase
the answer bits by the known comparisons, and continue. Once
the full recording is available, bring it to a fixed tableau
of that shape by controlled Knuth moves. Act on the saved
recording by the desired shape-dependent unitary, reverse the
moves using the new recording, and erase it by reversing the
read procedure. All operations preserve the insertion.

In the norm estimate, a choice of local index controlled by
work registers costs the maximum commutator bound, by direct
sum. A descent-controlled bit flip costs twice (6). Telescoping
the uses shows that $B_g$ commutes with every recording unitary
within $e=C_1 m^4(\rho+E)$ for an absolute $C_1$.

**Rounding the representation.** Work temporarily in $C_m$
coordinates. Averaging $B_g$ over all recording unitaries
gives an insertion operator $A_g$ with $\|B_g-A_g\|\le e$.
For each $T$ let $I_T$ include the insertion space with
one fixed recording. Average $I_T I_T^\dagger$ under
conjugation by $B_g$ over $g$. The result is invariant
and within $e$ of this projector by the commutator bound.
Rounding its spectrum at $1/2$ gives an invariant projector
$Q_T$ within $2e$. The polar $J_T$ of $Q_T I_T$ is within
$4e$ of $I_T$ and maps onto the invariant subspace. Hence
$$
       \Psi_g=\bigoplus_T(J_T^\dagger B_g J_T)\otimes I
$$
is an exact representation. Each compression differs from
the respective block of $A_g$ by at most $9e$, so
$\|\Psi_g-B_g\|\le10e$ uniformly. The polar of
$\mathbb E_g\Psi_g B_g^\dagger$ intertwines the two
representations and lies within $20e$ of identity. This
constructs the exact insertion algebra of §3 after a small
rotation. Neither step sums the errors over the shapes.

**Shape identification with a shorter reference child.**
The representation on each insertion block is an irrep since
the span of $\Psi_g$ has dimension $m!$ by the near-identity
intertwiner. On the first $a$ values it agrees, up to
equivalence, with the restriction of its labelled shape $T$.
Indeed the actual action there is within $2E$ of the smaller
ideal action on the ordered subword. The latter preserves
the prefix shape and, on each prefix, is equivalent to its
ordinary action. In the RSK restriction of $T$ this is exactly
the ordinary subgroup representation with one copy per
remaining tableau path. The uniform distance to $\Psi$ on
that subgroup is at most $2E+10e<1$, and averaging followed
by a polar intertwines the restrictions on each labelled
block.

For small $m$ use the predecessor argument in §1. Otherwise
an irrep of $S_m$ is determined by its restriction to $S_a$
for $a\ge4\sqrt m$, which our choice satisfies. To see this,
the normalized character is then known on permutations moving
at most $a$ letters. For $0\le j<a$, the normalized trace
of $\sum_i J_i^j$ for the ordinary Jucys–Murphy elements
is known, since each product of $j$ swaps about one anchor
moves at most $j+1$ letters. This gives the first $a$ content
moments, starting with degree zero. Using Frobenius arm and
leg lengths $u_i,v_i$ gives
$$
  (1-e^{-z})\sum_{x\in T} e^{z c_x}
        =\sum_{i=1}^{d(T)}(e^{u_i z}-e^{-(v_i+1)z}) .
$$
For two putative shapes the difference on the right involves
at most $4\sqrt m$ distinct exponents since the diagonal
length $d(T)\le\sqrt m$. Its derivatives vanish through order
$a$ by the known moments. Vandermonde invertibility forces
all coefficients to vanish, giving the same two sets of
Frobenius coordinates and hence the same shape.

We can therefore apply the last factorization of §3 to the
slightly corrected reference. By (5) the error through size
$m$ is at most $\rho+20e\le C_2 m^6(\delta+E)$, increasing
the absolute constant if necessary. The argument used smaller
grids only through $a$. Above the fixed cutoff this decreases
size by a constant fraction. Iterating the estimate gives (4).
All the small-error assumptions follow by choosing the final
constant in (4) large enough.

## 7. A speed limit for equivariant transport on permutations

One natural response to (1) would be to look for an equivariant
evolution of the entire physical permutation by normalized local
terms. There is an obstruction even if the desired task is weakened
to the [hidden exchange test](merge-exchange.md#2-one-real-number-per-shape-suffices).

Split both axes of $2n$ letters in half. Let $A$ be the first half of
the positions and $K$ count positions in $A$ carrying second-half
values. On a direct-sum input of two copies of Fourier type
$\lambda\vdash n$, let $t_\lambda$ be the exchange score (3) of
that test, and put $d=\max(\lambda_1,\ell(\lambda))$. Consider a
skew generator $G(t)=\sum_e G_e(t)$ on permutations, allowing
ancillary registers with trivial group action. Assume
$$
   \|G_e(t)\|\le\frac{\gamma(t)}{\binom{2n-1}{r-1}},
       \qquad 1\le r=|e|\le R(t).
$$
Each term may read and reassign only the values in its selected
positions and act on the ancillas. It preserves the set of those
values. Assume $G(t)$ commutes with permutations of positions in
$A$ and independent permutations of each half of the values.
The individual terms need not commute with these groups. Allow
arbitrary free operations preserving $K$ and the $\lambda$ isotype
on $A$ between such evolutions.

**Bound.** With no restriction on the time dependence,
$$
       \boxed{\displaystyle
       \int\gamma(t) R(t)^2\,dt\ \ge\
                      \frac{|t_\lambda|^2 n}{8d}.}               \tag{7}
$$
A shape fitting inside a square of side $\lceil\sqrt n\rceil$
exists at every size. Thus even a constant score requires
$\Omega(\sqrt n)$ integrated budget with the displayed arity
factor. Every matched replacement has score one. An approximation
within clean norm $\epsilon$ on this input has score at least
$1-2\epsilon^2$ by the intertwining defect formula.

### The star from a single moved position

Fix time and suppress it. Write $n_j$ for the second-half value
bit at slot $j$, so $K=\sum_{j\in A}n_j$. Average the decomposition
of $G$ over both value groups. This preserves the sum and the
individual norm bounds. Also average over position permutations
in $A$, keeping their action on the support in the average.
Fix one size-$r$ term and $j\in e\cap A$. Work first before the
position average. Set $F=e\setminus\{j\}$ and write $S_{ij}$
for a position swap. If $\mathcal D_j$ retains entries preserving
the value in slot $j$, then
$$
   [n_j,G_e]=\sum_{i\in F} S_{ij} B_{ij},\qquad
   B_{ij}=\mathcal D_j\!\left(S_{ij}[n_j,G_e]\right).           \tag{8}
$$
Indeed a nonzero entry of the commutator moves the old value of
$j$ to exactly one destination $i$. The swap restores it.
Each $B_{ij}$ has norm at most $\|G_e\|$ since pinching is
contractive and a projector commutator consists of the two
off-diagonal blocks with opposite signs.

The value average and locality imply
$$
       B_{ij}=\sum_{c=0,1}[n_j=c] B_{i,c}^{F}
$$
for operators on $F$ and the ancillas of norm at most $\|G_e\|$.
For fixed distinct payloads on $F$, any two remaining choices of
the value in slot $j$ from the same half are interchanged by a
relabeling fixing those payloads. There is no dependence on
untouched slots. The operator preserves the set of payloads on
$F$, so this argument is blockwise on those sets. Use zero when
the indicated half has no unused value.

In the position average first fix the images of $F$, keeping the
same notation for them. Then $j$ is uniform over
$B=A\setminus F$ of size at least $n-r+1$. The sum in (8)
after this average is exactly
$$
       \sum_{i\in F,\ c=0,1} [n_i=c]\,
             \frac{\sum_{j\in B}S_{ij}}{|B|}\, B_{i,c}^{F}.
                                                                    \tag{9}
$$
The order of these operations matters. The rightmost term
commutes with the position group of $B$. Its input in the
$\lambda$ isotype of $A$ therefore remains supported on
types $\xi\subseteq\lambda$ for that smaller group.
The middle numerator is a Jucys–Murphy element on
$B\cup\{i\}$ with $i$ last, even if $i$ was outside $A$.
On these types its norm is at most $d$, since each additional
box has content between $-\ell(\xi)$ and $\xi_1$.
This proves an upper bound $2(r-1)d\|G_e\|/(n-r+1)$ on the
averaged commutator for this distinguished $j$, when $r\le n$.

### Total speed

For $R\le n/2$ sum over all terms and distinguished positions.
There are $n\binom{2n-1}{r-1}$ pairs $(e,j)$ at size $r$.
On the designated isotype the resulting norm bound is
$$
      \sum_{r=1}^{R}\frac{2n(r-1)d\gamma}{n-r+1}
                           \le 2\gamma d R^2.
$$
For $R>n/2$ bound each original commutator simply by $\|G_e\|$,
giving $nR\gamma\le2\gamma dR^2$ as well. The input has $K=0$,
and the trajectory stays in the stated position isotype.
Integrating the expectation derivative for the maximally mixed
two-copy input bounds $\mathbb E K$ by $2d\int\gamma R^2$.
The [crossing inequality](merge-exchange.md#3-how-many-letters-must-cross)
$t_\lambda^2+(1-2\mathbb E K/n)^2\le1$ gives (7).

This is a limitation of the equivariant normalized evolution
model, not a gate lower bound. In particular the proof uses both
the fixed permutation space and locality in those records.
It does not apply to a transport that lifts the alphabet to extra
levels, a generator accessing redundant copies of other values
in a way that breaks the stipulated symmetries, or a change of
coordinates through subword transformations. The signed
[joint transport](merge-joint-transport.md) uses other coordinates.
The [finite tests](../../../tests/test_merge_copy_transport.py)
also check the moved-position identity with general local
three-slot coefficients.
