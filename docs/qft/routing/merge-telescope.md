# Cancelling the copy rotations across the whole grid

For the [two-tree reduction](merge-fusion.md) the six dynamical LR
rotations of [a scattering cell](merge-six.md) can **all be omitted**.
This changes the physical gate. The new grid still gives the two
rotated Fourier indices, and the subword identity used to extract RSK
is exact. Even the signs of the classical arrows are optional.

There is a cost left. Write $X$ for the ordinary crossed block and
$P$ for the signed classical permutation of the six-factor formula.
The replacement for a physical scattering gate, in ordinary incoming
coordinates, is $X^\dagger P$. The gate is needed on the **actual
permutation**. A fast classical arrow on compact labels, such as the
[horizontal strip algorithm](merge-strip.md), solves just one part
of that problem. We first give an identity that lets us divide the
work between two kinds of circuits.

## 1. An exact change of cells

Fix ordered position and value trees $\mathcal P,\mathcal V$ with
interval nodes $I,J$, respectively. In the
[compact Fourier network](../recoupling/recoupling-tree.md#1-the-two-trees)
put the **values** in the rows of the displayed array, positions
in its columns. Write $\mathcal R(X)$ for that circuit. With
$C_{\mathcal T}$ denoting synthesis from the binary tree basis
by ordinary real LR embeddings, it computes
$$
  \mathcal R(X)=(C_{\mathcal V}^\dagger\otimes
                    C_{\mathcal P}^\dagger)F.
$$
Here and below the two factors are in a direct sum over a shared
shape. The insertion index is first.

For each size and pair of cuts choose **any unitary** $K$ between
the same input and output channels as $X$, controlled by the same
four margin shapes. Use $K=X$ for an empty side of either cut.
Take the [ordinary frames](merge-six.md#2-comparing-the-frames-of-a-square)
on the active permutation. They obey
$\Phi_{\rm out}\Phi_{\rm in}^\dagger=1\otimes X$,
with identity on the four margin carriers. Define
$$
 A(K)=\Phi_{\rm out}^\dagger(1\otimes K)\Phi_{\rm in}
     =\Phi_{\rm in}^\dagger(1\otimes X^\dagger K)\Phi_{\rm in}.
$$
This commutes with all four child groups. Conversely Schur's lemma
gives a unique such $K$ for every unitary commuting with these
actions, with the same convention of trivial physical gates on
empty cuts.

In the physical grid let $W(K)$ apply $A(K)$ on the current
permutation in $I\times J$, after standardizing both ordered sets.
Use any order with descendants first on both axes. Then
$$
       \boxed{\mathcal R(K)=\mathcal R(X) W(K).}                  \tag{1}
$$
In particular the ordinary tree Fourier transform can use
$W(K)^\dagger$ followed by $\mathcal R(K)$. The choice can even
depend on the node pair in (1). We require consistency below for
the stronger conclusion about RSK.

## 2. Proof on moving masks

Let $D$ be a downward closed set of processed pairs of internal
nodes and $R_D$ the ordinary compact prefix, including the
leaf initialization. Suppose $z=(I,J)$ is ready. We claim
$$
       R_D A_z(K)=(X_z^\dagger K_z)R_D.                           \tag{2}
$$
First take $D$ to consist of exactly the strict predecessors of
$z$. Freeze every graph edge outside $I\times J$. This fixes both
the occupied slots $E\subseteq I$ and the active alphabet
$H\subseteq J$. All bijections $E\to H$ are possible. The exterior
leaf data are fixed too. For example, a leaf in $I$ tested against
a strict ancestor of $J$ has fixed membership, even if the value at
that leaf can change. The exterior leaf-by-leaf pairs retain the
frozen edges, so the sectors remain orthogonal.

On this sector the compact rectangle through $z$ is precisely the
ordinary tree transform on the ordered sets $E,H$. Restrict each
subtree to its active leaves, delete empty branches, and contract
unary nodes. To check this reduction locally, an empty half of a
cut forces the two corners on that side to be empty. The opposite
two shapes are the two nonempty-side entries of the other margins,
and the surviving join is carried unchanged to the output. This
follows from the identity embedding with an empty factor in the two
frames. It also holds when both cuts are degenerate. Thus a unary
node just passes the surviving labels along. When a whole active
set has size at most one all labels are forced.

If both cuts at $z$ survive, the ordinary compact transform through
$z$ is therefore
$$
  (C_{\mathcal V|H}^\dagger\otimes C_{\mathcal P|E}^\dagger)F_m
       = B_{E,H}\,\Phi_{\rm out},\qquad m=|E|.
$$
Here $B_{E,H}$ resolves each of the four external irreps into the
coupled basis of its own **restricted child tree**. It leaves all
local channels untouched. This is just the root decomposition of
the two synthesis maps. Undoing the final $X_z$ now gives
$R_D=B_{E,H}\Phi_{\rm in}$ on the active factor. This proves (2)
since $B_{E,H}$ acts only on carriers controlled by the four
margin shapes. At a degenerate cut (2) holds by identity. Nothing
in this argument selects a universal tree for all masks of a given
size.

For general $D$ put the strict predecessors first. Every other
processed node is incomparable to $z$. Its compact operation
commutes with $X_z^\dagger K_z$ on the ready input. Indeed the four
corner shapes have already served at their two immediate successors
where applicable, and their only remaining use is at $z$. Each
joining copy also has a unique consumer. Any shared margin shapes
are controls for both operations. This proves (2) in general.
Multiplying (2) by $X_z$ gives $K_z R_D=R_{D\cup\{z\}} A_z(K)$.
Induction proves (1), including equality of the physical products
for all valid schedules. In particular masks need only be frozen
in the single-step argument. They may change coherently later.

## 3. Which unitaries can be dropped

Use the limiting real permutation embeddings $C^*$ of
[the binary crystal rule](merge-six.md#3-making-all-the-deformed-labels-classical-at-once).
Write $F^*|w\rangle=(-1)^{N(T)}|T,P_w,Q_w\rangle$ for signed
RSK, with $N(T)=\sum_i(i-1)T_i$. Then
$$
  \mathcal R(P)=
   (C_{\mathcal V}^{*\dagger}\otimes
    C_{\mathcal P}^{*\dagger})F^*.                                \tag{3}
$$
Indeed for each subpermutation the value fork is the root copy in
the $C^*$ restriction of its insertion tableau. The position fork
is the corresponding copy of its recording tableau. This holds
at leaves. At a ready pair, applying the four binary $U^*$ maps
of the incoming frame to its actual corners gives exactly the
four incoming copies by the binary identity (4) of the six-factor
note applied to the four margins. The quotient of the two frames
therefore sends them to the two claimed forks and the RSK shape
of this subpermutation. This proves the label assertion by induction.
In the sign of each arrow every one of the nine shapes contributes
$(-1)^{N}$. A nonleaf interior shape occurs four times, a nonroot
shape on a root edge twice, and the shared root once. Leaf entries
have $N=0$. This proves (3). Omitting all signs gives the same
formula with unsigned RSK.

Choose arbitrary unitaries $M^t_{a,b}$ from the classical copy
basis to the ordinary one for each ordered triple. The two axes
may have different families. Use identity on empty joins. Put
$$
       K=M_{\rm out}\,P\,M_{\rm in}^\dagger,
$$
where the two and four factors are on the respective forks,
as in [the six-factor formula](merge-six.md). We may use $M=1$
by identifying the ordered copy labels. Each internal join is
produced once and consumed once in the perpendicular direction.
Both ends see exactly the same triple. Its three controlling
shapes remain live until that consumption, and no intervening
operation changes them or touches that copy. Thus every internal
$M$ cancels its inverse, even across superpositions of triples.
Only the two products $M_{\mathcal T}$ on the root edges survive,
acting independently on all joins controlled by their shapes.

Combining (1) and (3) gives
$$
  \boxed{ W(K)=F^\dagger(Y_{\mathcal V}\otimes Y_{\mathcal P})F^*,
  \qquad Y_{\mathcal T}=C_{\mathcal T} M_{\mathcal T}
                              C_{\mathcal T}^{*\dagger}. }       \tag{4}
$$
Equivalently, $Y$ is identity at a leaf and at each binary join
is $C(\bigoplus Y_0\otimes Y_1\otimes M)C^{*\dagger}$.
This argument never requires a limit of the dynamical rotations.
The same cancellation of matched copy changes works around an
arbitrary compact network, including the finite-$q$ crossed
blocks. Equation (4) uses the exact classical arrows.

## 4. Subword actions survive

Let $C,D$ be the two value children of the root, and let
$\pi\in S_C$. Write $L_\pi$ for left multiplication. For the
family in (4), $W^\dagger L_\pi W$ is exactly the smaller
conjugated action on the ordered subword in $C$, with its given
value subtree and **any** position tree.

To prove this, order the grid by value nodes first. Every operation
at the value root commutes with $L_\pi$. Even if its current
alphabet is a proper subset, $\pi$ maps that alphabet to another
one with the same child counts. The order-preserving rank maps
on the two alphabets turn $\pi$ into a permutation within the low
child, which commutes with the standardized gate. Thus all root
operations cancel from the conjugation. The two descendant grids
preserve the slots carrying $C$ and $D$, and act on disjoint
subwords on each such sector. The $D$ grid cancels. If $E$ is the
set of slots carrying $C$, what remains uses $\mathcal P|E$ and
the value subtree $\mathcal V_C$. Empty cuts act trivially and
all surviving vertices use exactly the smaller rule since $M$
depends only on the axis and triple.

In (4) the ordinary left action becomes $\rho_T(\pi)\otimes 1$
after $F$. The remaining action is consequently
$$
 (F^*)^\dagger
   \left(\bigoplus_T Y_{\mathcal V_C}^\dagger\rho_T(\pi)
                          Y_{\mathcal V_C}\otimes 1\right)F^*
$$
at size $|C|$, with no dependence on $E$ or its induced tree.
This proves the assertion simultaneously on all slot sets.
Exchanging the children gives the other subword action.

Thus the [rectangle exchange](merge-fusion.md#3-why-both-rotations-still-allow-rsk)
uses identical value subtrees on the two halves with zero ideal
intertwining error. Its argument recovers reversible RSK with
$O(\log n)$ tree calls. A fast **physical** $A(P)$ alone would
suffice here. No separate fast implementation of compact $P$ is
needed for this implication. Equation (4) then gives a rotated
Fourier transform by applying $W^\dagger$ and signed RSK.
[Maximal-shape calibration](merge-gauge.md#6-a-second-use-of-maximal-shape-loading)
is a separate sufficient hypothesis for ordinary Young indices.

## 5. One unmatched scalar already breaks the conclusion

Use balanced trees on four letters and the plain signed arrows.
At the square for positions $1,2$ and values $1,2$, change the
outgoing position join $(1),(1)\to(2)$ by $-1$ and leave its
consumer unchanged. This first square can be processed first.
The compact permutation acquires a diagonal input sign $D$,
negative exactly when the word starts with $12$. By (1) the
physical grid is now $WD$.

For insertion and recording row words $1112,1121$ of shape $(3,1)$,
the four inverse RSK words and their signs are
$$
  \begin{pmatrix}1243&1423\\1342&1324\end{pmatrix},
  \qquad
  \begin{pmatrix}-1&1\\1&1\end{pmatrix}.
$$
The diagonal entries of a tensor product on this subarray have
rank at most one as a two-by-two table. Both singular values here
are $\sqrt 2$, so even the operator distance to any product is
at least $1/\sqrt 2$ by the Frobenius error on these four entries.

There is also an actual subword failure. Take a five-letter parent
with first value child $1,\ldots,4$ balanced, first position pair
$1,2$ joined together, and this same single faulty square. If the
first child fills slots $1,\ldots,4$ the fault acts by $D$. If
it fills slots $2,\ldots,5$ the faulty join never occurs. The
ordinary restricted position trees can differ, but their correct
conjugated actions agree by §4. For $\pi=(2\ 3)$ write $B$ for
that correct action. The two actual actions differ by
$$
                     \|DBD-B\|=\sqrt 3.
$$
Indeed the two flipped words are $1234$ and $1243$. The first
is in the trivial representation. For the second the insertion
fork joins $(2),(1,1)$ into $(3,1)$, hence its ordinary balanced
vector in the standard representation is
$(0,0,1,-1)/\sqrt 2$ up to sign. Its overlap with its swap is
$1/2$. Flipping just this word in that shape changes the two
off-diagonal blocks at its line by a factor of $-2$, giving norm
$2\sqrt{1-1/4}$. Thus omitting inverse factors independently at
the two ends would invalidate the extraction argument.

## 6. Cost and checks

For midpoint trees the [physical packing bound](merge-fusion.md#2-the-two-trees)
and [compact packing bound](../recoupling/recoupling-tree.md) still
apply to the respective sides of (1). A pair of uniform circuits
for $A(K)$ and $K$ costing $\widetilde O(m)$ on a cap $m$,
including coherent sizes, clean inverses and precision, would
give a quasilinear tree-basis Fourier transform. For (4) the
physical bound alone would give quasilinear RSK and rotated
Fourier output. The two sufficient conditions leave open the
unrestricted physical implementation. Expanding the ordinary
frames in the definition of $A$ already uses Fourier transforms.

The [dense checks](../../../tests/test_merge_telescope.py) compare
a general complex compact sweep with the physical sweep, test
(4) against independently reconstructed root edges through five
letters, and check subword actions and the unmatched sign. The
[reference](../../../experiments/merge_telescope.py) uses only
multiplicity-free sizes for these numerical checks. The cancellation
proof permits arbitrary multiplicity.
