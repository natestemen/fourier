# Balancing both scattering trees

There is a second way to collect the threshold pulses in the
[balanced merge](frame-tree.md). Balance the tree of **values** as
well as the tree of positions. Each new operation has one diagonal
hit count and one *central* transposition sum, all of whose swap
weights are one. The sum of input lengths over the entire network
is at most $n\lceil\log_2 n\rceil^2$ for midpoint trees.

The price is an unknown basis rotation on **each** Young index.
Even so, a fast implementation would give reversible RSK in both
directions, a Fourier transform in rotated bases, and a clean
exchange of hidden indices. These conclusions need no algorithm
for either rotation. A conversion to the ordinary Young basis and
a fast implementation of the central scattering gate remain open.
The [rectangular sector circuit](merge-hahn.md) and the
[ten-channel obstruction](merge-algebra.md) describe where the
one-particle construction applies.

## 1. One scattering gate on a permutation of size m

Cut the positions into successive lists $A,B$ and the values
into successive lists $C,D$. Either margin can be unbalanced.
For a permutation $w$ mapping positions to values put
$$
   H(w)=|B\cap w^{-1}(D)|,\quad
   K=\sum_{i<j}R_{ij},\qquad
   (K_0)_{vw}=[H(v)=H(w)]K_{vw}.
$$
Here $R$ swaps positions. The target $J_{m,|A|,|C|}(g)$ takes the
incoming amplitude $v$ to the outgoing amplitude $z$ for
$$
 i\tau\partial_\tau\psi=(\tau H+gK)\psi,\qquad
 \psi\sim
 \begin{cases}
    e^{-i\tau H}\tau^{-igK_0}v & \tau\to\infty,\\
    \tau^{-igK}z & \tau\downarrow0 .
 \end{cases}                                                     \tag{1}
$$
Use the identity when a margin vanishes. The gate commutes with
permutations inside either position child and inside either value
child. Its nonresonant swaps change $H$ by exactly one. The
primitive and tail bounds of [the one-tree proof](frame-tree.md#1-the-target-on-two-lists)
apply with low error at most $m\tau$.

For a set $I$ let $K_I$ be its transposition sum, using right
actions on positions and left actions on values. Let $K_{\rm cells}$
sum within each of the four intersections of the two cuts, defined
column by column in the input permutation. Inclusion and exclusion
of edges gives
$$
                  K_0=K_A+K_B+K_C+K_D-K_{\rm cells}.               \tag{2}
$$
The last summand is invariant under all four child groups, so the
five terms commute. Its spectrum is integral by freezing the four
position sets and value sets, then taking the four central sums on
those permutations. The other four terms and $K$ also have integer
spectra by the content rule. Equation (2) explains the high-time
reference when more than two values of the hit count occur.
Subtracting $K_A+K_B$ simultaneously from $K,K_0$ leaves (1)
unchanged since it commutes with $H,K,K_0$. In this description
the low coupling swaps across the position split. Its resonant
part swaps across this split within one of $C,D$.

## 2. The two trees

Choose ordered binary trees $\mathcal P,\mathcal V$ on consecutive
positions and values, respectively. For each pair of internal nodes
$I$ in $\mathcal P$ and $J$ in $\mathcal V$, act only on positions in
$I$ currently carrying a value in $J$. Standardize these positions and
values in increasing order. Use (1) on their permutation with the two
cuts induced by the children of $I,J$, then undo standardization.
Process position nodes in postorder, and within each position node
process value nodes in postorder. Write $W_{\mathcal P,\mathcal V}$
for this product and $c$ for a left comb. Then
$$
 \begin{split}
 W_{c,c}&=F^\dagger\Delta_g F_n(-\pi g),\\
 W_{\mathcal P,\mathcal V}
    &= W_{\mathcal P,c}\, W_{c,c}^\dagger\, W_{c,\mathcal V}
      =Z^R_{\mathcal P}Z^L_{\mathcal V} W_{c,c}.                 \tag{3}
 \end{split}
$$
The right convolution $Z^R$ commutes with all value actions.
The left convolution $Z^L$ commutes with all position actions.
The value-first schedule gives exactly the same product.

**Proof.** Assign distinct postorder numbers $h,k=1,\dots,n-1$ to
internal nodes of the two trees. Let $B_h,D_k$ denote their right
children. In the [flat assignment problem](frame-geometric.md#2-why-one-can-move-the-sites)
choose ordered proof sites
$$
       x_i=\sum_{h:i\in B_h}M^{nh},\qquad
       y_a=\sum_{k:a\in D_k}M^k,\qquad g\log M\in4\pi\mathbb Z .
$$
An edge swapping positions $i,j$ has frequency with magnitude
$|(x_j-x_i)(y_{w(j)}-y_{w(i)})|$. Its leading power $nh+k$
is determined by the least common ancestors of the two positions
and the two values. The corresponding coefficient of the assignment
cost is $|B_h\cap w^{-1}(D_k)|$. In particular it is exactly
the hit count at that pair of nodes.

Use the [separated windows](frame-tree.md#3-separating-position-scales-without-changing-the-carrier)
at $\tau=M^{nh+k}t$. Higher frequencies vanish after integration,
lower frequencies contribute stationary swaps in the interaction
frame, and the new edges oscillate by the difference of hit counts.
At fixed $n,g$ the discarded error per window tends to zero by
the same $O_{n,g}((1+\log M)/\sqrt M)$ bound.

To identify the remaining operator, the completed position nodes
combine into central sums on the two position children and on
disjoint maximal completed subtrees. They commute with the hit
count and the current cross-position swaps, by invariance under
permutation within either position child. The previously completed
value nodes *inside* the current value node supply precisely the
resonant cross-position swaps in (2). All other completed value
nodes in this position round are disjoint from the current value
interval. Their cross-position sums commute with the current
operation and each other after grouping by maximal completed
subtree. These last sums have integer spectra by fixing the
positions of their values and subtracting two child centers from
the corresponding full center. Hence all commuting exterior
terms have trivial endpoint phases on the chosen subsequence.
After dropping them, (2) identifies the remaining window with
(1). This proves the limit without charging any large proof site
to the circuit.

For each finite $M$, move first the positions from comb sites to
the chosen position sites, then the values from comb sites to
the chosen value sites. Flatness factors the two changes into
commuting right and left transports, each independent of the
other profile. Taking the limits gives (3), using the
[comb identity](frame-geometric.md#1-a-two-pulse-target).
Changing the first comb site from $1$ to $0$ contributes vanishing
logarithmic gap changes. Finally, two operations incomparable in
the product order commute. When an interval on one axis is
disjoint, the two sets of active edges are disjoint and preserved.
For nested intervals in opposite orders, the larger position
node acts invariantly under permutations in the smaller one,
and the larger value node acts invariantly under permutations
in the smaller one. More explicitly, fix the positions in the
smaller position interval carrying a value of the larger value
interval, and the values in the smaller value interval carried
in the larger position interval. Both sets are preserved. One
operation is then a matrix of position permutations on the first
set, the other a matrix of value permutations on the second.
The coefficient of each position permutation can depend on the
value-child membership of these letters, but is unchanged by any
permutation of the second set, since that set lies in a single
value child. This follows from the value symmetries of (1).
The analogous statement for the coefficient of each value
permutation follows from the position symmetries. The two
permutation actions themselves commute. This also proves the schedule assertion.

For midpoint trees one can use pairs of levels, both processed
bottom up. The active permutations at a pair of levels have
total length at most $n$ in every branch, since each graph edge
belongs to at most one active pair. Group the records by both
nodes with reversible sorting. Keep sorted position and value
lists, the two child margins and the standardized permutation.
The first three are unchanged by the operation. Invert the
packing on the resulting permutation to erase them. For length
caps $b=1,2,4,\ldots,2^{\lceil\log_2 n\rceil}$, reserve at most
$2n/b$ slots for lengths in $(b/2,b]$, using zero padding.
The same count and packing works in superposition. Empty pairs
need no explicit records. A uniform gate family with cost
$\widetilde O(b^\rho)$ on a slot including coherent lengths and
cuts gives total $\widetilde O(n^\rho)$ for $\rho\ge1$.
Both the polylogarithmic-precision overhead and the ordered-list
work are included. This does not supply the fast gate.

## 3. Why both rotations still allow RSK

We need one more exact identity at finite $g$. At a value-root cut
$C,D$, define $A_\pi=W^\dagger L_\pi W$. For $\pi$ supported on $C$,
$A_\pi$ acts on the ordered subword of values in $C$ just as the
smaller conjugated action with the value subtree at $C$.
The position tree of that subword may be chosen freely.
The same statement holds for $D$.

Indeed use the value-first schedule. The operations at the value
root commute with $L_\pi$ by invariance under permutations within
$C$. The descendants in $D$ act disjointly. The remaining operations
are the smaller grid restricted to the positions carrying $C$,
with single-child nodes suppressed. This position tree may depend
on the incoming word. Equation (3) cancels it exactly from the
conjugated action.

For $g$ sufficiently large let $\widehat W$ denote (3) with the final
Hecke transform replaced by signed RSK. The
[crystal estimate](../reductions/hecke-crystal.md) gives
$\|W-\widehat W\|\le\eta=8\binom{n+1}2e^{-\pi g}$. For some
unitaries $U_\lambda,V_\lambda$ including the phases,
$$
 \widehat W |w(P,Q)\rangle
     =F^\dagger\big(U_\lambda|P\rangle\otimes V_\lambda|Q\rangle\big).
                                                                    \tag{4}
$$
In particular the ideal conjugated action $\widehat A_\pi$ acts
only on the insertion tableau, by
$U_\lambda^\dagger \rho_\lambda(\pi)U_\lambda$. The subword
identity for these ideal actions is accurate to $4\eta$ for
**every** permutation of the child, by comparing at the two sizes.
We do not assume that the limiting gauges converge as $g$ grows.

Use the [equal-half rectangle construction](../reductions/hecke-carrier.md#5-iterating-on-the-remaining-subword)
at size $2N$, with $N$ a power of two, and identical value
subtrees on both halves. For rectangle $B$ of area $N$, fixed
tableau $I$ and column reading $D_B$, the input words are
$$
          w(I,D_B)\oplus w(P,Q),\qquad |P|=N,\quad
                   \ell(\lambda)\le\operatorname{height}(B).
$$
Let $h$ exchange the halves. We claim that on these inputs
$\widehat A_h$ is within $O(\eta)$ of an isometry of the form
$$
           |w(I,D_B)\oplus w(P,Q)\rangle
             \longmapsto
             \sum_S c_{\lambda,S}|w(PS,D_B\mid Q)\rangle .         \tag{5}
$$
In particular $P$ is the **original** tableau in the first
$N$ labels. There is no remaining rotation on this display.

To see this, call the input embedding $J$ and let the source
action be the smaller ideal action on $P$. The subword identity
for the last half makes $J$ a $4\eta$-approximate intertwiner.
Because $\widehat A_h$ exactly exchanges the two half actions,
the map $\widehat A_h J$ then intertwines the source with the
first-half subword action up to $8\eta$ uniformly in the group.
For the first half this action in word coordinates applies the
smaller ideal action to the prefix of the insertion tableau,
preserving the rest and the recording tableau. This follows from
restriction to initial values and Knuth equivalence on inverse
words, as in [the rectangle proof](../reductions/hecke-carrier.md#5-iterating-on-the-remaining-subword).
The two smaller actions have exactly the same gauge by choice
of subtrees.

Average the map over this group action on both sides in the proof
only. It changes by at most $8\eta$ in operator norm. Its polar
isometry changes by at most another $8\eta$ since all singular
values are within $8\eta$ of one. Both operations preserve the
overall shape $B+\lambda$ and keep the recording label
$D_B\mid Q$ passive. Indeed $\widehat A_h$ acts only on
insertion labels, and the horizontal concatenation of the
input tableaux has this shape and recording label. Schur's
lemma on each allowed prefix copy now gives (5). This averaging
argument avoids multiplying any approximation error by the irrep
dimension.

The [display and replacement](../reductions/hecke-carrier.md#4-replacing-the-exposed-columns-without-disturbing-the-tail)
use only (5). They expose the first rectangle-width columns
of $P$, replace them with the canonical ones, and reverse the
action on its image. Doubling the width and padding as in that
proof recovers RSK and its inverse with $O(\log N)$ tree calls.
Taking $\eta$ and the tree errors to be sufficiently small shares
of $\epsilon/\log(2N)$ suffices. Neither rotated basis ever needs
to be computed to perform this classical bijection.

## 4. Scope of the resulting transform

With RSK available, applying the tree adjoint followed by RSK
realizes $(U^\dagger\otimes V^\dagger)F$ up to the target
precision, with shape labels copied as needed. On equal shapes
this gives the exact [hidden left exchange](frame-resource.md)
in the ideal limit by swapping the two displayed first indices
and reversing. Both unitaries cancel.

To use mutually conjugate bases on the two indices, first apply
the [permutation split](frame-anchor.md#2-turning-the-comparison-into-an-embedding)
$b_{ij}\mapsto d^{-1/2}\sum_k b_{ik}\otimes b_{jk}$. Apply the
rotated transform to the first output and its gatewise conjugate
to the second. The two second-index registers then hold
$d^{-1/2}\sum_k V^\dagger|k\rangle\otimes V^T|k\rangle$,
the standard equal-tableau Bell state. Erasing it with
[paired tableau preparation](../growth/sparse-tableau.md) gives
the full $(U^\dagger\otimes U^T)F$. This remains a different
basis convention from the required Young orthogonal output.
Alternatively, [maximal-shape loading](merge-gauge.md#6-a-second-use-of-maximal-shape-loading)
on a public family would suffice to fix the gauge via the
hidden exchange. The rotated transform already gives the shape
for [calibration](word-roof.md#6-a-different-pair-of-targets-for-the-full-transform),
so this route needs no character preparation. A direct way to
fix the gauge from (1) is open.

The [simulator](../../../experiments/merge_fusion.py) integrates
each cell after diagonalizing its resonant blocks. The
[checks](../../../tests/test_merge_fusion.py) cover the two
schedules, the factorization (3), and child actions in permutation
coordinates through $S_4$. They also test unbalanced cell margins.
They do not certify a gate count or a large-coupling implementation.
