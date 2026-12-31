# Joining two passes and trimming a block of rows

The [joint recursion](joint-seed.md) can run with *different*
exterior shapes. There is a useful way to cut it on a peak made
of broad, separated plateaus. After an ordinary inverse rectangle
and one reversed inverse rectangle, the continuing V preparation
has lost a block of $h$ rows. A second H preparation has just $h$
short and $h$ almost full steps, and its **final** diagram is
exactly rounded. Joining these H steps before converting either
one avoids a call at an unrounded intermediate endpoint.

This is a conditional result for a family of V seeds. It uses
[physical Bell preparation](physical-bell.md),
[collective reset](collective-reset.md), and the
[mixed preparation](mixed-closure.md). The starting peak condition matters.
We do not assume an arbitrary peak can be changed to this family
within the budget.

## 1. The family and public parameters

Put $p=\lceil K^{1-\gamma}\rceil$, with
$0<\gamma<\delta/12$ for a common Bell and reset saving
$0<\delta\le1/2$. Take a public $G=O(K^{a\gamma})$ for
$0<a<1/13$ and a block height $h$ with $Gh=O(K)$.
Consider V tails of $p$ steps (padding by zeros is allowed) in
rank $q_0=Gh$. Their starting diagrams and paths are arbitrary.
The final diagram has constant length in each block of $h$ rows,
with successive lengths differing by at least $2Gp$. Width is
$O(K)$. Lengths in this note include zero padding to the stated
rank.

After $j$ rounds the current rank is $q=(G-j)h$. Write $T$ for
an ideal diagram, with these block and gap conditions, and
$u:\mu\to\lambda$ for the current V problem. Maintain
$$
        |\lambda_i-T_i|\le jp,\qquad
        \lambda_i-p\le\mu_i\le\lambda_i .
$$
Initially $T=\lambda$. We always retain the current endpoints
as controls of this seed. Use
$$
 A=T_1+(j+1)p,\qquad
 R_i=T_{i+h}+jp\quad(1\le i\le q-h).
$$
If $\rho^*$ is written below, it denotes the rotated complement
in the **fixed** $A$ by $q$ frame. In particular $R$ is padded by
$h$ zeros before taking $R^*$. The gap implies
$\lambda_{i+h}\le R_i\le\lambda_i$. In column coordinates this
says $0\le\lambda'_l-R'_l\le h$. Primes denote transpose.
Choose a known H path $w:R\to\lambda$ of $h$ steps, using the
column heights $\min(\lambda'_l,R'_l+d)$ after $d$ steps.
Their monotonicity proves legality at every step.

The deficit of the reference from full H steps satisfies
$$
 Ah-(|\lambda|-|R|)
   =\sum_{i\le h}(A-\lambda_i)+\sum_{i\le q-h}(R_i-\lambda_{i+h})
   \le (2j+1)pq.                                                \tag{1}
$$
The same estimate up to $ph$ holds in width $A+p$. In particular
the reference has a short description in terms of holes even if
its area is comparable to $Kh$.

## 2. The two rectangles

Write $X(v,H)=G^\dagger|v,H\rangle$ for a closed grid with signed
Pieri chains. A pair of superscripted paths in this section uses
complement on vertices and reversal of the path order. The second
inverse below is a single operation.

1. Target $X(h_V(\mu)u,h_H(R)w)$, with $A$ V prefix slots
   and $q-h$ H prefix slots. Invert the $p$ by $h$ southeast
   rectangle with outputs $u,w$. Keep its hits $C_1$ and the
   incoming V and H chains $b:\kappa\to R$, $c:\kappa\to\mu$.
2. The joint child required by [the split and reversal](joint-seed.md#2-splitting-the-child-and-bending-both-legs)
   is
   $$
       X(h_V(R^*)b^*,h_H(\mu^*)c^*).
   $$
   Each reversed tail ends at $\kappa^*$. Let $F$ be the first
   $q-h$ rows of $\mu^*$ and write $h_H(\mu^*)=h_H(F)D$.
   The $h$ steps of $D$ add the remaining rows, each of length
   at most $(2j+2)p$. Invert the $p$ by **$2h$** rectangle
   with outputs $b^*,Dc^*$ and exteriors $F,R^*$. Keep the
   hits $C_2$. Its two incoming paths are
   $$
           v:\alpha\longrightarrow F,\qquad
           \chi c_2:\alpha\longrightarrow R^*                 \tag{2}
   $$
   of V and H types respectively. Here $\chi$ is the first
   $h$ H steps.
3. Recurse **only on $v$** in rank $q-h$. The other subproblem
   is the single H preparation of $\chi c_2$ in §3.

The second rectangle may equivalently be inverted as the last $h$
columns followed by the preceding $h$ columns. The second operation
then acts on the continuing V path and $D$. Joining $\chi$ to $c_2$
leaves no copy of their shared endpoint. In particular we never
request a conversion at that endpoint.

For the recursive call take
$$
       T^{\rm new}_i=A-T_{q+1-i}\quad(1\le i\le q-h).
$$
Its plateau gaps are the old ones in reverse order, omitting the
first plateau. Also $|F_i-T^{\rm new}_i|\le(j+1)p$.
The old rank has decreased by $h$ and the number of steps is
unchanged. Growth of the ideal width is at most $(j+1)p$ per
round, hence $O(G^2p)=O(K)$ in total. Rank zero is the empty
preparation. The formulas also work with $q=h$ and $R$ empty.

## 3. What the short and almost full steps require

The H task consumes $\chi c_2$ in (2) and makes
$$
             X(h_V(R^*),h_H(\alpha)\chi c_2)
$$
in an $A$ by $(q+h)$ array with the H prefix padded to $q-h$.
We retain $\alpha,R^*$ temporarily. Let $|\chi|,|c_2|$ count
added boxes. Each H length of $D$ or $c^*$ loses at most $p$
in the second inversion, and each length of $w$ lost at most $p$
in the first. Consequently
$$
       |\chi|\le (2j+2)ph,\qquad
       Ah-|c_2|\le(2j+1)pq+2ph .                              \tag{3}
$$
The transposed V problem thus has total mass of positive steps
and holes $O(KGp)$.

Here there is an explicit common lower anchor for the positive
and negative parts. Delete the first $h$ rows of $R^*$, all of
which have length $A$, and call the result $Z$. In the
transposed coordinates $(R^*)'=Z'+(h^A)$ with zero padding.
For $1\le i\le q-h$ we have
$$
 Z_i=A-T_{q+1-i}-jp,\qquad
 Z_i\le F_i\le Z_i+(2j+1)p,\qquad
 F_i-p\le\alpha_i\le F_i .
$$
Thus $P=((Z_i-p)_+)^\prime$ is contained in both $\alpha'$
and $Z'$. Both differences have size $O(KGp)$.
$P,Z'$ each have at most $G$ positive plateaus. These facts
are uniform even when $\alpha$ is entangled with the hits.
They allow the mixed preparation to be closed by short known
paths at its two ends. They do not imply that the intermediate
shape between $\chi$ and $c_2$ is rounded.

## 4. Reconstructing the physical state

Prepare the V state $X(h_V(\alpha)v,h_H(F))$ with $A$ prefix
rows in rank $q-h$, and the H state of §3. On their common
$A$ by $q-h$ prefix perform the
[transfer joining northwest indices](joint-seed.md#3-joining-the-northwest-indices).
Clear $\alpha$ against the highest counts during the transfer.
With $C_2$ this is the desired child. The proof of the transfer
only uses equality of the **northwest** shape $\alpha$ and the
two highest prefix labels. Neither equality of the two exterior
shapes nor a stored intermediate corner is needed.

Read $\kappa^*$ from the resulting child by a reset and its inverse,
then split the child's indices. Since $\kappa^*$ fits in the $A$
by $q$ frame, vacuum removal gives the two states with chains
$$
 (h_V(R^*)b^*,h_H(\kappa^*)),\qquad
 (h_V(\kappa^*),h_H(\mu^*)c^*).
$$
Apply [normalized reversal](physical-bell.md#the-phase-of-the-reversed-tensor)
to the first state and its signed transpose version to the second.
These use the same $A$ by $q$ frame. In the first result $h_H(R)$
has $h$ final empty steps. In the second $h_H(\kappa)$ has $h$
empty steps just before $c$ since $\kappa\subseteq R$. Remove
these vacuum columns in both states. The resulting chains are
$$
       (h_V(\kappa)b,h_H(R)),\qquad
       (h_V(\mu),h_H(\kappa)c).
$$
The sign rule of the [joint recursion](joint-seed.md#2-splitting-the-child-and-bending-both-legs)
applies directly. The two reversal phases are products of
$(-1)^{\binom l2}$ over the respective step lengths $l$.
The chain phases for both signed transposes can be applied on
$b,c$ before consuming them. The site parities act on the physical
tables. Join the northwest indices again, clearing $\kappa$.
With $C_1$ this gives $X(h_V(\mu)u,h_H(R)w)$.

Use a row reset to change the H reference to highest, as in the
[one-path reduction](joint-seed.md#4-from-two-paths-to-one).
Its independent reference is $X(h_V(\lambda),h_H(R)w)$.
After signed transposition, apply the [hole identity](joint-seed.md#8-full-plateau-count-with-nearly-full-and-nearly-empty-columns)
on all the steps of $w$ in rank $A+p$. The starting anchor is
a complement of $R'$ with at most $G+1$ positive plateaus, and
(1) bounds the hole mass by $O(KGp)$. The one-path preparation
from a rounded endpoint therefore suffices to clear the reference.
Only the original endpoint controls survive. Margin controls
at either inverse grid erase against returned lengths plus hits.
All calls may use inverse-polynomial shares of the error and the
usual ideal-image hybrid with references. The V child is never
inverted to erase workspace.

## 5. The power budget

Each $T$ has at most $G$ positive lengths. Every diagram within
$O(KGp)$ edits of one with $O(G)$ plateaus has
$O(G+G\sqrt{Kp})$ corners by the
[plateau estimate](rectangle-mass.md#5-open-growth-near-a-diagram-with-few-plateaus).
This controls both inverse grids. For the first, a step of $w$
is the columnwise minimum of two diagrams within $O(KGp)$ edits
of rounded diagrams, adding a common shift to one set of column
heights. The minimum of the two shifted rounded lists has at
most the sum of their plateau counts. Every exposed vertex above
the prescribed boundary is within $Kp$ further deletions by
the reverse row sweep. In particular all vertices of $c$ have
this bound. Rotation preserves edit distances and changes the
plateau count by at most one. The other steps in $D$ are
truncations of $\mu^*$. Applying the same argument to $Dc^*$
gives the second grid bound. These estimates concern ideal
support, so overflow flags in compact layouts have zero ideal
amplitude.

With $Gh=O(K)$ all $G$ rounds together cost
$\widetilde O(Kp(G+G\sqrt{Kp})+GK^2)$ for the open grids and
layout. The [mixed preparation](mixed-closure.md) for §3 needs
a constant number of rounded one-path preparations of mass
$M=O(KGp)$ with $O(G)$ plateaus, plus
$\widetilde O(K^{3-2\gamma})$ per round. Use the packed
[boxed estimate](joint-seed.md#4-from-two-paths-to-one) with the
original reference segmentation at parameter $\gamma$.
It gives a total for all preparations and resets of
$$
 \widetilde O\left(
    G K^{3-2\gamma}+G^2 K^{3-\delta}
    +G^2 \sqrt K (KGp)^{5/4}
    +G K^{1/3}(KGp)^{4/3}\right).                            \tag{4}
$$
The last two exponents are $3-(5-13a)\gamma/4$ and
$3-(4-7a)\gamma/3$. The open grids have leading exponent
$3-(3/2-a)\gamma$. All beat $K^2p$ by a fixed power when
$a<1/13$. This gives a conditional power saving on the stated
family, already within the range of the earlier one-path result.
The gain here is the identity merging the two H outputs at the
rounded endpoint. Its current generic cost does not extend the
range of the [joint bound](joint-seed.md#4-from-two-paths-to-one).
In particular, applying (4) with $G$ of order $K/p$ would not
provide any saving. The hypotheses on the initial peak are
stronger than rounding arbitrary row lengths to a lattice.

The [geometry checks](../../../tests/test_pass_fusion.py) verify
the interlacing of the auxiliary H reference, the deficit,
rank decrease and the common lower anchor on perturbed profiles.
The [signed contractions](../../../experiments/fused_paths.py)
evaluate the two inversions, both joins, both bends and the removal
of the intervening vacuum columns. [Full-column tests](../../../tests/test_fused_paths.py)
compare against the direct inverse, including unequal anchors
and both possible intermediate paths for fixed endpoints.
They use dense ideal index transfers to check the identities.
