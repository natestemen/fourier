# Local LR copies and the support of the square profile

Consider the [paired LR transform (5a)](color-kernel.md#removing-the-remaining-indices-inside-each-color).
There are two useful simplifications.

* It suffices to output **one ordinary LR copy per node** in two
  balanced binary trees. All recoupling outside this task fits the
  reconstruction budget. On the balanced staircase the root
  couplings themselves are deterministic.
* At the profile where every color has exactly $t^2$ edges, the
  descent has **full rank onto the entire product of squares**.
  Even exact squares at every leaf allow an intermediate V label
  at distance $\Theta(m)$ from a determinant, with exponentially
  many independent coefficients. The proof gives a triangular
  minor of the actual transform, with explicit diagonal.

Full rank is an exact support statement. The
[small overlap](color-overlap.md) of this profile still permits
discarding the entire block at suitable approximation tolerances.
The local changes of register below do not synthesize the joint
amplitudes on the other profiles.

## 1. Balanced tree coordinates

After moving whole color intervals to chronological order by
the two straight Young actions, place a binary tree over the
intervals. Split lists of colors into two nearly equal parts
recursively. Use the same tree for $[\alpha]$ and $[\beta]$,
with shared leaf shapes $\nu_j$ and independent internal labels.
Empty children have empty shape. An internal node of type $\rho$
with children $\sigma,\tau$ has the physical copy register
$$
  \frac{1}{\sqrt{d_\tau}}\sum_b |b\rangle\,I|b\rangle,
  \qquad I:[\tau]\longrightarrow[\rho/\sigma].
$$
Skew extraction suffices to construct the encoding recursively.

1. Cut a straight tableau of shape $\rho$ after $|\sigma|$ letters.
   Its prefix supplies $\sigma$ and the first child tableau.
2. Extract the carrier of the remaining straight interval, now a
   skew word from $\sigma$ to $\rho$. Keep the indicated copy
   register at the parent. Send its extracted type $\tau$ and
   index to the second child.
3. Recurse on the two **straight** words. No parent copy must
   implement a controlled action on its descendants.

Apply this to the two indices of the vectorized matrix in (5).
The resulting leaf indices in any color are a normalized identity
pair by the diagonal stabilizer. They factor from the other data
conditional on their common shape. Equivalently, start with the
two physical copy encodings in (5a), one on each side. Each leaf
index is then paired with the corresponding reference index in
that encoding. These pairs can be removed or installed locally.
For example, for a real straight representation, prepare an
arbitrary known tableau at the specified type and apply
[carrier extraction](band-routing.md#1-interfaces-and-reseeding)
for the entire group. There is one identity copy, so clearing
the known index leaves exactly the normalized identity pair
in the real convention. Use a consistent phase convention for
extraction and its adjoint. Reversing the procedure implements
the map from the local copy registers to (5a). It preserves
all coherent amplitudes, including between different label trees.

For a rectangular root $\rho$, $\tau$ is the rotated complement
of $\sigma$, with multiplicity one. In the suffix tableau rotate
the boxes by a half-turn and reverse their numbering. This
intertwines the suffix action with the straight action after
conjugating the permutation by slot reversal, since successive
axial distances are preserved. Apply the straight action of that
reversal to obtain an ordinary child index. Taking this map as
the root gauge dispenses with the root copy register.

At each depth the disjoint intervals have total length at most $m$
on each side. A node of length $b$ costs
$\widetilde O(b^{3/2}+K^{1/3}b^{4/3})$ in extraction work by
[boxed routing](boxed.md). Bucket the coherent lengths by
[dyadic capacity](wreath.md#one-bucket-at-a-time), reserving at
most $\min(k,\lfloor 2m/b\rfloor)$ slots of dyadic capacity $b$
per bucket, apart from empty words. The total per depth is
$\widetilde O(m^{3/2}+K^{1/3}m^{4/3}+kK^2)$ including layout.
A logarithmic number of depths preserves this estimate. On the
staircase, $K=q=kt$, $m=kt^2$, this is
$\widetilde O(k^{5/3}t^3+kq^2)$. It avoids a repeated charge for
recoupling the whole mass at every chronological cut.

## 2. An invertible block of the actual descent

Let $L_k=((kt)^t,((k-1)t)^t,\ldots,t^t)$ and $L_0=\varnothing$.
Use the peak $L_k$, anchor $L_{k-1}$ and the shortest H reference
of $t$ full strips. For now take **arbitrary singleton V slots**,
with no fixed carrier. Put $s=t^2$, $Q=(t^t)$ and $m=ks$.
Project the output of the colored descent onto exactly $s$ hits
in each color, retaining the original V names and H run labels.
We obtain an invertible intertwiner
$$
 A_k:\quad [L_k/L_{k-1}]\ \xrightarrow{\ \sim\ }\
    \operatorname{Ind}_{S_s^k}^{S_m}([Q]^{\boxtimes k}).        \tag{1}
$$
Here $\sim$ means an invertible linear map. No claim of unitarity
or of a lower bound on the smallest singular value is needed.

First bound the image from above. With $h$ colors remaining,
the current H carrier is $((ht)^t)$. At the minimum $s$ hits
the surviving H type is $(((h-1)t)^t)$, as it must fit both
the original rectangle and the current anchor of width
$(h-1)t$. Rectangular duality forces the hit type $Q$.
The residual H strips all have maximum width, so the valley is
$L_{h-2}$ when $h\ge2$. Turning returns the same problem with
one fewer color, as in [the equal-count argument](color-overlap.md#4-equal-counts-through-many-passes).
At $h=1$ the whole terminal hit type is $Q$.
On a fixed set of hit V names, the H label consists of $t$
runs each of size $t$. The type $Q$ has just one such trivial
run line. Equivalently, in (5a) all the H restrictions to these
successive squares have multiplicity one. Varying the allocation
of V names therefore gives at most the right side of (1).
Its dimension is $m!d_Q^k/(s!)^k$, exactly the dimension of
the left side by the $k$ disconnected squares.

### A nonzero pivot for every input word

Invert the last H strip first, scanning V slots in decreasing
current order. Omit slots already consumed by later strips.
If the current corner is $F$ and the H strip is full, the
other end of this strip is $R=(F_2,F_3,\ldots)$.
The V path removes a box from row $r$ of $F$, giving $B$.
The choice in the table keeps the H strip full on $B$.

| Row removed | Choice | Local amplitude |
| --- | --- | ---: |
| $r=1$ | hit, forced | $1$ |
| $r>1$ | no hit | $-\sqrt{(d-1)/d}$, where $d=F_1-F_r+r$ |

Indeed the old corner is necessarily $C=(B_2,B_3,\ldots)$
for this choice. For $r=1$ we have $C=R$ and the H length
drops by one. Otherwise it is unchanged and the surviving V
step from $C$ to $R$ adds in row $r-1$. To check the coefficient
in the [mixed cell](open-window.md#1-an-exact-change-of-the-two-boundary-bases),
use poles $x_i=B_i+1-i$ and nodes $y_i=R_i-i$, with the usual
zero padding. All $y_i=x_{i+1}$ cancel except possibly
$i=r-1$ for $r>1$. In the latter case the free poles are
$F_1,F_r-r$, with one node $F_r-r+1$. The selected bottom
pole and finite node give the displayed negative entry of the
two-dimensional interlacing matrix. In particular $d\ge2$.
If $r=1$ just the star is left. A previously consumed V slot
has zero length and contributes the identity.

This choice emits the labels in the top row of the current
skew word and deletes that row from every shape of the chain.
Repeating for the $t$ H strips emits the original first $t$ rows
in order, each with $t$ labels. The residual chain is turned
and its surviving slots are reversed. Repeat the same construction
at the next color, down to the empty anchor. Call the resulting
bit string the pivot for this input word. The bit order records
each inverse strip scan in order, with a one for a hit. Retain
zero placeholders or delete consumed positions consistently.
At each step the hit labels specify the positions of the deleted
top row. Undoing the turns and reinserting these rows in reverse
order recovers the original word uniquely.

Order the input columns and their selected output rows by these
pivot strings. At the first deviation from the prescribed history
a one must replace a zero. In fact a required hit was forced,
and a no-hit preserving full width has a unique old corner.
The remaining bits cannot change the first deviation. Thus the
minor is lower triangular and the diagonal entry is exactly the
product of the displayed local amplitudes. Relabeling the H runs
back to their original names and reversing survivors introduce
no signs for singleton V and positive H. This proves injectivity,
hence (1).

## 3. How wide can the middle label be?

Now require the balanced V carrier $\beta=((2t)^{q/2})$.
By equivariance, (1) is invertible on each multiplicity space
separately. In particular the equal-color-count component of
(5a) has full linear rank on **all** the paired LR coordinates
with $\nu_j=Q$. This holds for the actual descent including its
phases. A list of allowed abstract LR types alone would not show it.

For the H tree even an approximate square profile gives a constraint.
For a node with $r$ leaves and H label $\delta$, pad to $t$ parts.
Then
$$
   \|\delta-((rt)^t)\|_1\ \le\
                   \sum_{j\ \mathrm{in\ node}}\|\nu_j-Q\|_1 . \tag{2}
$$
In fact a constituent $\delta$ is dominated by the rowwise sum
of the leaf shapes. Taking maximum positive excess of initial
partial sums over the constant $rt$ gives the bound on positive
parts. Total size is fixed, so the same argument bounds the full
$\ell^1$ norm as claimed.

The V tree behaves differently. Transpose it to rank $2t$, and
let $W=S_Q(\mathbb C^{2t})$. At the chronological half cut
take $L=k/2$ leaves per side. The paired root is the determinant
of exponent $q/2$. The left label $\rho$ may be **any** constituent
of $W^{\otimes L}$ since $W$ is self-dual up to $\det^t$.
If $a_\rho$ is its multiplicity, the two subtrees together give
$a_\rho^2$ independent coordinates with this label. For instance
the rowwise sum $((q/2)^t)$ occurs with multiplicity one. Its
distance from $((q/4)^{2t})$ is $m/2$.

Even a macroscopic displacement need not imply a small rank.
Take $8\mid k$. Couple $k/4$ leaves to their rowwise sum and
the other $k/4$ to $\det^{q/8}$. This yields the label
$$
 \rho=((3q/8)^t,(q/8)^t),\qquad
 \|\rho-((q/4)^{2t})\|_1=m/4 .
$$
Each half has at least the determinant multiplicity for $k/4$
squares. Consequently $a_\rho^2\ge\exp((\gamma/2-o(1))m)$ by
[the square dimension estimate](color-rank.md#2-a-common-high-dimensional-subspace-for-all-color-bases),
with $\gamma=\frac92\log 3-6\log 2$ in the same asymptotic regime.
Thus (2) has no counterpart forcing approximate determinants
on both sides from near-square leaves. Any truncation for the
V side must control amplitudes or use other restrictions.
The full-rank block itself has small norm by
[the first-count and multiple-pass bounds](color-overlap.md).

The [tests](../../../tests/test_color_tree.py) evaluate the
triangular minors using the signed cells, check their pivots
through successive turns, and verify the middle-label examples
by a separate LR enumeration.
