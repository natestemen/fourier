# Recovering many Clifford directions in one terminal product

The [improved frame schedule](fast-alignment.md) retains the
selectors below and replaces §4 to reduce the call count to
$\widetilde O(p^{2/3})$.

This is a full-space reduction for a **square**, including the
insertion call. It uses an arbitrary unitary mixed basis change
$B_R$ of [the gauge construction](swap-gauge.md). The new ingredient
is an exact formula for the coefficient that survives taking a
terminal spin trace. On a sufficiently spread set of corners it
allows a coherent product on $\Theta(p^{2/3})$ copy axes with
constant calls to the basis change.

At side $p$ even and $m=p^2$, the resulting cost of the physical
swap, including the correction for an arbitrary copy convention, is
$$
 \widetilde O\left(p^{5/6}\left(C_{B_R}+m\right)\right).
$$
Even quasilinear $C_{B_R}$ would give only
$\widetilde O(m^{17/12})$ by this estimate. The result is a
conditional upper bound for the **swap**, not a new QFT exponent.

## 1. The corner directions in a physical register

Use $T$ on $X=V_\beta$, $\beta=(2p-1,\ldots,1)$ with parts stepping
down by two. Let $\widetilde d_j=B_R(I\otimes\gamma_j)B_R^\dagger$
be the axes obtainable with the basic spin exposed. Their ordered
product on any supplied mask costs just two basis changes and
$\widetilde O(m)$ gates. Write $\Xi(v)$ for the copy directions
from [gauge recovery](swap-gauge.md#1-which-axes-must-be-matched),
in the original Cartesian frame. Thus $\Xi(u_l)=\Xi_l$ in the
moment eigenbasis. The terminal identity is
$$
 \widetilde d_m=\sum_{i=0}^{p-1} P_i\Xi(b_i),                 \tag{1}
$$
where $P_i$ tests last content $2i$, and the $b_i$ are the
[square frame](square-frame.md). Indeed conjugate the terminal
formula for $D_m$ by the abstract alignment $G_*$, which fixes
the shifted path projectors and takes $W_l$ to $\Xi_l$. No circuit
for $G_*$ is assumed. All other $\widetilde d_j$ follow from (1)
by conjugation with $T$.

We will prepare a known tableau and average its spin without
disturbing the unknown copy on which $\Xi$ acts. Here is the
register justification. Let $C_a$ be the shifted spin axis at
diagonal box $a$. These anticommute with the $T_i$ by the
[shifted rule](mixed-spin.md#2-a-prefix-compatible-shifted-convention).
The $p$ axes $\mathrm i\Pi_T C_a$ commute with all $T_i$ and
generate the entire commutant by its dimension $2^p$. They are
known, irrespective of the basis of $\Xi$. Order the physical
spin axes with the diagonal ones last, by an oriented permutation
controlled on the path. The parity factor in $\mathrm i\Pi_T C_a$
cancels the Jordan–Wigner prefix on the nondiagonal qubits. Use
one nondiagonal sign, if necessary, to make the permutation proper.
The permutation is implemented by sorting the axes with plane
rotations and sign corrections in $\widetilde O(m)$ gates. Any
path-dependent phase in that change of coordinates cancels on
return. Thus there are $p/2$ explicit copy qubits in an unknown
internal basis. Park the rest of the data, prepare a path of
choice and a Bell purification of the remaining spin, and undo
the reordering. After applying the selected product, reverse
preparation for the clean block. A coefficient belonging to the
algebra of $T$ acts trivially on the copies. On a fixed diagonal
path block its normalized trace on the remaining spin equals
its normalized trace over the whole shifted spin. This is the
trace used below, **leaving $\Xi$ unevaluated**.

## 2. A traced suffix is exactly a wedge

Take any list $I=(i_1,\ldots,i_r)$ of distinct corners. Fill the
last $r$ labels with those corners in that order after a row-order
prefix. Every order is legal because all the selected corners are
independently removable. Let $\Gamma_t=\Xi(b_{i_t})$. The
compression of the increasing product of the last $r$ axes
$\widetilde d_j$ to that tableau, with the normalized spin trace
of §1, is exactly
$$
 \boxed{\displaystyle
 \prod_{a<b}(1-A_{i_a i_b})\
        \Gamma_1\wedge\cdots\wedge\Gamma_r,\qquad
 A_{ij}=\frac{q_{2i}+q_{2j}}{(q_{2i}-q_{2j})^2},
 \quad q_x=x(x+1)/2 .}                                    \tag{2}
$$
Here the wedge is the antisymmetrized Clifford product with
factor $1/r!$. For the empty list use identity. The wedge has
norm $\sqrt{\det G_{II}}$. In particular the prefactor and the
wedge length are distinct.

**Elimination of lower degrees.** Expand the suffix volume $V$
in the Clifford algebra on the span of the $r$ selected directions,
with coefficients in the shifted action algebra. The coefficients
preserve the set of suffix cells. Conjugation by any adjacent
suffix generator negates $V$. Its traced diagonal blocks therefore
change sign on exchanging adjacent cells. To check this last
statement in the seminormal formula write the two-order generator
as $\left(\begin{smallmatrix}g&bv\\bv&h\end{smallmatrix}\right)$,
with $v^2=I$, $b>0$ and $vg=-hv$. Take the upper off-diagonal
block of $TV+VT=0$, multiply on the left by $v$ and trace each
coefficient on the full shifted spin. The two cross terms cancel
by cyclicity and $vg=-hv$. What remains is $b$ times the sum of
the two traced diagonal blocks. This coefficientwise argument
is valid because each coefficient commutes with $\Xi$ and the
path projectors and generator blocks come from the action algebra.

On an order ending in corner $i$, the traced block commutes with
$\Xi(b_i)$ up to sign $(-1)^{r-1}$, by the volume relation with
$\widetilde d_m$. Since all orders agree up to sign, this holds
for every selected direction. The expansion has parity $r$.
In an orthonormal basis of their span, a blade of that parity
has the required sign for an axis exactly when the blade contains
that axis. Thus only the top wedge can survive.

**Top coefficient.** Visit the suffix labels in descending order.
Apply the terminal axis, bring the next unvisited label to the end
by successive adjacent exchanges and repeat, then undo the entire
exchange network. This realizes the desired increasing matrix
product by covariance. The forward network reverses the suffix
in $\binom r2$ exchanges. Expand each shifted generator into
stay and switch terms. To contribute to degree $r$, every one
of the $r$ cells must reach the end at some visit. In particular
each pair must have crossed at least once for its earlier member
to reach the end. The forward budget forces every step to switch.
The resulting reversed path needs every step of the undo network
to switch as well. The known spin factors on these paths cancel
against their adjoints and each pair contributes its squared
switch amplitude $1-A_{ij}$. The ordered top product is exactly
the wedge in (2).

## 3. A coherent orthogonal selector on a sparse group

Set $g=\lceil 4p^{1/3}\rceil$. Split the corners by their index
modulo $g$. In a group of size $r\le\lceil p/g\rceil$, write $B$
for the matrix of selected rows $b_i^T$, $G_0=BB^T$ and
$C=G_0^{-1/2}$. The rows of $Q=CB$ are orthonormal. We claim
that any mask of the corresponding $\Xi$ axes can be applied
coherently with constant basis-change calls.

For rank separation $a$ in the group, $A_{ij}\le1/(2g^2 a^2)$
by $2(q_x+q_y)\le(x+y+1)^2$. Hence $\sum_{i<j} A_{ij}=O(r/g^2)$
and every prefactor in (2) is bounded below by a positive
constant. Also the maximum absolute row sum of $I-G_0$ is
$O(g^{-2})$, since $-G_{ij}=A_{ij}/(1-A_{ij})$. More explicitly
it is at most $4/g^2$ for $g\ge4$. The binomial series implies
$\max_i\sum_j|C_{ij}|\le(1-4/g^2)^{-1/2}$. The product of
these row norms over any subset is $O(1)$ since $r/g^2=O(1)$.

For each requested row $i$ choose an index $j$ coherently with
probabilities proportional to $|C_{ij}|$, inserting its sign.
Reject collisions in the clean block. Order the chosen corners
by the requested row order and use (2) on that exact list.
Attenuate by the product of the selected row norms divided by
the prefactor in (2) and by a single sufficiently large constant.
Undo the choices. By multilinearity the clean block is the
requested orthonormal wedge divided by that constant, since terms
with repeated directions vanish. An orthonormal wedge is exactly
the ordered Clifford product. The normalization is independent of
the mask and the copy state. Exact amplitude adjustment and the
ordinary two-dimensional rotation of [the band argument](corner-swap.md#3-a-simultaneous-exchange-on-one-band)
therefore give a unitary selector, including on superpositions
of different mask sizes.

This uses $O(r^2)$ public weights, pair tests and arithmetic steps.
Preparing each row distribution by a binary tree costs
$\widetilde O(r)$. Computing the prefactor directly from the
selected integer contents requires no indexed table. Computing
the final suffix and parking, preparing and restoring the carrier
cost $\widetilde O(m)$. These costs fit $\widetilde O(m)$ per
group. Synthesize the public constants and gates to sufficiently
small inverse-polynomial shares of the error. A factor of two
slack in attenuation keeps the final rotation stable. The ideal
rows have rational Gram data and the spectrum bound above
keeps inverse square roots stable. Near-zero weights may be
truncated with error bounded by the square root of the discarded
probability in the preparation.

## 4. Combining the groups without a linear number of passes

Use [the hatted axes](corner-swap.md#4-from-overlapping-groups-to-an-exact-transfer)
with hidden directions $\Xi$, reserving $W$ as the public target.
Apply simultaneous quarter turns of each group's orthonormal rows
with separate fresh public axes. Two group selectors suffice by a
Walsh sandwich on the commuting pairs. No Hamiltonian simulation
is needed here.

In one pass let $v$ be an initial hidden vector, $Q_j$ the group
row matrices and $y_j$ the coefficients moved into the fresh
positions, ignoring a common minus sign. Then
$$
 Q_j v=y_j+\sum_{a<j} Q_j Q_a^T y_a .
$$
Stack the groups as $Q$. Its smallest singular value is
$\Omega(1/\sqrt p)$ by the
[frame bound](square-frame.md#1-a-positive-diagonal-scaling)
and the bounded spectra of all group Grams. The strictly lower
block matrix in the display has bounded norm. In fact its
absolute entries are a subset of those of $QQ^T$ off the
diagonal blocks, whose absolute row and column sums are bounded
by the product of the corresponding bounds on $C$, $G$ and
$C^T$. Thus $\|y\|\ge c_0\|v\|/\sqrt p$ for an absolute
$c_0>0$. This controls the smallest singular value of the
transfer to the public axes.

Write the image frame as $X=[R_0,S,0]$, on the original hidden,
used public and spare public directions. Take $t=O(\sqrt p)$
large enough that $a=\sin(\pi/(4t+2))$ is below half the
smallest singular value of $S$. Form the public frame
$$
 V=a(SS^T)^{-1}S,\qquad Y=[0,V,(I-VV^T)^{1/2}].
$$
Then $XY^T=aI$. Repeating the two real reflections of the
[exact completion](corner-swap.md#4-from-overlapping-groups-to-an-exact-transfer)
$t$ times takes each image row exactly to the corresponding
public row. Indeed each pair spans an independent two-plane and
the overlap after $t$ steps is $\sin((2t+1)\arcsin a)=1$.
The first reflection negates $Y$. The second undoes the pass,
negates all scratch and redoes the pass. It fixes the target
axes throughout.

Now perform the small swap of [gauge recovery](swap-gauge.md#2-a-small-swap-handles-the-gauge)
on the extracted axes and $W$, then undo extraction. Explicitly
use the pair turns with all frequencies one and parity sign
$(-1)^{p/2}$. As in the band construction each conjugated pair
is a public even product. This implements the desired exchange
of the two Clifford systems up to a common phase that cancels
in the gauge conjugation. No orientation test is needed on a
square. There are $O(g\sqrt p)$ group calls with
$\widetilde O(m)$ overhead each, plus $O(\sqrt p)$ public frame
rotations costing $\widetilde O(p^2)$ each. The public data have
polynomial classical preprocessing cost. The singular value
lower bound permits inverse-polynomial precision shares for all
solves and coordinate rotations. The stated cost includes
uncomputation.

The [reference](../../../experiments/corner_blades.py) and
[tests](../../../tests/test_corner_blades.py) check (2) directly
through five selected cells, the orthogonal linear combination,
and the real transfer and amplification for several group spacings.
The program uses dense matrices for small checks.
