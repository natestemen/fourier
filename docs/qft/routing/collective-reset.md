# Collective highest-weight resets and the Young transform

29 December 2026. Research note. The reset alone gives a power saving
on a general dense grid. I do not get a smaller exponent for the full
Young QFT. The distinction is the coherent conversion of the information
left in the reset registers into the required branching basis.

Let $K$ bound both dimensions of a binary table. Tildes suppress fixed
powers of $\log((K+2)/\epsilon)$. Costs count bounded-arity gates, including
routing, with error on the stated input subspace and arbitrary references.

* **Reset.** On the whole fermionic array one can reset either unitary
  group to highest weight in $\widetilde O(K^{3-\eta})$ gates for a
  constant $\eta>0$. This includes a clean way to copy the terminal
  diagram. It allows all diagrams in the box and all multiplicities.
* **Reduction.** Four closed transforms suffice for any mixed open
  rectangle whose two exterior dimensions fit the same scale. A power
  saving on the closed task would therefore apply to arbitrary Young
  diagrams via the existing long and short interval reduction.
* **Missing step.** It suffices to prepare the inverse closed transform
  on a much smaller set of inputs. Fix $0<\gamma<\eta$ and
  $b=\lceil K^{1-\gamma}\rceil$. One chain is highest. The other
  is highest except for its last $\le b$ steps. A uniform coherent
  preparation costing $\widetilde O(K^{2-\sigma} b)$ for some constant
  $\sigma>0$ in just the V orientation would suffice. This last bound
  is a hypothesis.

## 1. Reset disjoint blocks in one layer

Use the deficit from [Schmidhuber and Harrow, Theorem 3.4](https://arxiv.org/pdf/2612.37677#page=30).
In an integral $U(d)$ irrep with highest weight $\lambda$ put
$$
 c_d(w)=\sum_{i=1}^d w_i(w_i+d+1-2i), \qquad
 S=c_d(\lambda)-c_d(E_{11},\ldots,E_{dd})
     =2\sum_{i<j} E_{ji}E_{ij}.
$$
For spread $\lambda_1-\lambda_d\le B$, the highest projector $P$ satisfies
$$
 I-P\ \le\ S\ \le\ d(d-1)(B+1)^2 I/4 .
$$
Indeed the eigenvalues are integers, the kernel is the joint raising
kernel and each root string has length at most $B$.

In a sorted block $I=(i_1<\cdots<i_r)$ use the local $U(r)$ decomposition.
The ideal reset takes the old basis index $a$ into a fresh register,
$$
 |\nu,a,m\rangle|0\rangle \longmapsto
 |\nu,h_\nu,m\rangle|\nu,a\rangle ,
$$
where $h_\nu$ is highest and $m$ includes all copies. The local basis
refines weight. The reset acts by the same matrix units on every copy.
In particular it preserves the ambient irrep.

On an input of weight $w$, let $w_I=(w_{i_j})_j$ and let $w'$ replace
$w_I$ by $\nu$. Direct subtraction and summation by parts give
$$
 c_d(w')-c_d(w)=c_r(\nu)-c_r(w_I)
  +2\sum_{s<r}(i_{s+1}-i_s-1)\sum_{j\le s}(\nu_j-w_{i_j}).
$$
The prefix sums are nonnegative by highest-weight dominance, and the
total difference of the block weights is zero. The first difference
is the local deficit $2\sum_{i<j\in I}E_{ji}E_{ij}$. This calculation is
an operator inequality. In a fixed ambient irrep choose simultaneous
local weight bases for the product of the disjoint subgroups. Their
images are orthonormal weight vectors including the records, and the
gains add because $c_d$ is coordinatewise additive. Thus for a partition
$\mathcal B$ the layer $R_{\mathcal B}$ satisfies on fresh work
$$
 R_{\mathcal B}^\dagger(S\otimes I)R_{\mathcal B}
 \le S-2\sum_{I\in\mathcal B}\sum_{i<j\in I} E_{ji}E_{ij}.       \tag{1}
$$

First suppose $r$ divides $d$ and $2\le r\le d$.
Use a fresh coherent uniform permutation in each layer,
sort each consecutive group of $r$ by
the original indices and keep the randomness. Every pair is together
with probability $(r-1)/(d-1)$. Orthogonality of the choice registers
averages (1). After $L$ layers the squared norm outside the highest
subspace is at most
$$
 \frac{d(d-1)(B+1)^2}{4}\left(1-\frac{r-1}{d-1}\right)^L .
$$
Thus $O((K/r)\log(K(B+1)/\delta))$ layers suffice for leakage
in norm at most $\delta$. For general $d\ge r$, take $\lfloor d/r\rfloor$
full groups and a final smaller group. The collision probability
of a specified pair is at least $(r-1)/(2(d-1))$, since at least
half the indices are in full groups. For $2\le d<r$ reset the
whole group once. A single row needs no reset. These choices avoid
enlarging a prefix subgroup when applying the reset to an intertwiner.

One can generate the permutation by
independent uniform keys of logarithmic bit length, retaining keys
and breaking ties by index. Make the sum of collision probabilities
over all layers $O(\delta^2)$. On the collision-free branches the
distribution is exactly uniform.

These statements extend over direct sums and unknown multiplicities.
On an irrep the projection of the reset onto highest has the form
$|h_\lambda\rangle W_\lambda\otimes I_{\rm mult}$, with
$(1-\delta^2)I\le W_\lambda^\dagger W_\lambda\le I$. Replacing
$W_\lambda$ by its isometric polar factor costs at most
$1-\sqrt{1-\delta^2}$ in norm. This describes the output without
requiring a circuit for the polar factor.

## 2. Paying for one controlled block

Take the exterior space on $d$ rows and $q\le K$ columns. For each
column with $a$ occupied sites in the block, the local action is
$\bigwedge^a g$, $g\in U(r)$. Hence $B\le q$ and a polynomial
bandlimit, for instance $K d$, suffices. Sort the fermion modes into
block and column order, paying the parity of the induced permutation
of occupied sites, and reverse this change on the **new** occupation.
This costs $\widetilde O(K^2)$ per layer using reversible sorts.

[Theorem 4.8](https://arxiv.org/pdf/2612.37677#page=45)
and [Theorem 6.3, Eq. (6.7)](https://arxiv.org/pdf/2612.37677#page=67)
of the same preprint give the local measurement isometry
$$
 |\nu,a,m\rangle\ \longmapsto\
 \frac1{\sqrt{\dim V_\nu}}\sum_c|\nu,c,a\rangle|\nu,c,m\rangle .
$$
Move $(\nu,a)$ to history by copying $\nu$ and exchanging $a$ with
a freshly computed $h_\nu$. Invert the measurement. Its input is
in the ideal image with index $h_\nu$, including the same spectator
$m$. Each direction uses one controlled group action and a constant
number of grid transforms. The initial weighted grid state is the
transform of the trivial coefficient. Include the reversible evaluation
of all entries of $g$ from the grid of rotations in §4.3. The grid
transforms, matrix arithmetic and local labels together cost
$\widetilde O(r^c)$ per block for some fixed $c\ge3$. No small
value of this unspecified polynomial degree is assumed.

Applying every Givens factor separately in every column would charge
$O(Kr^2)$ per block. That loses the entire exponent gain. The following
batching is essential.

1. Convert each column to its normalized alternating tensor in $r$
   padded slots, using sorting, permutation preparation and parity as
   in the [exterior circuit](../hexagon/circuits.tex). Keep its degree
   for the inverse. A whole block uses at most $Kr$ slots.
2. Prepare the two isometries
   $$
      R|j\rangle=\sum_i g_{ij}|i,j\rangle,\qquad
      L|i\rangle=r^{-1/2}\sum_j |i,j\rangle.
   $$
   Their overlap $L^\dagger R=g/\sqrt r$. For $R$ precompute
   binary prefix masses in each column and the phases at leaves.
   There are $O(r^2)$ entries. At a given bit depth all the slots
   read the **same** table by a sorted join, including repeated
   addresses. The reads, rotations and erasures for one launch or
   its inverse cost $\widetilde O(Kr+r^2)$.
3. With $t=\lceil\sqrt r\rceil$, attenuate the overlap by a flag
   to $\sin(\pi/(4t+2))g$. Use $t$ amplitude amplification steps,
   reflecting separately for each occupied slot. In each input
   direction and its corresponding output direction the final angle
   is $(2t+1)\pi/(4t+2)=\pi/2$. Inactive slots pass unchanged.
   Use products of individual reflections. Reflecting about joint
   success would give exponentially small overlap. Each batched
   launch cleans the query work on arbitrary signal registers so it
   implements the product even between reflections.
4. Return the antisymmetric tensors to occupations, clear degrees,
   and erase the table. The group address can be in superposition.

For finite precision, approximate $g$ entrywise by dyadics at absolute
error $\tau$ and normalize the columns in the state preparations.
Each rounded column has norm at least $1/2$ for sufficiently small
$\tau$ and changes by $O(\sqrt r\,\tau)$ after normalization. Compute
subtree masses exactly from squared dyadic components, using a fixed
choice for zero subtrees. The range isometry error has the same
bound since the input addresses remain orthogonal. A range reflection
changes by at most four times the isometry error. This avoids a
relative error assumption at small amplitudes. The initial launch
and the final inverse on the intended range also have that error.
Synthesize the elementary rotations to the common precision on all
controls. A polynomial number of slots, steps and layers only requires
$O(\log((K+2)/\epsilon))$ precision bits up to constant factors.
All these estimates are uniform on the grid, so they hold in direct sum.

The cost per block is therefore $\widetilde O(Kr^{3/2}+r^c)$.
For smaller or unaligned groups one can extend $g$ by the identity
to the next power of two and use that padded rank for **both** the
normalization and the amplification length. There are $O(K/r)$
blocks per layer. Including routing, the reset costs
$$
 \widetilde O\!\left(\frac{K^3}{\sqrt r}+K^2 r^{c-2}\right).
                                                               \tag{2}
$$
Taking $r$ within a constant factor of $K^{1/(c-3/2)}$ gives
$\eta=1/(2c-3)>0$. On the scale $N=K^2$ this is
$\widetilde O(N^{3/2-\eta/2})$ **for the reset**. The exponent is an
existence bound. It gives no estimate of the practical crossover.

The reset can retain all its records in $\widetilde O(K^2)$ qubits.
Each block leaves $O(r^2)$ integers for the pattern and shape over
$\widetilde O((K/r)^2)$ blocks. The keys require $O(K)$ records per
layer. After routing a layer, process its disjoint blocks in sequence
and reuse the clean work. The single-block space is bounded by its
gate cost plus the input size, and $r^c=O(K^2)$ for the chosen $r$
and $c\ge3$. For amplification the same slot and table work is
reused across iterations. As usual charge errors on the ideal clean
inputs at each reuse.

## 3. What the reset gives on a closed grid

Write $G_{p,q}$ for the [star-last closed grid](../hexagon/grid.tex)
with $p$ vertical runs and $q$ horizontal runs. Use row-major order
for the exterior basis. In degree $m$ the identification is
$$
 \bigwedge^m(\mathbb C^p\otimes\mathbb C^q)
 =\bigoplus_{|T|=m} V^{(p)}_{T^\top}\otimes V^{(q)}_T.
$$
Here $T$ denotes a diagram. The signed chains $V,H$ ending at $T$
give the two factors in the [closed-grid description](../recoupling/square-recoupling.md#closed-case-and-particlehole-symmetry).
Write $h_V(T)$ for adding its columns and $h_H(T)$ for adding its
rows, with empty final steps as needed.

Three convention checks matter for using a reset across different grids.

* Take the alternating tensor of distinct occupied pairs in row-major
  order. Its unsymmetrized first word is sorted, and the second word
  is the sorted column word permuted into that order. Under the two
  Schur decompositions the alternating projection contracts conjugate
  Specht factors by the sign pairing. The stabilizer of the sorted row
  word becomes alternating under this pairing, the column stabilizer
  remains trivial. The matching permutation takes the column slots to
  the row slots, in increasing partner order within each run. Thus
  the contraction against signed chains is the signed orbit coefficient
  of $G_{p,q}$, with the positive normalization of the two stabilizers.
  There is no table-dependent sorting sign in this order. Changing
  the sign-pairing convention by a scalar on a shape does not change
  either induced group action. Equivalently the adjacent row raising
  matrix moves one column name from the second row to the first with
  the parity of the occupied sites crossed in row-major order, exactly
  the [signed split overlap](paired-compression.md#1-extracting-a-pair-on-the-input).
  Column raising acts in each row's exterior power. In particular each
  group acts independently of the other chain.
* The action of a prefix of either axis on its chain through $\mu$
  is independent of the appended steps. Indeed process the prefix
  rectangle first. In its closed basis that action is on the prefix
  chain alone. All remaining cells leave it as a spectator, with only
  the common endpoint used. In the row-major tensor split one can
  group a column prefix by a signed permutation of modes. Its parity
  depends only on the two row totals per row, preserved by column
  raising within the prefix. Equivalently
  the adjacent split overlaps on the output involving only prefix
  steps use the same signed strip vectors and the same intermediate
  endpoints for every suffix. This last argument works on both axes.
* For the joint highest state the unique table has entries
  $C_{ij}=[i\le T_j]$. With the project's increasing-content convention,
  $$
    G_{p,q}^\dagger |h_V(T),h_H(T)\rangle
     =(-1)^{\sum_i\binom{T_i^\top}{2}}|C\rangle .              \tag{3}
  $$
  Each forced column in the vertical chain is in decreasing content
  order. The row-reading to column-reading permutation has positive
  overlap by the [reduced sorting argument](../reductions/one-sided.md#2-an-explicit-clean-fourier-seed-for-every-shape).
  Alternatively process the unique Ferrers table in row order. Each
  hit appends the new lowest row of a vertical strip, moving the
  last star past the earlier selected wires. The $j$-th hit in its
  run contributes $(-1)^{j-1}$.

After a row reset the row counts give $T^\top$. Copy that label and
reverse the reset for a clean nondestructive shape readout, with
error at most twice the leakage plus circuit errors. Column reset
works as well. Resetting both groups leaves (3) and two coherent
history registers. The latter are separate isometric encodings of
the two carrier vectors. Equation (2) gives no decoder for them.

### Two limitations

A history measured in its record basis can genuinely lose the tableau.
In $\det\otimes\mathrm{Ad}$ of $U(4)$ on traceless matrices the
highest weight is $(2,1,1,0)$. Consider the two orthogonal weight
$(1,1,1,1)$ vectors
$$
 D_1=\operatorname{diag}(1,-1,0,0)/\sqrt2,\qquad
 D_2=\operatorname{diag}(1,1,-2,0)/\sqrt6 .
$$
These lie on distinct standard pattern lines. Under $U(3)$ on the
first three coordinates both are in the traceless component and
under the first $U(2)$ one is traceless and one is scalar.
For the first partition $\{1,3\},\{2,4\}$ the local traceless
component on $\{1,3\}$ sees the line
$\operatorname{diag}(1,0,-1,0)/\sqrt2$. The squared overlaps are
$1/4$ and $3/4$. Conditional on this component the reset records
and the states for every subsequent operation agree up to a scalar.
This example embeds in the exterior array for $q\ge2$. It rules out
classical relabeling of these records. Coherent decoding is a separate
possibility.

Also, retaining one little record per **pair** cannot give a power
saving just by reducing the number of pair resets. In the staircase
irrep $(K-1,K-2,\ldots,0)$ the Weyl dimension formula gives
$2^{\binom K2}$. Even one weight has dimension at least
$2^{\binom K2}/(K+1)^K$ by counting weights. The projection of a
uniform reset onto highest is injective for leakage less than one.
On a fixed copy, the history must therefore have $\Omega(K^2)$
qubits. A scheme with only $O(\log K)$ fresh bits per pair including
the pair choice needs $\Omega(K^2/\log K)$ pairs. Charging an
independent scan of $K$ columns per pair then costs
$\Omega(K^3/\log K)$. This is a bound on that accounting model only.

## 4. Four closed calls for arbitrary old chains

Use the [open grid](open-window.md#1-an-exact-change-of-the-two-boundary-bases)
with endpoints $R,S$, old corner $\kappa$, incoming chains
$V:\kappa\to R$, $H:\kappa\to S$, and hit table $C$ of size $p\times q$.
Choose public $a\ge S_1$, $x\ge\ell(R)$ and add $a$ top rows and $x$
left columns. For any relevant shape use the highest paths in §3.
The enlarged table has blocks
$$
 \begin{array}{c|cc}
     & x & q\\\hline
   a & A & B\\
   p & D & C
 \end{array}.
$$
The extra bottom chain is $h_H(R)$ of length $x$, and the extra right
chain is $h_V(S)$ of length $a$. The following sequence implements
the original grid, with no conditioning on an uncomputed amplitude.

1. Supply $h_V(\kappa)$ of length $a$. Apply $G_{a+p,x}^\dagger$
   to the pair $(h_V(\kappa)V,h_H(R))$, producing $A,D$.
2. Apply $G_{a,x}$ to $A$. This recovers $h_V(\kappa)$ and a
   possibly entangled H path $J$ to $\kappa$. Erase the former
   using the endpoint of $J$.
3. Apply $G_{a,x+q}^\dagger$ to $(h_V(S),JH)$, producing $A,B$.
   This consumes the old corner with $JH$. No copy of $\kappa$
   is retained.
4. Apply $G_{a+p,x+q}$ to the entire table. Remove the known
   initial paths to $R,S$ using their endpoints on the output.

For the proof, a forward sweep of the enlarged grid can process
$A,D,B,C$ in that order. The first two calls above cancel the
inverse sweep on $A$ in the left rectangle, leaving exactly the
inverse open sweep on $D$ with $J$ on its upper boundary.
That sweep does not touch the supplied V prefix. The third call
undoes $B$ and then $A$. The inverse sweeps on $D$ and $B$
commute since the two rectangles share only the unchanged vertex
$\kappa$. The last call cancels all three inverses and leaves $C$.
This is an equality of the actual signed cell products, including
their phases. Margins of the subcalls are computed from their
current labels and cleared from the opposite descriptions. The
full margins are $h_V(S)$'s lengths followed by the given V lengths,
and $h_H(R)$'s lengths followed by the given H lengths.

Consequently a closed cost $\widetilde O(K^{3-\Delta})$ suffices
for the [rounded target](rounded-target.md) for a sufficiently small
fixed $\xi>0$. The enlarged sides are $O(K^{1+\xi})$, so choose
$\xi$ such that $(1+\xi)(3-\Delta)<3$. One may pad dimensions with
empty final runs. Layout, margins and path manipulation cost
$\widetilde O(K^{2+2\xi})$. The rest of the unrestricted reduction
uses the existing short and intermediate action bounds. This
implication needs no typical-shape assumption.

## 5. A sufficient block preparation

Write
$$
 F_{a,q}(v)=G_{a,q}^\dagger |v,h_H(\mu)\rangle ,
 \qquad v:\varnothing\to\mu .
$$
For each $a+s\le K$, $q\le K$ and $s\le b$ consider the following
isometry. The shapes $\mu,\lambda$ are retained as controls and the
arbitrary V tail $u:\mu\to\lambda$ with $s$ steps is **consumed**.
$$
 |u\rangle\ \longmapsto\
 G_{a+s,q}^\dagger |h_V(\mu)u,h_H(\lambda)\rangle .             \tag{4}
$$
The empty ancillas and the input tail register must be clean on
output except for the resulting array. The phase is the signed
inverse grid phase, uniformly across controls. A preparation which
keeps a copy of an unknown $u$ is insufficient.

**One orientation suffices.** The version adding H steps with V highest
follows by transposition. Let $D$ be a chain and list its boxes in run
order, using row reading within each run. Let $e(D)$ count inversions
of the list relative to row reading of the whole diagram. Set
$$
 e_V(V)=e(V)+\sum_{\text{runs}}\operatorname{inv}(c),\qquad
 e_H(H)=e(H)+\sum_{\text{runs}}\operatorname{inv}(-c),
$$
where $c$ lists contents in the chosen order within a run. Let $e(C)$
be the inversion count on the occupied sites from row-major to
column-major order. In the project's phases,
$$
 G_{p,q}[V,H\,;\,C]
 =(-1)^{e_V(V)+e_H(H)+e(C)}
 G_{q,p}[H^\top,V^\top\,;\,C^\top] .
$$
Indeed the ordinary tableau transpose with the sign of the box
permutation from row reading intertwines the Young matrices with
their sign twist. This follows on each adjacent generator by
negating the contents and changing relative sign across the swap.
On each signed chain the resulting vector is in the transposed
character line. Comparing the chosen legal filling gives the two
displayed exponents by the [signed strip formula](../hexagon/grid.tex).
The matching permutation has sign $(-1)^{e(C)}$ and becomes its
inverse when the axes are exchanged. Taking the transposed real
matrix coefficient proves the identity. The two chain phases can
be applied before consuming the chains and the site phase afterwards.
All three parities use $\widetilde O(K^2)$ gates by reversible sorting.

**Growth.** The map from
$F_{a,q}(v)\otimes|u\rangle$ to $F_{a+s,q}(vu)$, retaining $\lambda$,
intertwines $U(a)$ on the first $a$ rows by §3. It consumes the
old header $\mu$ if present. Implement it by resetting those rows,
removing (3) for $\mu$ including its sign, using (4), subtracting
$\mu$ using the first $a$ row counts, and undoing the reset on the
larger state. On the highest part the subtraction is exact since
the prefix is $h_V(\mu)$. The same row reset acts on both arrays
with the new rows as spectators.

For clarity, let $J$ be the ideal growth isometry, $W$ the reset
including fresh work and $A$ the intermediate circuit. The local
matrix units in $W$ commute through $J$ because $J$ intertwines.
Thus $WJ=(J\otimes I)W$ on the input, interpreting untouched
registers on the corresponding side. Comparing $AW$ with $WJ$
bounds the error by the error on the highest subspace plus
$2\delta$ on leakage. Approximate resets add their forward errors
on the two ideal spaces. No inverse is applied by assumption to a
guessed history. This is the [reset argument of Lemma 3.3](https://arxiv.org/pdf/2612.37677#page=29).

**Both indices.** Grow V in blocks with H highest. To install an
arbitrary H chain, reset V once on the entire array. On the highest
part remove (3), grow H in blocks with V highest, clear the final
shape header against the highest row counts and undo the outer reset.
The map changing H is a row intertwiner, so the same estimate applies.
This implements $G^\dagger$ coherently. Reverse on its image for $G$.
Choose the component errors below $\epsilon$ divided by a sufficiently
large polynomial in $K$ throughout.

If $A(K,b)$ is the maximum cost of (4) in the V orientation, the
resulting closed transform costs
$$
 \widetilde O\!\left(
 (1+K/b)\left[K^{3-\eta}+A(K,b)+K^2\right]\right).             \tag{5}
$$
For $b=\lceil K^{1-\gamma}\rceil$ and $0<\gamma<\eta$, the reset
term has exponent $3-\eta+\gamma$. A bound
$A(K,b)=\widetilde O(K^{2-\sigma}b)$ would give closed saving
$\Delta=\min(\eta-\gamma,\sigma,1-\gamma)>0$ and hence a strict
saving for unrestricted diagrams by §4.

### Where the direct approach stops

The ordinary inverse sweep on the final $s$ rows alone charges up to
$\widetilde O(K^2s)$ by the existing cell bound. It also leaves a
coherent H chain $J$ through $\mu$ on the earlier rectangle. That
chain need not be highest. Already on a $2\times2$ table with
$\mu=(1)$, $\lambda=(1,1)$ and one new V step, the alternating two-letter
state has both permutation tables with nonzero amplitudes. The top
row can hit either column. Replacing $J$ by $h_H(\mu)$ would discard
a component of the state.

There is useful sparsity on the residual chain. Let $J^{(j)}$ be its
shape at column $j$. At every column the removed $s$ vertical strips
each take at most one box per row from the corresponding truncation
of $\lambda$. Thus
$$
 0\le\lambda_i-J^{(j)}_i\le s\quad (i\le j),\qquad
 \sum_j\sum_{i<j}(J^{(j)}_i-J^{(j-1)}_i)
     =\sum_i(\mu_i-J^{(i)}_i)\le Ks .
$$
This counts all additions above the diagonal. It gives a short
description but no circuit converting that description into the
physical array at the cost required in (5).

**Comparison with the existing sparse circuit.** Pad to $K$ columns.
Write $t_i$ for the sizes of the $s$ new strips and
$d_j=\lambda_j-\mu_j$. In the [moving-reference estimate](dense-flow.md)
the old heights $\mu^\top$ cancel the contribution of $\mu$ to the
horizontal margins. The remaining slacks are
$$
 \Delta_l=\sum_{i=1}^s \min(t_i,l)-\sum_{j\le l}d_j
       \ \le\ s\min(l,K-l).
$$
Indeed each new strip selects at most $l$ of the first $l$ rows
and at most $K-l$ of the others. Hence $\sum_l\Delta_l=O(K^2 b)$.
The order is attainable. Take $K$ even, $a=K-b\ge b$,
$\mu=(a^{K/2},(a-b)^{K/2})$, $\lambda=(a^K)$, and take all $b$
new steps on the bottom half. Then equality holds at every $l$.
This witnesses the slack, without implying any hardness of these
particular shapes.

The resulting sufficient per-block budget is
$\widetilde O(K^{5/2}\sqrt b)$, which saves a factor
$\sqrt{K/b}$ on a full closed sweep. But (5) charges $K/b$
blocks and gives $\widetilde O(K^{3+\gamma/2})$ for that term.
Even an $\widetilde O(K^2 b)$ preparation would only reach the
cubic boundary. The outstanding task is a coherent, phase-correct
implementation of (4) below this threshold or another way to decode
the histories.

The [two-pass reduction](seed-split.md) saves a factor $(K/b)^{1/8}$
on the moving strip by changing the reference chain. It leaves a
relative conversion of the older rows open. A
[lower bound](seed-cell-obstruction.md) applies to the original sweep
with separate V subset registers. The [reversed coupling tensor](physical-bell.md#5-reversing-a-restricted-preparation)
also allows removal of unchanged rows at both ends under the stated
Bell preparation hypothesis.

## Checks

The [reference](../../../experiments/collective_reset.py) and
[tests](../../../tests/test_collective_reset.py) check the following
finite identities.

* The local gain and its average over all partitions into two blocks
  on the tensor cubes of $\mathbb C^4$ and $\mathbb C^6$. At degree
  three the local quadratic Casimir distinguishes the possible
  types at fixed degree.
* The amplified single-particle action including its complex phases
  and workspace, at ranks 2, 4, 8 and 16.
* The two overlapping reset outcomes in the twisted adjoint, using
  the actual raising matrix on the $4\times2$ fermionic array.
* Four closed calls against an independent direct open sweep in
  several sectors, including 135 inputs embedded into 258 outputs.
  The comparison includes all off-image coefficients.
* The Ferrers phase and the prefix raising matrices in row-major
  order, for both axes and for adjacent and nonadjacent generators.
  The comparison checks the matrix elements across different
  spectator chains and different degrees of the prefix.
* The signed transpose on entire fixed-degree spaces, and the
  two-by-two example with a non-highest residual H chain.

These are small matrix tests. They do not simulate the large unitary
group QFT circuit or establish the missing preparation bound.
