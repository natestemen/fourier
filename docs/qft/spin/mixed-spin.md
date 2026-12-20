# The mixed spin step from two homogeneous changes of basis

15 December 2026. This gives a different implementation target for
[the complementary projective embedding](spin-phase.md#7-swapping-out-the-implicit-spin-by-two-mask-calls).
It removes the separate terminal exchanges from the reduction.
The tradeoff is that two changes of basis have to be supplied,
one for an ordinary rectangle and one for a shifted staircase.
Both are square unitaries intertwining representations with only
**one shape** on each side. Their multiplicities may be freely
rotated. No arbitrary mixed Kronecker multiplicity is prescribed.

The new statements here are the circuit reduction, a simultaneous
matching layer and restrictions on sparsity of the converters. The
two homogeneous character identities are existing theorems. A fast
implementation of both converters at balanced height remains open.
The [higher-row carry](higher-carry.md) implements the full first
arrow with [compact gate cost](shifted-readout.md)
$m\,\operatorname{poly}(p,\log((m+2)/\epsilon))$. At height
two the [one-bit construction](two-row-converter.md) also gives
the [whole fixed Clifford swap](two-row-full-swap.md).
For unrestricted inputs, [§7](#7-two-fixed-spin-couplings-at-quasilinear-area-for-unrestricted-inputs)
trades homogeneity for two fixed diagrams of quasilinear area.

## 1. The two maps

Let $n$ be even. Fix a public even $p$ and $q\ge p$ and put
$$
 R=(q^p),\quad m=pq,\quad
 \beta=(p+q-1,p+q-3,\ldots,q-p+1).
$$
Let $k\ge p+q-1$ be the least such multiple of four and put
$N=k(k+1)/2$. Write $\Delta=(k,k-1,\ldots,1)$ for the ordinary
staircase and $\delta$ for the same list of parts drawn shifted.
Larger $k$ divisible by four also work. Assume $\lambda\vdash n$
is an arbitrary subdiagram of $R$.

On $u/2$ qubits for even $u$, write $A_u$ for the basic spin space
with both associates, in the convention of the
[spin swap](spin-phase.md#7-swapping-out-the-implicit-spin-by-two-mask-calls).
For Jordan–Wigner Majoranas $\gamma_i$ put
$\Pi_u=\mathrm i^{u/2}\gamma_1\cdots\gamma_u$ and
$S_i=\mathrm i\Pi_u(\gamma_i-\gamma_{i+1})/\sqrt 2$.
These involutions conjugate the axes by the adjacent exchange.
They braid and anticommute at distant sites. The dual acts by
$\overline S_i$. For strict $\sigma\vdash u$, let $V_\sigma$ have
one shifted standard tableau register and a full $u/2$-qubit spin
register, in the redundant seminormal convention of §2.

The only large changes of basis needed are
$$
 \begin{aligned}
  B_R &: [R]\otimes\overline A_m \longrightarrow V_\beta,\\
  B_\Delta &: A_N\otimes V_\delta \longrightarrow
                           [\Delta]\otimes\mathbb C^{2^k}.
 \end{aligned}                                                \tag{1}
$$
The last factor is trivial. Each arrow must be unitary and intertwine
the displayed generator actions. The phase conventions of the
internal copies of the two arrows have no matching requirement.

For the first identity apply [Bessenrodt, Theorem 3.2 and its
degree calculation](https://www.iazd.uni-hannover.de/fileadmin/iazd/Bessenrodt/Publikationen/mixkron.pdf#page=5).
The rectangle times each associate has only strict label $\beta$.
It is self-associate since $m-p$ is even. The number $g^\beta$
of shifted tableaux equals the ordinary count $f^R$. Thus both
dimensions are $2^{m/2}f^R$ and both sides are $2^{p/2}$ copies
of the unique spin irrep of dimension $2^{(m-p)/2}g^\beta$.

For the second identity, $\delta$ is self-associate since $N-k$
is even. By [Bessenrodt and Kleshchev, Theorem 4.2](https://msp.org/pjm/2001/198-2/pjm-v198-n2-p03-p.pdf#page=9),
either basic associate times this spin shape has only the ordinary
staircase as output. The hook and shifted hook products give
$f^\Delta=2^{N-k}g^\delta$. Indeed the ordinary hook product is
$\prod_{j=1}^k (2j-1)^{k-j+1}$ while the shifted product is
$\prod_{j=1}^k j!\prod_{i>j}(i+j)/(i-j)$ with $i,j$ in $[k]$.
Increasing $k$ by one gives the ratio of products an extra factor
$2^k$. The source dimension of the second arrow is $2^N g^\delta$,
hence the stated spectator size. For the checks one may also take
$k=3$ with $N=6$, since both shifted associates give the same
ordinary shape after tensoring with the full basic pair.

## 2. A prefix-compatible shifted convention

Here is a convenient implementation of the shifted seminormal
form. It uses a dummy Clifford axis even for each diagonal box.
This redundancy lets the intermediate inclusion in §3 use a
deterministic suffix. For background on the spin JM rule see
[Kashuba, Molev and Serganova, Lemma 3.6 and Theorem 3.7](https://arxiv.org/pdf/2502.18096#page=15).
We verify the local formulas directly, since the basis and placement
of the Clifford factors matter for a circuit.

A shifted row of length $w$ and index $r$ starts in column $r$.
On a tableau $T$ put $x=c_i$, $y=c_{i+1}$, the shifted contents
(column minus row), $q_x=x(x+1)/2$, and
$v_i=(\gamma_{i+1}-\gamma_i)/\sqrt 2$. With $\psi$ in the spin
register take
$$
 \begin{split}
 t_i|T,\psi\rangle={}&
  |T\rangle\frac{\sqrt{q_y}\gamma_{i+1}-\sqrt{q_x}\gamma_i}
                      {q_y-q_x}\psi\\
 &+\sqrt{1-\frac{q_x+q_y}{(q_y-q_x)^2}}\,
                                  |s_iT\rangle v_i\psi .
 \end{split}                                                   \tag{2}
$$
The second term is absent when illegal. Consecutive boxes are
comparable only if joined by a cover, of content difference one in
absolute value. Incomparable boxes have content difference at least
two, since their row and column displacements have opposite signs.
Thus the denominator is safe and the off-diagonal vanishes exactly
at a forbidden swap.

The generators are Hermitian involutions. The two diagonal square
norms agree, and conjugating one diagonal by $v_i$ negates the
other. Distant generators anticommute since their odd operators
use disjoint Clifford axes. To check the braid, put
$L_j|T,\psi\rangle=|T\rangle\sqrt{q_{c_j}}\gamma_j\psi$.
Direct multiplication gives
$$
 t_i L_i+L_{i+1}t_i=t_i L_{i+1}+L_i t_i=I,\quad
 t_i L_j=-L_j t_i\quad(j\notin\{i,i+1\}).
$$
For the difference $D=t_i t_{i+1}t_i-t_{i+1}t_i t_{i+1}$
these relations give $D L_j=-L_{w(j)}D$, $w=(i,i+2)$, by
expanding both words. The constant terms cancel by $t_a^2=I$.
Thus the squares of the $L_j$ require the three contents to be
reversed. With distinct contents only the three-swap term could
do this. Its scalar is the product for the same three unordered
pairs in either order, and the $v_i$ braid. If the endpoint
contents agree, comparability and order convexity force the
triple $0,1,0$ along the diagonal, since away from the diagonal
there are at least two intermediate boxes. Both operators then
equal $\gamma_{i+1}$ on the triple.

Finally $L_1=0$ and $L_{i+1}=t_i-t_i L_i t_i$ identify these
as the spin JM elements. The joint square spectrum is exactly the
shifted content sequence. By the shifted seminormal classification
this representation has only shape $\sigma$. One can see why the
shape is unique directly from the successive contents. Each legal
corner has a distinct nonnegative content, so the sequence recovers
the whole path. When the type splits, the parity of the full spin
register negates every generator, pairing the associates equally.

## 3. A hook coupling without a separate terminal exchange

For all subsets of the $n$ points use the
[Clifford Bell encoding](spin-phase.md#7-swapping-out-the-implicit-spin-by-two-mask-calls)
$|L\rangle\mapsto\operatorname{vec}(\gamma_L)/\sqrt{2^{n/2}}$
on $X,Y$. Its action is $A_n\otimes\overline A_n$. Run the
following circuit.

1. Pad the ordinary input tableau of $\lambda$ to $R$ in row
   order. Pad $Y$ to $\overline A_m$ by appending a fixed spin
   state of tail parity $+1$. Apply $B_R$.
2. Pad the shifted output tableau of $\beta$ to $\delta$ in row
   order. This fits since $\beta_i\le k-i+1$. Append zeros to
   the accompanying $m/2$-qubit spin register up to size $N/2$.
   No phase depends on the padded cells. On the first $m$ labels
   (2) uses only $\gamma_1,\ldots,\gamma_m$, which act trivially
   on these extra qubits.
3. Pad $X$ to $A_N$ with a tail of parity $+1$. Apply
   $B_\Delta$ to it and the padded output of step 2. Return
   the ordinary first $n$ cells and their shape as carrier, with
   every other field a copy register.

For the explicit spin pads, $\Pi_M=\Pi_n\otimes\Pi_{M-n}$.
The all-zero tail has eigenvalue $(-1)^{(M-n)/2}$ in this
convention. Flip its last bit if the eigenvalue is negative.
This proves exact prefix compatibility also for the conjugate
lift. For the ordinary pads, adjacent Young generators on old
letters have unchanged contents. The two basis changes therefore
intertwine on $S_n$. The two opposite projective signs cancel
at step 3. Their intermediate projective carrier need not be
decoded or measured. This implements the whole exterior coupling,
hence also a single hook by choosing its input summand via
[the mode conversion](../reductions/phase-branches.md#2-coupling-an-exterior-register-with-just-one-hook-oracle).

The cost is one call to each arrow plus $\widetilde O(N)$ gates
for sorting, padding, the spin encoding and all ordinary basis
operations. The old input shape may be retained as a copy control.
Padding reverses on the respective images. If each implementing
unitary is within $\eta$ of its arrow on legal inputs, its adjoint
has the same error on the ideal image, and a gate hybrid charges
the two errors additively. No projection or amplification is used.

For a public balanced rectangle $p,q=O(\sqrt n)$ this has linear
area. A universal square containing all inputs at order $n$ has
area at least $n^2$, since it must contain $(n)$. Therefore
quasilinear converters at balanced sizes alone do not establish
an unrestricted quasilinear QFT.

## 4. A quasilinear circuit for any disjoint matching

One can do more than check the dimensions in (1). For any
disjoint matching of adjacent generators, both intertwiners have
a clean $\widetilde O(N)$ implementation **for the matching**,
allowing extra trivial spectators. The two matching circuits
for odd and even edges need not coincide.

For (2) order the two legal orientations by increasing content
first. Use Pauli $Z,X$ for their orientation bit. Let
$w_i=(\gamma_{i+1}+\gamma_i)/\sqrt 2$. Write
$$
 t_i=v_i(aZ+cX)+b w_i,\qquad
 a=\frac1{\sqrt 2(\sqrt{q_y}-\sqrt{q_x})},\quad
 b=\frac1{\sqrt 2(\sqrt{q_y}+\sqrt{q_x})},\quad
 c=\sqrt{1-a^2-b^2}.
$$
For a forced orientation use the actual signed $a$ in place
of $aZ$ and omit $cX$. Put $r=\sqrt{1-b^2}$. A rotation on
the orientation bit takes $r Z$ to $aZ+cX$. Before this
rotation, conditional on the orientation, conjugate $v_i$ to
$\pm r v_i + b w_i$ by
$$
 \sqrt{(1\pm r)/2}\,I+\sqrt{(1\mp r)/2}\,w_i v_i .
$$
For a forced orientation replace $\pm r$ by $a$. Thus there is
a unitary $U_i$ with $U_i v_i U_i^\dagger=t_i$. Its Clifford
work uses $w_i v_i=\gamma_i\gamma_{i+1}$, an even operator
on at most two neighboring qubits. For disjoint pairs the
$U_i$ commute with each other and the other pairs' $v_j$.
This simultaneously reduces a full matching to bare spin.

On the rectangle side, $S_i$ and $\overline S_i$ can each be
put in the $v_i$ convention at quasilinear cost. A rotation
$\exp(\pm\mathrm i\pi\Pi_m/4)$ interchanges a Majorana with
$\pm\mathrm i\Pi_m$ times that Majorana, and conjugation of
the Jordan–Wigner matrices changes just the signs of even axes.
Any required axis sign pattern at even size is implemented by a
single Clifford monomial, since conjugating by $\gamma_L$ changes
axis $i$ by $(-1)^{|L|+\mathbf1_{i\in L}}$. Diagonalize each
ordinary Young pair in its one- or two-dimensional sector. To
absorb the resulting signs on the $v_i$, negate both axes of
every negative pair by a controlled product $\gamma_i\gamma_{i+1}$.
This brings the source and target matching actions to the same
$v_i$ on the qubit register. The tableau of the rectangle can
remain an untouched spectator when the shifted tableau is
initialized to a fixed legal one. This is a one-sided isometry
on the matching, with no computational bijection of the two sets
of tableaux assumed.

For the staircase arrow, perform the two bare spin conversions
on the source. The matching is now generated by the commuting
$v_i\otimes v_i$. They can be diagonalized simultaneously by
rotating each axis pair so that $v_i$ is a single Majorana.
Then use a Bell basis on each corresponding pair of qubits.
The operators $\gamma_i\otimes\gamma_i$ read off products of
local Bell signs, with the Jordan–Wigner prefixes computed by
a scan. These signs are independent, since no nonempty product
of distinct Majoranas is scalar. To supply the ordinary output, fill the staircase by
increasing antidiagonal $r+c$, within each level from the top
row down. Any two consecutive cells except the first pair
are incomparable. At the boundary from a level of length
$l\ge2$ they are $(l,1),(1,l+1)$. Choose the tableau or its
transpose according to the required sign on the first pair
if present. Then prepare the requested Young eigenvector in
each matched orientation. All source matching eigenlabels
and any other data can remain as spectators. The construction
works because the source action is scalar on each retained
matching sign sector.

All these circuits require only reversible scans, sorting,
signed two-level rotations, and parity networks. In shifted
coordinates the smallest nonzero denominators are at least
inverse polynomial in $N$, since the $q_x$ are distinct integers
at each pair. Evaluate square roots with squared error budgets
and allocate inverse-polynomial shares of the desired total
tolerance to rotations. One-sided matching is much weaker than
a full arrow. For example, the latter cannot retain a readable
original tableau when a missing generator mixes its label.

## 5. Why a tableau bijection cannot implement the first arrow

Take even $p$ and $R=(p^p)$, so $\beta=(2p-1,2p-3,\ldots,1)$.
On the ordinary row-reading tableau all odd adjacent pairs have
generator $+1$. Let $\omega$ be the output of any full first
arrow on this tableau with the spin register maximally mixed.
It is invariant under conjugation by every odd $t_i$, even if
there is an extra output spectator.

Every shifted $\beta$ tableau $T$ has at least $p/2$ swappable
odd pairs. Indeed checkerboard-color the diagram by shifted
content parity. Each odd-length row starts in the same color,
so the excess of that color is $p$. Every forced pair consumes
one of each. For a swappable pair the norm of the diagonal
block in (2) is
$$
    \sqrt{q_x+q_y}/|q_x-q_y|\le 1/\sqrt3 .
$$
For instance, write $D=|x-y|\ge2$ and $s=x+y+1\ge D+1$.
Its square is $(s^2+D^2-1)/(s^2 D^2)$, at most
$2/[D(D+1)]$.

Let $U$ be the set of swappable odd pairs of $T$ and
$P_T$ the projector onto its tableau with arbitrary spin
and work. For $L\subseteq U$ write $t_L$ for the product
in increasing order. The isometries $t_L P_T$ restricted to
the input fiber have pairwise cross Gram norms at most
$3^{-|L\triangle L'|/2}$. In fact repeated generators cancel up
to signs and every remaining pair must use its diagonal term
to return to $T$. The block row sum bound thus gives
$$
 \operatorname{Tr}(\omega P_T)
 =\operatorname{Tr}\left(\omega\,2^{-|U|}
              \sum_{L\subseteq U}t_L P_T t_L^\dagger\right)
 \le\left(\frac{1+1/\sqrt3}{2}\right)^{|U|}.                  \tag{3}
$$
Here the norm of the sum of range projectors equals the norm
of the block Gram matrix. This already rules out approximate
maps whose whole spin fiber uses subexponentially many shifted
tableaux in $p$.

There is a pure-input variant. Pair up the odd generators in
their fixed order and take a common eigenvector of the products
$\mathrm i\,\overline S_{4j+1}\overline S_{4j+3}$ on the source
spin. They are commuting Hermitian involutions on disjoint
axis pairs. The output is invariant up to phase under the
corresponding paired products. At least $p/4$ groups contain
a swappable pair for any given $T$. Apply the same Gram argument
to these groups. Any output vector supported on at most $K$
shifted tableaux and within norm $\epsilon<1$ of the desired
vector must satisfy
$$
      K\ge (1-\epsilon^2)
          \left(\frac{2}{1+1/\sqrt3}\right)^{p/4}.
$$
This bound concerns the ordinary-to-shifted change of basis
with the indicated labels. A quasilinear circuit can readily
generate exponential support. The obstruction applies to a
tableau permutation with only a small list of corrections.

One can obtain a stronger exact statement for the whole
row-reading spin fiber. If a shifted tableau is in its support,
then so is every tableau obtained by valid swaps **within each
consecutive block of $p$ labels**. The fiber is invariant under
all generators inside the blocks, and an off-diagonal block of
(2) is a nonzero multiple of a unitary. Applying the generator
to a vector and looking at the swapped tableau proves closure
even if other components are present. Linear extensions of
each such interval are connected by adjacent incomparable
swaps, by successively bubbling the desired first element to
the front.

For $p$ large, at least a fixed fraction of these $p$ intervals
have height at most $0.9p$ in the cell poset. To see this, a
chain from $(r,c)$ to $(r+u,c+v)$ has length at most $u+v+1$.
The entire rectangle between them on or above the diagonal
must lie in the same interval by order convexity. If both
$u,v$ are positive, this region contains at least
$2\max(u,v)+1$ cells (use two columns at the right or two
rows at the top). It also contains at least
$(u+1)(v+1)/2$ cells, by keeping the half satisfying the
diagonal constraint. Under the limit of $p$ cells these
bounds give $u+v+1\le p/2+O(\sqrt p)$. Thus a chain longer
than $0.9p$ needs a single row or column of that length.
There are at most $0.55p+O(1)$ such rows and $0.2p+O(1)$ such
columns in $\beta$, whose column lengths are
$1,2,\ldots,p,\ldots,2,1$. At most $0.1p+O(1)$ rows can
supply two such intervals and no column can. This leaves
at least $0.15p-O(1)$ short-height intervals.

A poset of height $h$ on $p$ cells has at least $2^{p-h}$
linear extensions. Order by longest-chain rank and permute
each rank independently, using $r!\ge2^{r-1}$ at each rank
of size $r$. Multiplying over the intervals proves that the
full fiber must touch $\exp(\Omega(p^2))$ shifted tableaux
for an exact arrow.

The [dense reference](../../../experiments/mixed_spin.py) and
[checks](../../../tests/test_mixed_spin.py) validate both square dimensions,
the shifted generator relations and JM recurrence, simultaneous
rotors, both prefix pads, the complete two-arrow exterior
intertwiner and the mixed-state probability bound. Small
homogeneous maps are obtained by dense group averaging and
polar decomposition solely for verification.

## 6. Beyond matchings, all generators inside polylogarithmic blocks

For either arrow of (1) one can intertwine a product of consecutive
symmetric groups of even block length $b$, with arbitrary trivial
workspace, at cost $\widetilde O(M b)$ for target size $M$.
This works for a public suffix past $O(b^6)$ initial labels in
the target. We assume sufficiently many rows as detailed below.
The individual block circuits implement the entire group, including
superpositions across block types. For the hook coupling itself
one can also eliminate the initial gap by using extra target
padding. This result does not assert that the separately built
isometries compose as the full arrows in (1).

**Geometry.** In either the ordinary staircase or the shifted
$\beta$ of (1), order cells by increasing level $l=r+c$.
Rows present at a level are $1,\ldots,L_l$, where $L_l=l-1$
in the ordinary case and $L_l=\min(p,\lfloor l/2\rfloor)$ in
the shifted case. Take $d=16b^2$ and assume the levels reach
$4bd$. Discard the initial levels with $L_l<4bd$ from the
active suffix. They contain $O(b^6)$ cells. Within each
level order the rows by residue of $r-1$ modulo $d$, then by
increasing row.

Every $b$-window in the resulting suffix has mutually incomparable
cells, with absolute content gaps at least $d$. Indeed every
residue run has at least $4b$ entries. Inside one run successive
rows differ by $d$. Crossing a run boundary, including one
between levels, the last $b$ rows in the old run are at least
$L_l-bd$ and the first $b$ rows in the new run at most $bd$.
The level changes by at most one, so both incomparability and
the content bound follow. The ordering is a valid tableau
because comparable cells have strictly increasing level.

**A well-conditioned relative action.** Fix one even, qubit-aligned
block in this suffix, and allow all $b!$ orders of its assigned
cells. In the ordinary case call the bare action $B_i$ the
permutation of neighboring slots, and $D_i$ the actual Young
action. In the shifted case take $B_i$ to be that permutation
times $v_i$, and $D_i=t_i$ of (2). Each pair has the same
projective multiplier, using consistent words. In both cases
$$
       \|D_i-B_i\|\le3/d .
$$
In the shifted case use the diagonal norm estimate of §5,
at most $\sqrt2/d$, and the off-diagonal correction at most
$2/d^2$. Telescoping a reduced word of length at most
$\binom b2$ gives
$$
 Z=\frac1{b!}\sum_{g\in S_b} D(g)B(g)^\dagger,\qquad
 \|Z-I\|\le3\binom b2/d<1/8 .
$$
Moreover $D(h)Z=ZB(h)$ by reindexing, since the two cocycles
cancel. Hence its polar $Z(Z^\dagger Z)^{-1/2}$ is an exact
unitary intertwiner on this packet. It acts evenly on the spin
axes, since each summand uses an even number of Majoranas.
The common external Jordan–Wigner string on a block cancels
in each summand. Thus the polars for separate blocks commute
with all the other blocks' actions.

To compile $Z$ as a clean block, prepare a uniform permutation,
apply the two controlled actions and undo the uniform preparation.
Compute the adjacent sorting decisions on a padded schedule of
$O(b^2)$ slots. Apply $B^\dagger$ and $D$ with opposite orders
of these same decisions, so no lift signs are missing. A local
$t_i$ is the rotor conjugation in §4. Any prefix parity string
for a single Majorana in this simulation can be read in
polylogarithmic gates using reversible interval parities on
the spin qubits. More explicitly, store the parity for each
dyadic interval as a coherent XOR into clean work. A fixed
Jordan–Wigner prefix uses $O(\log b)$ such records. A bit flip
updates all dyadic ancestors. For a two-qubit rotation one
may first XOR out the records affected by its two sites,
using their old bits, rotate the sites, then XOR the new
bits back into those records. This preserves the parity
encoding and costs $O(\log b)$ gates. Erase it at the boundary.
One can omit the common string outside the aligned block.
The resulting cost per controlled action is $\widetilde O(b^2)$.
[Spectral polar transformation, Theorem 26](https://arxiv.org/pdf/1806.01838#page=27)
with cutoff below $7/8$ uses logarithmically many block calls.
Use squared tolerances for compressed error to include leakage.
The whole set of blocks costs $\widetilde O(Mb)$ after
distributing error over calls and their adjoints. Applying one
polar to the tensor product of all the $Z$ matrices would lose
the constant lower bound on singular values.

**Placing the source.** Let $H$ be the product of the block
groups. For the ordinary target the source action $R(h)$ is
ordinary. Use
$$
           \psi\longmapsto |H|^{-1/2}\sum_{g\in H}
                           |g\rangle R(g)^\dagger\psi .
$$
This intertwines into the left regular action, with the source
data as spectator. Encode the group elements by permuting the
assigned cells of each packet starting from the public order.
This is reversible by ranking. Apply the packet polars to expose
the actual target action. For the shifted target the source is
the ordinary rectangle times the bare spin, after the global
change to $v_i$ of §4. Use only the ordinary rectangle action
in the formula and carry the spin unchanged. Now each bare
action is exactly regular times $v_i$ as required. For either
source the adjacent generator costs are polylogarithmic with
the same parity encoding as above. There is no factorial cost
in preparing the product of uniform permutations.

**What is covered.** For the exterior coupling one can directly
use the ordinary version on an ambient staircase with room for
$n+O(b^6)$ points. Put the $n$ input positions after a fixed
inactive prefix of length $O(b^6)$. The source on each adjacent
generator is an ordinary Young pair times the adjacent exterior
swap. After the construction move the active interval to the
first $n$ positions, in order, using $O(nb^6)$ ordinary adjacent
actions. Restrict to its prefix as in §3. Thus for any
polylogarithmic $b$ even the full exterior coupling on arbitrary
ordinary input shapes admits a quasilinear one-sided intertwiner
restricted to these block groups. This last statement allows
arbitrary ordinary output shapes supported by the chosen
ambient staircase on the block action. It cannot silently be
upgraded to $S_n$.

There is also a quantitative caution about local checks.
Use a coherent uniform offset $0,\ldots,b-1$ for the block cuts,
with possibly shorter first and last blocks, and retain the
offset as a spectator. In the ordinary target version each
generator fails to be covered at only one offset, so the
resulting isometry $V$ satisfies
$$
     \|V R(s_i)-\rho_{\rm out}(s_i)V\|\le2/\sqrt b
$$
for **every** adjacent generator simultaneously, before the
chosen synthesis error. Shorter edge blocks need no qubit
alignment for this ordinary application. The ambient staircase
can still exclude the trivial shape of $S_n$. On the trivial
source sector, present for example when the input is a row and
the exterior mask is empty, any output vector then has zero
group average, so the mean squared displacement under uniform
$g$ is two. Thus even a uniformly vanishing local defect can
coexist with a constant whole-group error. The packet tests
exercise windows crossing levels, the relative polar, and the
cocycle cancellations in both conventions.

## 7. Two fixed spin couplings at quasilinear area for unrestricted inputs

The [square converter](square-spin.md) uses homogeneous representations
for balanced inputs. For all input shapes there is an alternative
with two fixed **inhomogeneous** couplings. Here the output may contain
many distinct shapes. Neither fast coupling is known. The reduction
avoids both a length-sensitive exchange assumption and a square pad
of area $n^2$.

Let $n$ be even, rounding the original size up by one if necessary
as in the [signed orbit reduction](../reductions/phase-branches.md#5-one-signed-wedge-per-bit-with-no-tableau-sampler).
Put $r=\lfloor(\sqrt{8n+1}-1)/2\rfloor$. Use two public diagrams
$$
 \Lambda_i=\lfloor n/i\rfloor\quad(1\le i\le n),\qquad
 \Omega_i=\left\lfloor\frac{n-\binom i2}{i}\right\rfloor
                  \quad(1\le i\le r).
$$
Round each total up to even by extending its first row as needed.
Before rounding, $\Lambda_i$ is the largest possible ordinary
row $i$, since $i\lambda_i\le n$ and the remainder after forming
an $i$-row rectangle goes in row one. For strict shapes one has
$i\sigma_i+\binom i2\le n$. Each bound is attained by starting
with $i$ rows of consecutive lengths, the shortest of length
$\Omega_i$, and adding the remainder to row one. No strict shape
can have more than $r$ rows. The maxima themselves form a strict
shape since a shape attaining the maximum in row $i+1$ has a
strictly longer row $i$. Thus both pads have minimum even area
for containment of all prefixes in their respective conventions.
Summing gives
$$
 m=|\Lambda|=n\log n+O(n),\qquad
 M=|\Omega|=\tfrac12 n\log n+O(n)
$$
with natural logs, using $r=\Theta(\sqrt n)$. The minimality here
concerns one fixed diagram per type with unaltered prefix labels.

Suppose the following two one-sided isometries and their adjoints
on their images are available, at costs $C_1,C_2$.
$$
 [\Lambda]\otimes\overline A_m
    \longrightarrow\bigoplus_{\tau\ {\rm strict}} V_\tau\otimes W_\tau,
 \qquad
 A_M\otimes V_\Omega
    \longrightarrow\bigoplus_\nu[\nu]\otimes Y_\nu .
$$
The first arrow must supply the actual shifted tableau and spin
convention of §2. In particular the target representation includes
both associates when required. The copy spaces $W_\tau,Y_\nu$ are
arbitrary and their gauges need no coordination. Both arrows must
intertwine every generator on their respective inputs.

Every strict shape of size $n$ can occur at the intermediate
prefix for the full exterior coupling. Choose a spin constituent
$D$ of $V_\sigma$. The ordinary representation $D\otimes A_n$
has some constituent $[\lambda]$, hence $D$ occurs in
$[\lambda]\otimes\overline A_n$ by tensor reciprocity. The
disjoint shifted content spectra in §2 force that prefix label
in any first arrow on this subspace. The full exterior encoding
allows arbitrary states of the two spins.

Encode an exterior mask as the two basic spins $X,Y$ of §3.
Pad the input tableau to $\Lambda$, pad $Y$ with positive tail
parity and use the first arrow. **Restrict back to the first $n$
letters before padding again.** The shifted tableau has a strict
prefix $\sigma$ of size $n$. The first $n/2$ spin qubits with
that prefix carry $V_\sigma$ by (2), while all tail qubits, cells
and original output labels are spectators. The choice of even
$n$ avoids splitting a spin qubit. Store the prefix shape as
invariant data and append fresh cells in row order to reach
$\Omega$. Extending the rows from the top down preserves
strictness since the row above has its final length. Append
fresh spin qubits in the shifted convention. Pad $X$ with
positive tail parity to $M$ and apply the second arrow.
The ordinary output restricted to the first $n$ letters gives
the required one-sided exterior coupling. In the reversed circuit
the second call restores the exact padded input on the ideal image.
Removing its new suffix restores the first output with all its
original tails, so the first adjoint is used only on its own image.

The working sizes are public and every prefix split or append uses
reversible scans and sorting in $\widetilde O(n)$ gates. Using the
signed orbit on the exterior masks directly needs
$4(\lceil\log_2 n\rceil-1)$ uses of the combined coupling for $n\ge4$.
Thus the full transform would cost
$\widetilde O(n)+(C_1+C_2)\,4(\lceil\log_2 n\rceil-1)$, with
individual clean errors a sufficiently small multiple of
$\epsilon/\log(2n)$. The initial odd size can be handled by the
same fixed-point embedding as in that reduction.
Sizes one and two can be transformed directly.
The [envelope checks](../../../tests/test_mixed_spin.py) enumerate
all prefixes at even sizes through 24 and verify both minimal areas.
The [reference](../../../experiments/mixed_spin.py)
constructs the two envelopes only. No fast change of basis is inferred
from diagram containment.
