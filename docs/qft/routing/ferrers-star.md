# One collective color row in quasilinear gates

Take the [positive residual words](ferrers-hits.md#6-only-logarithmically-many-color-changes-are-needed).
Write $\alpha$ for a partition of $n$, $c_i=\alpha_i-i$, and
$\mathcal H_j$ for words of histogram $\alpha-e_j$. Restrict to
any residual $S_{n-1}$ types $\sigma$ satisfying
$$
             \sum_{b\le h}\sigma_b\le 1+\sum_{b\le h}\alpha_b
                     \quad\text{for every }h.                   \tag{1}
$$
For fixed $i<r$, include any subset $J\subseteq(i,r]$ of
nonempty slices. Define
$$
       T=(F_{ji})_{j\in J}:\bigoplus_{j\in J}\mathcal H_j
                   \longrightarrow \mathcal H_i,\qquad
       B=\sqrt{2(c_i-c_r+2)} .
$$
Here $F_{ji}$ changes one residual $i$ to $j$, summed over slots.
The [collective row estimate](ferrers-hits.md#a-row-bound) gives
$\|T\|\le B$ on (1).

**Claim.** There is a bounded-arity unitary whose clean block
approximates $T/(2B)$ and whose reverse block approximates
$T^\dagger/(2B)$, each with operator error $\epsilon$ on (1),
including leakage. Its cost is $\widetilde O(n)$ gates with logarithms
in $n$ and $1/\epsilon$. Both the histogram and the indices may be
coherent controls. The construction gives a bounded extension
outside the promise. It need not implement the particular hard
singular-value clip of the [path estimate](ferrers-hits.md#7-a-second-failure-and-a-cap-on-the-full-extension).
For a signed word apply sorting parity in each basis.

Two different facts make the cost possible.

* The sweep through many packets has a derivative equal to the
  desired row. Its convergence radius can be bounded with the
  norm of a triangular part of the **collective Gram matrix**.
* A large central color can occur opposite very many small colors.
  For a packet of these, hide the central color and use one
  symmetric list of the remaining occupied sites. A simultaneous
  transfer becomes removal from a single spatial mode. There are
  at most two particles in this mode on the required subspace.

## 1. Extracting a row from an ordered sweep

Suppose $X=(X_1,\ldots,X_p)$ maps disjoint input spaces into a
common center, with $\|X\|\le1$ on a direct sum of subspaces
reducing all the individual stars. Use ideal gates
$$
        U_h(s)=\exp\!\left[s\begin{pmatrix}0&X_h\\-X_h^\dagger&0\end{pmatrix}\right]
$$
on the center and leaf $h$, with identity on other leaves. It
suffices to implement the gates for real $|s|\le 1/2$ on the
reducing subspaces. Write $Y(s)$ for the leaves-to-center block
of $U_p(s)\cdots U_1(s)$. Then $Y'(0)=X$.

The following bound avoids an error constant exponential in $p$.
For $|s|\le1$ complex set
$$
  S_h=\operatorname{sinc}(s\sqrt{X_h^\dagger X_h}),\qquad
  D_h=\frac{1-\cos(s\sqrt{X_h^\dagger X_h})}{s^2 X_h^\dagger X_h},
$$
using the series at zero. Their norms are at most 2 and 1,
respectively. For leaves $x_h$ and initially zero center the
increment at step $h$ is $X_h u_h$ where
$$
   u_h=s S_h x_h - s^2 D_h\sum_{k<h}X_h^\dagger X_k u_k .
$$
Indeed the incoming center is the sum of earlier increments.
Thus with $S,D$ block diagonal and
$\Gamma_{hk}=[k<h]X_h^\dagger X_k$,
$$
        Y(s)=s X(I+s^2 D\Gamma)^{-1}S .                         \tag{2}
$$
After padding to a power of two, the strict lower triangle is a
sum of $\lceil\log_2 p\rceil$ levels of disjoint rectangles, one
right-half versus left-half rectangle per interval at a level.
Every rectangle is a compression of $X^\dagger X$. Hence
$\|\Gamma\|\le\lceil\log_2 p\rceil$ and
$$
 \|Y(s)\|\le 4|s|\quad\text{for}\quad
 |s|\le R=\frac1{2\sqrt{1+\lceil\log_2 p\rceil}} .              \tag{3}
$$
One can use a public upper bound on $p$.

For integer $d\ge1$ take $h=R/(2d)$ and the centered formula
$$
    K=\sum_{k=1}^d b_k\big(Y(kh)-Y(-kh)\big),\qquad
    b_k=\frac{(-1)^{k+1}(d!)^2}{kh(d-k)!(d+k)!}.                \tag{4}
$$
These are the derivative weights obtained by differentiating
the Lagrange basis on the $2d+1$ nodes. They are exact through
degree $2d$. By (3) and the Cauchy coefficient bound, the omitted
Taylor tail at each node has norm at most $4R\,4^{-d}$.
The weight sum $\Lambda=2\sum_k|b_k|\le 4d H_d/R$, where
$H_d=\sum_{k=1}^d 1/k$. Thus $d=O(1+\log(1/\eta))$ gives
$\|K-X\|\le\eta$. Prepare a superposition of nodes with
probabilities proportional to absolute weights, insert their
signs, run one controlled sweep and unprepare. This gives the
clean block $K/\Lambda$. All bounds hold on the stated
subspaces and on both adjoints.

### Restoring a constant normalization

This step can be omitted if a polylogarithmic block scale suffices.
Use the Hermitian dilation $Z=\left(\begin{smallmatrix}0&K\\
K^\dagger&0\end{smallmatrix}\right)$ of the block, of global
norm at most $\Lambda$. A copy of the block circuit and its reverse
controlled on the direction give a block of $Z/\Lambda$.
Run $\exp(\pm i Z)$ to high precision at cost polynomial in
$\Lambda$ and the logarithm of inverse error. For clarity,
subdivide the time into $O(1+\Lambda)$ segments, each so short
that the absolute weight of its Taylor series in $Z/\Lambda$
is at most two. Use separate clean flags for the powers, truncate
at logarithmic degree and pad the sum to weight two with cancelling
terms. If the resulting block is $A$ then one round of oblivious
amplification gives $3A-4AA^\dagger A$ by two reflections in the
clean space. At $A=U/2$ this is exactly $U$ for unitary $U$.
With block error $\delta$ the final block error is $O(\delta)$
and garbage norm $O(\sqrt\delta)$, so inverse polynomial precision
in the total target error suffices. This also implements any
constant-time star with a constant-scale block.

The two phases now give a block of $\sin Z$ at scale one.
The positive coefficients of the odd series for $\arcsin$ sum
to $\pi/2$. On the reducing subspaces $\|Z\|\le1+\eta$,
so $\|\sin Z\|\le\sin(1+\eta)<1$ for $\eta\le 1/8$.
A logarithmic truncation of $\arcsin(\sin Z)$ therefore gives
$Z$ there to error $O(\eta)$, with weight padded to two.
This proves the claimed scale. All these operations can use ideal
reducing extensions first and then a telescoping circuit error
estimate. For this argument finite precision deviations are charged
as isometry errors of the executed gates, including unused flags.

## 2. A simultaneous transfer by annihilation

Write $a=\alpha_i$. For a packet $P\subseteq J$ put
$w=\sum_{j\in P}\alpha_j$ and $M=a+w-1$. Fix the sites and
letters outside $\{i\}\cup P$. In all active slices the remaining
$M$ sites are the same, so replace their names by ranks in $[M]$.

In slice $i$ encode every word as a **normalized symmetric list**
of its $w$ pairs $(j,u)$ with $j\in P$ at site $u$. All omitted
sites have color $i$. In slice $j\in P$ use a list of length $w-1$
and keep the leaf name $j$. Write $V$ for the central isometry
and $W$ for the joint leaf isometry. In the ambient symmetric
tensor space site ranks may repeat. Let $a_j$ annihilate the
one-particle state $|j\rangle|+_M\rangle$, with
$|+_M\rangle=M^{-1/2}\sum_u|u\rangle$. On a length-$w$ symmetric
tensor this is $\sqrt w$ times contraction on the first pair.
Consequently
$$
           \sum_{j\in P}|j\rangle a_j V
                   =W T_P^\dagger/\sqrt M .                     \tag{5}
$$
Each particular occupied site appears first with amplitude
$1/\sqrt w$, and deletion preserves distinct site ranks. This
last property holds for **every subsequent deletion** as well.

Let $N=\sum_{j\in P}a_j^\dagger a_j$ count particles in the
uniform spatial mode, irrespective of color. On the center of (1)
any three annihilations vanish. Indeed they give the corresponding
three $F_{ij}$ operators divided by $M^{3/2}$, now with the three
deleted sites filled by $i$. The first $i$ color counts would sum
to $\sum_{b\le i}\alpha_b+2$, forbidden by (1). This argument
can be applied separately with fixed exterior words, since those
projections commute with the replacements. Equivalently, summing
the squared norms over ordered triples gives the expectation of
$N(N-1)(N-2)$. Thus $N\le2$ **exactly** on the encoded central
subspace. With no extra one in (1) the same proof gives $N\le1$.

It follows that
$$
    W^\dagger\left(\sum_{j\in P}|j\rangle a_j\right)
           [N\le2] V/\sqrt2                                   \tag{6}
$$
is a contraction everywhere and equals $T_P^\dagger/\sqrt{2M}$
on (1). The encoded pair operation and the cutoff commute with
every permutation of active sites. Permutations moving one active
set to another merely relabel the ranks, leaving the uniform mode
fixed. The direct sum of (6) therefore intertwines the full
residual permutation action, so all its isotypic subspaces reduce
the two directions. In particular its adjoint equals
$T_P/\sqrt{2M}$ on (1), including the entire output vector.
Using a creation operator on the ambient list without the output
compression would introduce collisions.

### Physical implementation

Make the symmetric list by preparing a
[uniform permutation](band-routing.md) of the distinct pairs
and erasing the permutation by their sorted ranks. On every site
register change basis to send $|+_M\rangle$ to a distinguished
marker. Count the markers and stably move them to the front.
By full pair symmetry the pattern of their positions factors
as the uniform subset of its size. Unprepare that pattern, for
example by the [binary word transform](../growth/hook-recursion.md#1-the-signed-word-transform)
on the one-row representation.

On $t=1,2$ markers, move the first marker's color into the leaf
name with success amplitude $\sqrt{t/2}$. For other counts give
zero success. The first marker is a uniformly chosen occupied
uniform-mode particle in symmetric tensor coordinates. Restoring
the pattern for $t-1$ markers implements precisely annihilation
divided by $\sqrt2$, including coherent superpositions of the
color counts. Undo the one-site basis changes on the remaining
list and compress with $W^\dagger$. The marker count erases
against the new count plus one on success. Sorting and its
reverse, uniform intervals, and the pattern operations all cost
$\widetilde O(M)$ gates. Compression means the clean corner of
the reverse isometry circuit, with success flags for validity.

## 3. The cost of the sweep

For each $j$ with $\alpha_j>a/2$ make a singleton. In the active
pair of slices, fix the union of the sites of colors $i,j$ and
apply the [binary spin transform](merge-spin-frame.md) on that
union. In spin $s$ and magnetic weight $z$ in leaf $j$ (color
$i$ is up), $F_{ji}$ has coefficient
$\sqrt{(s+z)(s-z+1)}$ between the two weight lines, by the
spin lowering rule. Rotate the pair with this coefficient divided
by $B$ as generator and invert the transform. Missing partners
have coefficient zero. This implements the star exponential in
$\widetilde O(a+\alpha_j)$ gates regardless of how small the
content gap is.

Here arbitrary magnetic weights work coherently. On appending a
qubit to spin $d-1/2$, accumulate the new magnetic weight $z$
from the old weight and the up or down bit. At fixed $z$ use
the inverse of the real coupling matrix
$$
   \begin{pmatrix}\sqrt p&-\sqrt{1-p}\\
                   \sqrt{1-p}&\sqrt p\end{pmatrix},
             \qquad p=(d+z)/(2d),
$$
whose columns are the choices of total spin $d,d-1$. The
extremes $z=\pm d$ use just the first column on the allowed
input bit. Update the spin from the emitted choice and retain
the choice as a path bit. The final path determines all spins,
so prefix arithmetic can be undone. The weights are updated in
place and retained only at the current tip. This defines one
unitary for all incoming weights. For a legal pair of slices
the last weight and the slice determine each other. One can
erase the weight, rotate the slice, recompute the new weight
and invert the coupling scan. The lowering convention of the
matrix is positive for each path.

Group the other colors greedily into packets of mass $w\le a$.
Every closed packet except possibly the last has mass above
$a/2$. If any of these colors exist, $c_i-c_r\ge a/2$, so
$\sqrt{2M}/B\le2$. Equation (6) and the constant-time simulation
in §1 therefore implement the exponential of each packet star at
the desired scale $B$, with cost $\widetilde O(a+w)$. All
packet stars preserve (1). Their concatenated row divided by
$B$ has norm at most one there. This proves the hypotheses of
§1 with total sweep cost $\widetilde O(n)$.

For a fixed circuit layout run public dyadic bands $A\le a<2A$,
activating only the correct band. In each use $O(1+n/A)$ packet
slots of capacity $O(A)$, including singletons. The packet
schedule uses the unchanged histogram and subset mask and is
computed by a scan. Pack residual site names, sorted by color,
into packet slots, keeping one shared central list and the
distinguished slice label. A gate on a packet operates only
when that label is the center or a member of the packet, a test
unchanged across the gate. It can rerank the union locally and
return the updated names to their sorted lists. Unpack once
after the sweep. Sizes change by at most one per color and
empty slots take identity gates. Sorting, padding, membership
tests and reversing the schedule cost $\widetilde O(n)$ in all
bands together. No dynamic indexed memory is used.

## 4. The opposite orientation

A second useful row has center $j$ and leaves $i<j$,
$A_j=(F_{ji})_{r\le i<j}$. Its leaf words have histogram
$\mu+e_i$ and center words $\mu+e_j$, where
$\mu=\alpha-e_r$ and the alphabet can include trailing zeros.
For **any** common reducing subspaces with collective bound
$\|A_j\|\le B'$, the construction in §1 gives a block at
scale $2B'$ in $\widetilde O(n)$ for $O(n)$ colors. Here
$B'>0$ is an efficiently computable scale with polynomially
bounded reciprocal. Only singleton spins are needed since
$\sum_{r\le i<j}(\mu_i+\mu_j+1)=O(n)$.
Group leaves by the dyadic band of $\alpha_i+1$ and allocate
$O(1+n/A)$ slots in band $A$ as above. The shared center fits
in each occupied band because $\alpha_j\le\alpha_i$.

For example on total word type $\alpha$ one can take
$B'=\sqrt{c_r-c_j-1}$ when the gap exceeds one. On any leaf
$k<j$ the first $j-1$ counts already saturate dominance, so
$F_{ij}$ kills that leaf for all $i<j$. Commuting the raising
and lowering operators gives
$$
             (A_j^\dagger A_j)_{ik}
                   = F_{ik}-[i=k]\alpha_j .
$$
Let $d=j-r$. Restrict the color action to $r,\ldots,j-1$.
Every constituent $\nu$ has $\nu_1\le\alpha_r$ by dominance
at $r$ with the earlier counts fixed. On the tensor product
with the dual defining representation, the operator with blocks
$F_{ik}$ is minus the cross term of the quadratic Casimir
$\tfrac12\sum_{ik}F_{ik}F_{ki}$. The dual Pieri constituents
are $\nu-e_l$, allowing a negative final part. Subtracting the
Casimir values
$\tfrac12\sum_l\nu_l(\nu_l+d+1-2l)$, with $d/2$ on the dual,
gives eigenvalues $\nu_l+d-l$. This bounds the Gram matrix
by $\alpha_r+d-1-\alpha_j=(B')^2$.

This is access to one row, including a coherent direct sum of
row choices with the choice retained. The [batching argument](ferrers-batch.md)
combines the centers, composes the branch changes and erases
the original box. Evolving the full hit count requires a
separate estimate.

## 5. Finite checks

The [matrix reference](../../../experiments/ferrers_star.py) and
[tests](../../../tests/test_ferrers_star.py) check (3) and (4)
with complex blocks through 31 leaves. On $(3,1,1,1)$ and
$(4,2,1)$ the mode cutoff changes the matrix, but the only
excluded residual type is the symmetric one. Both restricted
actions agree after the cutoff, including for the repeated
species in the second example. The tests also compare the
lowering rule against the literal sum of qubit flips at every
magnetic weight through seven qubits.
