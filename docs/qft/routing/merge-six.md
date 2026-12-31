# Six local changes of basis for the scattering cell

Consider the [two-axis cell](merge-fusion.md) on $m$ letters with
arbitrary margins in the [crossed array](../recoupling/square-recoupling.md).
Let $X$ denote the ordinary crossed transform, $J$ the physical
scattering in ordinary corner coordinates, and $X_q$ the analogous
real Hecke crossed transform defined below, with $q=e^{-\pi g}$.
For every ordered triple of shapes there is **one** unitary
$L^t_{a,b}(g)$ on its Littlewood–Richardson (LR) multiplicity space
giving the exact formula
$$
 \boxed{ X J =
   \left(\bigoplus_T L^T_{S,\alpha}\otimes L^T_{R,\beta}\right)
    X_q
   \left(\bigoplus_{\kappa,\xi,\eta,\omega}
      L^R_{\kappa,\xi}\otimes L^S_{\kappa,\eta}
       \otimes L^\alpha_{\xi,\omega}\otimes L^\beta_{\eta,\omega}
   \right)^\dagger . }                                           \tag{1}
$$
All four external carriers are spectators. The **same** triple
uses the same $L$ on either axis, at either end and at all sizes.
At large $g$ an appropriate real Hecke convention gives
$$
    \|X_q-P\|_{\rm op}\le24 e_m,\qquad
    e_m=8\binom{m+1}2 e^{-\pi g},                                \tag{2}
$$
where $P$ is a signed permutation computable by ordinary RSK.
For a nonvacuous estimate take $24e_m<1$. The sign in a column is
$$
 (-1)^{N(T)+\sum_{\rm corners}N+\sum_{\rm margins}N},\qquad
 N(a)=\sum_i(i-1)a_i.                                           \tag{3}
$$
For four identical margins the last sum is even. Arbitrary LR
multiplicities, the cost of $X$ and the cost of $P$ still matter.

## 1. Exact binary maps

Use the [real Hecke convention](../reductions/hecke-barrier.md#1-basis-trace-and-conventions)
and write $F_q=F_m(\log q)$, $F=F_1$. Fix a cut of the positions
with child sizes $u,v$. A permutation is a mask of values together
with two standardized child permutations. In this encoding set
$$
 B_q=F_q (I_{\rm mask}\otimes F_{q,u}\otimes F_{q,v})^\dagger .
$$
Right Hecke multiplication inside either child acts on its
recording index alone, with no mask dependence. Indeed the
comparison of adjacent values is unchanged by standardization.
Therefore for each choice of orthonormal real restriction embeddings
$C^q_{a,b;t}$ there is an orthogonal $U_q$ with
$$
 B_q=(I\otimes C^q)(U_q\otimes I),\qquad
 U_q:(\mathrm{mask},p_a,p_b)\longrightarrow (t,p_t,e).
                                                                    \tag{4}
$$
Here $C^q$ synthesizes the parent recording tableau from both child
recordings and the copy label $e$. This follows by Schur's lemma
after undoing $C^q$. The restriction multiplicities are the ordinary
ones. For example, the isotypic projections of each parabolic are
continuous in $\log q$ by the finite matrix units from the child
Fourier transforms, so their integer ranks stay fixed. The transpose
word identity $F_q(w^{-1})= \operatorname{swap} F_q(w)$ gives the
identical maps when cutting values. Use $C,U$ for $q=1$.

Let $d=d_g$ from [the edge phases](frame-geometric.md#1-a-two-pulse-target)
and $D=d_a\otimes d_b$ acting on a pair of child tableaux.
For a tree with comb children joined at this cut write $Z$ for
the right-index matrix of its [right convolution](frame-tree.md#2-what-the-tree-computes).
The two-list gate $M$ commutes with permutations within the two
ordinary position children. Thus in child Fourier coordinates it
acts as $M_{a,b}$ on the mask and insertion indices with the child
recordings passive. Factoring the same tree in the two ways gives
$$
 (I\otimes C)(U M_{a,b}\otimes I)(D\otimes D)
       =(d\otimes Zd)(I\otimes C^q)(U_q\otimes I),               \tag{5}
$$
with implicit direct sums and wire reorderings. It follows that
$$
 \begin{split}
  C^\dagger Zd C^q D^\dagger &= I_{\rm child\ tableaux}\otimes L,\\
             U M_{a,b}D&=(d\otimes L)U_q .                       \tag{6}
 \end{split}
$$
In the first line $D$ is on the two child recording indices.
Move $C^\dagger$, $D^\dagger$ and $U_q^\dagger$ in (5) to compare
operators on the same decomposed space. One side preserves $t$ and
is the identity on the parent insertion carrier after dividing by
$d$. The other preserves $a,b$ and is identity on the two child
recordings. Their intersection consists precisely of the direct
sum of matrices on $e$ for each $a,b,t$. This proves the common
unitary $L^t_{a,b}$. Empty factors use identity.

## 2. Comparing the frames of a square

Write a permutation by its four standardized corner permutations
and four binary masks. Each position child specifies which positions
carry low values. Each value child specifies which values are in the
first position child. Define $\Phi^q_{\rm in}$ by applying the four
corner Fourier maps and then the four $U_q$ maps on these masks and
their pairs of corner indices. Define $\Phi^q_{\rm out}$ by the whole
$F_q$ followed by $C^{q\dagger}$ on both indices. Their quotient
$$
         \Phi^q_{\rm out}(\Phi^q_{\rm in})^\dagger=I\otimes X_q
$$
is independent of the four carriers by equivariance. An adjacent swap
in a value child acts just as on the corresponding binary input
in (4). Comparisons across position children are decided by the mask
and within a child they are standardized comparisons. The other
actions work identically. At $q=1$ this yields
$X$ with the [ordinary dimension factor](../recoupling/square-recoupling.md#1-the-nine-shapes-and-the-six-multiplicity-indices).

Use two fork trees with comb children on both axes. Before the
final cell the four corners have their comb scatters, then the
four edge merges act on the masks and child indices. This is a
valid order in the [two-axis identity](merge-fusion.md#2-the-two-trees).
The four combs supply one $d$ for each corner index. Thus (6)
gives, for the product before the last cell,
$$
      \Phi_{\rm in} W_{\rm pre}
           =(D_{\rm ext}\otimes L_{\rm in})\Phi^q_{\rm in}.
$$
Here $D_{\rm ext}$ is the product of the four external tableau
phases and $L_{\rm in}$ is the fourfold factor of (1).
For the whole product $W$, the same tree identity gives
$F W=(Z_{\rm val}d\otimes Z_{\rm pos}d)F_q$. Use the first
line of (6) on both axes to obtain
$$
      \Phi_{\rm out} W
           =(D_{\rm ext}\otimes L_{\rm out})\Phi^q_{\rm out}.
$$
Since $W$ is the physical cell after $W_{\rm pre}$, the two
external phase products cancel. This proves (1).

## 3. Making all the deformed labels classical at once

For $q\le 1/2$ replace each Fourier transform of size $s$ by the
[signed RSK permutation](../reductions/hecke-crystal.md), at
operator cost $e_s$. Denote this limit by a star superscript.
In particular $\|B_q-B^*\|\le e_m+e_u+e_v\le2e_m$.

Fix the child recording tableaux, for example to column reading.
Write the inverse RSK words on the selected alphabets and concatenate.
Ordinary RSK gives a parent insertion tableau and a parent recording
with the prescribed prefix and rectified suffix. All such recordings
occur and each allows every parent insertion tableau, by interval
restriction as in the [column-pair argument](../reductions/endpoint-pair.md#1-a-word-to-word-target).
Take the recording as label $e$. This is $U^*$ including the sign
$(-1)^{N(t)-N(a)-N(b)}$. In $C^*$ at the fixed child recordings
identify that label with its coordinate vector.

Take a convergent subsequence of the real orthogonal factors in
(4) as $q$ tends to zero. At the fixed child recordings the range
of $B^*$ in each parent is the full parent insertion space times
the span of those coordinate vectors. Rotate the limiting copy
basis so the second factor agrees with these vectors. Then the
first factor is exactly $U^*$. Undoing $U^*$ in $B^*$ shows the
rest of $C^*$ is also a permutation with positive entries, since
the signs in $U^*$ depend only on the three shapes. This proves
independence of the subsequence.

At positive $q$ orient each $C^q$ by the orthogonal polar choice
making the overlap of its fixed-recording columns with their
$C^*$ counterparts positive semidefinite. Projecting (4) gives
$$
 \|G U_q-U^*\|\le 2e_m,\qquad
 G=\bigoplus_t I_{p_t}\otimes(C^*_{\rm fixed})^\dagger C^q_{\rm fixed}.
$$
Since $G$ is positive and its singular values differ from one by
at most $2e_m$, we have $\|U_q-U^*\|\le4e_m$ and (4) gives
$\|C^q-C^*\|\le6e_m$. For the input frame the four disjoint
corner costs sum to at most $e_m$, and the four edge costs sum
to at most $8e_m$ since the margins on each axis partition $m$.
The output frame costs at most $e_m+12e_m$. Thus $22e_m$ already
suffices in (2). These norms include spectators and coherent
disjoint sums over corner lengths. The signs from the corners
and four $U^*$ factors combine with the whole RSK sign to give
(3), as each corner occurs in two edges.

## 4. Consequences and limits

For fixed corner shapes and a total shape $T$, every singular
value of the corresponding submatrix of $XJ$ is within $24e_m$
of zero or one. The number near one is the count of classical
arrows between the two sets if $24e_m<1/2$. This follows by
compression of (1), since all six factors preserve the respective
sets of shapes. When all four input couplings are multiplicity
free, each column goes to a single total shape up to this error.
Within it the ideal output is a **product** of the two outgoing
copy vectors. For a singleton total shape the column of $J$ is
therefore the corresponding row of $X$ up to phase and the same
error.

The [two-column obstruction](merge-probe.md) uses that last
consequence. The [marked permutation](merge-crystal.md) and
[marked scattering construction](merge-marked.md) exploit the
extra freedom in the two outgoing copy spaces instead. A fast
generic computation of those factors and the ordinary crossed
transform is open.

With [two arbitrary added diagrams](merge-diagrams.md) we can
still identify the exact classical arrows. This gives the product
conclusion at fixed corners even with unbounded incoming
multiplicities.
