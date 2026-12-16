# A single Hahn transform for all copies of the hook family

15 December 2026. Take four identical margins
$\rho=(2,1^{p-1})$, the width-one member of the
[rectangle-plus-one family](box-channels.md), and
$m=2p+2$ letters. There are $3p$ single and $p-1$ double
output shapes. The entire $(7p-4)$-dimensional crossed transform
uses **one growing Hahn transform** and a constant number of
bounded-dimensional operations. Both indices of every repeated
Littlewood–Richardson (LR) coupling are retained.

The elementary circuit costs $\widetilde O(m)$ gates. Using the
parameter-controlled quantum Hahn result cited in the
[one-row circuit, §3](../recoupling/hahn-circuit.md) gives polylogarithmic
cost for compact labels. These bounds apply to this family.
A general rectangle with both sides growing requires another
argument.

## 1. Refining both hooks

First work with the conjugated margin $h=(p,1)$. Reserve the
names $A,B$ for two blocks of $p$ letters each and $x,y$ for
two distinguished singletons. Use the same four named blocks
on the image and domain sides. Consider two binary trees
$$
       ((A,x),(B,y)),\qquad (((A,B),x),y).
$$
Call these the grouped tree and the comb. All leaves carry
one-row representations. The block names identify the same
positions under both orders, so moving $x$ past $B$ is part of
the basis comparison.

Use the [two-tree network](../recoupling/recoupling-tree.md) with each
tree paired with itself. The common input is a $4\times4$
nonnegative integer table $N$ with row and column margins
$(p,p,1,1)$ in name order $A,B,x,y$. An intersection with at
least one leaf has the one-row shape of its size and all its
applicable binary indices are unique. Process the nine pairs
of internal nodes in child-first order. At each use the
[crossed block (4)](../recoupling/square-recoupling.md) with array
$$
       \begin{array}{cc|c}
       \kappa&\eta&S\\
       \xi&\omega&\alpha\\ \hline
       R&\beta&T
       \end{array}.
$$
The four corners are consumed, the four margins are preserved,
and $T$ and its two coupling indices are produced.

Both complete networks give orthogonal frames for the same
Fourier map restricted to the vectors fixed by the two leaf
subgroups. Indeed each normalized input is the uniform vector
on one double coset. Its size is
$L_N=(\prod_i n_i!)^2/\prod_{ij}N_{ij}!$ with $n=(p,p,1,1)$.
The leaf invariants are the trivial vectors on every intersection.
As in §2 of the two-tree proof, interchanging the middle blocks
at each node contracts the ordinary overlaps to the matrix
coefficient of any representative between the two invariant
tree vectors. The squared density factors telescope to
$\Delta_T L_N$, since the leaf-by-leaf densities are
$1/N_{ij}!$ in the numerator and the two sets of leaf margins
give $1/n_i!$ in the denominator. This is exactly the coefficient
normalization of the uniform orbit. No table-dependent reweighting
is needed on changing trees.

Let $G$ be the first eight grouped operations followed by
restriction of all four root margins to $h$. Each of the two
choices $A,x$ and $B,y$ couples uniquely into $h$ on each
side. The restriction therefore leaves exactly the input labels
of the desired $K_h$. The rows of $G$ are orthonormal. **The
circuit uses $G^{\mathsf T}$** by supplying the four prescribed
margins and reversing the eight operations. It needs no successful
projection onto $h$.

Let $C$ denote the complete comb transformation. At each total
shape $T$, let $D_T$ express the two grouped hooks, coupled
with one chosen LR index, in the comb path basis of one
carrier. Use the same embeddings on both sides. Completing the
grouped network with its ninth operation $K_h$ and changing to
the comb basis gives the exact identity
$$
       C G^{\mathsf T}=\left(\bigoplus_T D_T\otimes D_T\right)K_h.
                                                               \tag{1}
$$
In particular all amplitude lies in the two decoder images.
This resolves the normalization and the coherent cleanup at once.

## 2. Only one node has growing dimension

In the grouped tree every nonroot split ends in a singleton.
All eight pairs used by $G$ have at least one such split. In
the comb only the pair $(AB,AB)$ has two splits without a
singleton. Its four margins are one-row shapes whose sizes
are determined by the live table sums. Its transform is the
signed, degree-reversed Hahn matrix of
[the one-row proof, §§1–2](../recoupling/hahn-circuit.md). Its dimension
is one plus the minimum of the four sizes, at most $p+1$.
The remaining eight comb operations are small.

Here are the local rules including the phases. Use positive
horizontal-strip vectors for couplings where the second
factor is a row and the ordinary positive Young branching
maps for a single letter. Empty factors act by identity.
Transposing the array interchanges the two trees in a real
scalar overlap. Thus, if applicable, put the terminal
singleton on the $\alpha$ side. An empty $\alpha$ or $\beta$
forces a unique output, with the same embedding on both sides
and coefficient $+1$. Otherwise $\alpha=(1)$.

* For $\beta$ a row, the one-letter horizontal induction of
  [the stream proof, §2](../induction/batched-induction.md) applies.
  Its normalization agrees with the [signed tile, (1)](../induction/two-dimensional.md)
  by substitution of the row densities in the crossed formula.
  When $R\subseteq S$, the input is either a match
  ($\kappa=R$) or one removable box of $R$. Filter removable
  rows by the horizontal condition on $S/\kappa$ and addable
  rows of $S$ by the same condition on $T/R$. Use the positive
  constant column of the interlacing matrix for a match.
  At addable content $u$ and removable content $v$ the remaining
  entries have sign $\operatorname{sgn}(u-v)$ and positive
  Cauchy weights. Every shape has at most four rows, so both
  lists have bounded length. If $R\nsubseteq S$, the unique
  box outside $S$ is forced to pass the entire incoming row.
  The output adds that box to $S$ with coefficient $+1$.
  In the Young word each swap must move this box one position
  to the right and has positive off-diagonal coefficient.
  The overlap is positive and the block is scalar.
* The only remaining nonempty case is on a grouped wing with
  $\beta=(b,1)$, $b\ge1$. Here $S$ meets the long leaf of
  the split ending in the singleton, so $S,\kappa,\eta$ are
  rows. To obtain a hook from $\eta,\omega$ the singleton
  must belong to $\omega$. Thus $\omega=(1)$,
  $\xi=\varnothing$, $\eta=(b)$, $R=\kappa$, and
  $S=(s)$ with $s=|R|+b$. Only $T=(s,1)$ contains $\beta$
  and extends $S$ by one box. To fix the sign, realize
  $[(s,1)]$ in the zero-sum coordinates on $s+1$ letters.
  For a row followed by a hook, embed the hook by extending
  its zero-sum vector by zeros on the leading row. The
  row-reading vector for $[(b,1)]$ is proportional to
  $(1^b,-b)$, where the first $b$ coordinates are ones.
  The two vectors in the overlap are proportional to
  $(0^{|R|},1^b,-b)$ and $(1^s,-s)$, with positive dot
  product $b(s+1)$. The middle interchange is trivial and
  the crossed scalar is $+1$. This zero-extension convention
  agrees with the positive Young ordering, since the vectors
  with their second-row letter at $k$ are the normalized
  $(1^{k-1},-(k-1),0^{s+1-k})$.

In the comb, a pair with just one singleton split and the other
split $AB$ always has a row on the other terminal edge. In the
grouped case the other terminal edge can itself be a hook because
it includes one long leaf and one singleton. These observations
exhaust the list. The test implementation takes the equivalent
one-row Hahn shortcut whenever all four margins are rows.

## 3. Decoding both repeated indices

At fixed $T$ use the comb paths
$$
   (p)\xrightarrow{\text{horizontal }p} L
       \xrightarrow{x} M\xrightarrow{y} T .
$$
There are at most twelve paths, since $T$ has at most four
removable rows and $M$ at most three. They span the
$S_A\times S_B$ invariants in $[T]$. Use the positive Pieri
convention above. Write $u,v$ for the contents of the two
last boxes on each path. The adjacent swap $W=(x,y)$ has
diagonal $1/(v-u)$ and positive off-diagonal
$\sqrt{1-1/(v-u)^2}$ between the two paths with the same $L$
when there are two. Put $J=\operatorname{diag}(u)$.

Let $P_{Bx}$ project onto the symmetric representation of
$B\cup\{x\}$. At fixed $M$ this is zero unless $M/(p)$ is
horizontal, in which case it is $ww^{\mathsf T}$ with positive
entries given by
$$
 w_{L,M}^2=\frac1{p+1}\prod_{c\in L/(p)}\left(1+\frac1{u-c}\right).
$$
The formula follows by splitting the last box from the positive
horizontal word. For consecutive contents $a,\ldots,b$ in a row
the product is $(u-a+1)/(u-b)$, so only a bounded number of
factors are needed. In the invariant basis, symmetrization on
$B,x$ is also $(I+\sum_{i\in B}(i,x))/(p+1)$ by the coset
decomposition. The analogous formula on $A,x$ adds to this
to give $(2I+J)/(p+1)$ by the Young content rule for the
Jucys–Murphy element of $x$. Thus the hook projectors are
$$
   Q_{Ax}=I-\frac{2I+J}{p+1}+P_{Bx},\qquad
   Q_{By}=I-WP_{Bx}W .
$$
Indeed adding a singleton to a row gives only the longer row
and the hook. The two projectors commute because they concern
disjoint sets of letters. Their product $P$ has rank
$c^T_{h,h}\in\{0,1,2\}$ by the [copy classification](box-channels.md)
and simultaneous diagram conjugation. Each hook contains just
one fixed vector for its long row subgroup, which explains why
each LR copy contributes a single dimension here.

Define $D_T$ by taking a column of $P$ at a largest diagonal
entry, normalizing it, subtracting its outer product from $P$,
and repeating until the rank is exhausted. Use the first path
in lexicographic order in an exact tie. This chooses the LR
gauge on the common copy space. Each nonzero pivot is at least
$1/12$ on the diagonal, and $D_TD_T^{\mathsf T}=Q_{Ax}Q_{By}$.
The two copies need no measurement to distinguish them. Complete
the columns to a real orthogonal matrix and invert it on each
path register. By (1) the result is exactly a pair of copy
indices and zero workspace, including for superpositions of
the two copies. No rank-zero branch is reached in the ideal
calculation.

## 4. Returning to the original diagrams

Choose the intertwiner $J_\nu:[\nu]\to[\nu']$ on tableaux by
transposing the tableau and multiplying by the sign of the
permutation of its entries in row-reading order. Here $\nu'$
denotes diagram conjugation. Transposing negates the content
differences, and exchanging adjacent incomparable letters
negates the tableau sign. Thus
$J_\nu\pi_\nu(g)=\operatorname{sgn}(g)\pi_{\nu'}(g)J_\nu$.
Transport each binary embedding $U$ to
$J_{\rm target}U(J_{\rm left}\otimes J_{\rm right})^\dagger$,
including both columns of the chosen copy basis.

In the ordinary four-leaf overlap all inner intertwiners cancel.
The remaining middle block interchange has sign
$(-1)^{|\xi||\eta|}$. Densities are unchanged. In this
transported convention the circuit on $\rho$ is consequently
$$
 K_\rho=
    \left(\bigoplus_T D_T^{\mathsf T}\otimes D_T^{\mathsf T}\right)
    C G^{\mathsf T}\,
    \operatorname{diag}_{\rm inputs}(-1)^{|\xi||\eta|},          \tag{2}
$$
where the input and output diagrams are relabeled by transpose.
Apply this sign **before** consuming the corners. Its parity
varies across columns. A separately chosen Young gauge may
also require the four binary edge signs and a real change of
copy basis on each output index.

## 5. Coherent gate count and checks

Encode working diagrams by at most four row lengths and conjugate
diagrams by column lengths. The two trees have fixed size. At each
node reversibly replace the old corner labels by their local basis
index and clear the old labels by reconstruction from that index
and the preserved margins. Do this before mixing. For the one
large node the index is the shifted upper-left count. After the
Hahn operation it is the lower row length of the total. At a
small node use the fixed-size lists of §2. Unpack in the new
basis and erase the index by its inverse labeling. The reverse
grouped tree restores the full leaf table, which the forward comb
consumes. All aggregate sizes involving a leaf can be reconstructed
from the table at the tree change. No table copy or old corner
size survives. The decoder uses $T$ as an unchanged control.

For a public cap on $m$ and clean operator error $\epsilon$,
the small matrices require a constant number of arithmetic
operations on $O(\log m)$-bit integers and square roots, followed
by a bounded number of rotations. This includes filters, pivot
choices and an orthogonal completion using the same residual
projector rule. For exact comparisons, the expressions have
bounded algebraic degree and polynomial height because the
number of arithmetic and radical operations is fixed. Clearing
denominators and applying the root bound to the reciprocal of
a nonzero algebraic difference separates it from zero by
$m^{-O(1)}$. Thus exact ties can be detected with a public
logarithmic guard precision. One may also use fixed-degree
algebraic arithmetic. A bounded-dimensional orthogonal matrix
can be decomposed by Givens rotations, skipping exact zeros and
retaining diagonal signs. With $O(\log(m/\epsilon))$ bits up to
constant factors, arithmetic, angle evaluation, synthesis and
their controlled inverses cost $\operatorname{polylog}(m/\epsilon)$
gates. Uncompute all such records from unchanged controls.
Give each of the constant number of operations a constant fraction
of the error budget. The clean isometry errors add by telescoping,
including leakage from the ideal path subspace.

The [elementary half-spin construction, §4](../recoupling/hahn-circuit.md)
implements the only growing matrix in $\widetilde O(m)$ gates,
including path erasure. With the [parameter-controlled quantum
Hahn result, §3](../recoupling/hahn-circuit.md) this becomes
$\operatorname{polylog}(m/\epsilon)$ on compact shape labels.
An expanded row-list representation can cost $\widetilde O(m)$
to convert. Neither implementation uses postselection or
amplification of the hook projection.

The [dense reference](../../../experiments/box_hook.py) evaluates (1)
by enumerating tables. The [tests](../../../tests/test_box_hook.py) compare
every signed matrix entry with independent Young subduction for
$p=1,2,3,4$ in both orientations. They determine copy rotations
by embedding the comb paths into the full Young representation,
moving $x$ through $B$, and applying the tableau sign
intertwiners where needed. They also compare the projectors to
actual permutation averages through $p=3$ and test every total,
including rank zero, at $p=4,16,64$. In a separate full run at
$p=32$ the 220-channel matrix had maximum entrywise Gram error
$1.56\cdot10^{-15}$ or less and pre-decoding Frobenius leakage
$4.34\cdot10^{-15}$ or less. These are checks of the algebraic
network. The full finite-gate circuit has yet to be compiled.
