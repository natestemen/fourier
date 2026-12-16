# A full Young QFT from one fixed Kronecker coupling

Take the real Young basis and the convention
$$
 \langle\lambda,P,Q|F_n|g\rangle
    =\sqrt{d_\lambda/n!}\,\rho_\lambda(g)_{P,Q}.
$$
This is a cost-preserving reduction for **all** permutations. It does
not supply a fast Kronecker circuit. It uses the ordinary Kronecker
product of two representations of the **same** symmetric group, in
contrast to the subgroup products in the [two-tree reduction](../recoupling/recoupling-tree.md).

For $n\ge2$ let $a_i=\lfloor n/i\rfloor$, $1\le i\le n$. Let $N$
be the least even integer at least $\max(2n,\sum_i a_i)$, and put
$$
  \Lambda=(a_1+N-\textstyle\sum_i a_i,a_2,\ldots,a_n),
             \qquad B=(N/2,N/2).
$$
Suppose a unitary with clean input ancillas extracts the Young irrep
and its full standard index for the diagonal $S_N$ action on
$[\Lambda]\otimes[B]$. It may store every multiplicity in **any**
coherent encoding, even in the original registers. Each call and its
inverse cost $C(N,\delta)$ with operator error $\delta$. Then
$$
 \boxed{\displaystyle
  F_n:\quad 4\lceil\log_2 n\rceil\,C(N,\delta)
                 +\widetilde O(n)\ \text{gates},\qquad
  \delta=\Theta(\epsilon/\log(2n)).}
$$
Here $\epsilon$ is the requested clean isometry error, logarithms of
inverse error are hidden, and $N=O(n\log(2n))$. Workspace per call
can persist throughout a forward extraction. The reverse circuit still
uses only a logarithmic number of copies of this workspace. One can
also replace $B$ by a second copy of $\Lambda$. Thus a quasilinear
implementation of **one prescribed pair per size** suffices. The
converse in §5 makes the exponent threshold an equivalence.

The [square-mask reduction](square-mask.md) further replaces both factors
by the same square of linear area. It uses either two accessible
inverse copies or the additional uniform rectangular tableau circuit.

## 1. The precise one-sided condition

For a unitary representation $D$ of $S_m$ on a space $V$ require
an isometry $U$ satisfying
$$
 U D(g)=\left[\bigoplus_\sigma(\rho_\sigma(g)\otimes I)\right] U.
                                                               \tag{1}
$$
The first output fields are $\sigma$ and a tableau in the standard
Young convention. Equivalently, on each isotypic summand the map
is the identity on the Young carrier times a common isometry on
the multiplicity space. This follows from Schur's lemma by taking
matrix entries on the spectator fields. It allows arbitrary complex
phases shared within a copy, with no algorithm for reading a copy
index. A routine merely appending an index to a state that still
transforms on its original carrier can fail (1). Probabilities of
basis outcomes alone are insufficient.

For the left regular action write
$|b_{\lambda,P,Q}\rangle=F_n^\dagger|\lambda,P,Q\rangle$.
A map $U$ as in (1) gives
$$
       U|b_{\lambda,P,Q}\rangle
          =|\lambda,P\rangle\, |L_\lambda(Q)\rangle              \tag{2}
$$
with an unknown isometry $L_\lambda$ on the second coordinate.
In particular the old input state need not remain readable.
The next two steps remove this entire extra register coherently.

## 2. An explicit clean Fourier seed for every shape

Write $R,C$ for the row-reading and column-reading standard tableaux of
$\lambda$. Let $H$ permute positions inside the successive rows of $R$
and $K$ permute positions inside the successive columns of $C$. Let
$w$ send each column-reading number to the row-reading number of the
same cell. The identity is
$$
 \boxed{\displaystyle
  |b_{\lambda,R,C}\rangle=
       \frac{1}{\sqrt{|H||K|}}
         \sum_{h\in H,\,k\in K}\operatorname{sgn}(k)|h w k\rangle .}       \tag{3}
$$
All terms are distinct. Indeed $H\cap wKw^{-1}$ fixes the row and
column of every cell. Under left $H$ the right side is invariant,
and under right $K$ it transforms by sign. A shape $\nu$ in this
sector must dominate $\lambda$ by horizontal Pieri. In fact the
first $j$ such strips have at most $j$ rows and total size
$\lambda_1+\cdots+\lambda_j$. Similarly $\nu'$ must dominate
$\lambda'$ by vertical Pieri, so $\nu=\lambda$. Equality forces
each initial strip union to fill the first $j$ rows, and likewise
the first $j$ columns on the other side. These chains are unique
and their standard vectors are $R,C$ up to phase.

To check the sign, the coefficient at $w$ on the right is positive.
Pass from column to row order by a shortest adjacent sorting sequence.
Both orders are linear extensions of the diagram. Every inversion
exchanged is incomparable, hence each off-diagonal Young coefficient
is positive. The sequence realizes $w$ on the labels of $C$. No
path with a diagonal choice can reach $R$, as this would give a
shorter adjacent expression for $w$. Thus
$\langle R|\rho_\lambda(w)|C\rangle>0$ as well.

The whole construction is controlled by a single retained copy of
$\lambda$. Generate independent uniform permutations on all the
row and column segments by factorial digits and the
[permutation conversion](../../../NEW_METHODS.md#146-an-actual-peripheral-improvement-near-linear-permutation-encoding).
For example the $i$th digit in a segment starting after position $b$
takes values $b+1,\ldots,b+i$ in the global insertion decoder. Record
column permutation parity as a phase. Sort cells to compute $w$ and
compose. From $g=h w k$ the input column of $x$ and the output row of
$g(x)$ specify the cell with column-reading rank $k(x)$. Its row-reading
rank is the input of $h$ with value $g(x)$. Thus all temporary
permutation registers can be cleared by sorted joins. Empty segments,
trivial shapes and variable sizes use padded arrays and prefix counts.
The charge is $\widetilde O(n)$ bounded-arity gates including cleanup.
The support of (3) does not entail a rejection probability.

## 3. Four uses remove all opaque multiplicities

The following is first checked on the Fourier basis and then extended
linearly. Keep the shape as needed by copying it into controlled work
and erasing duplicates against identical output labels.

1. Apply $U$, save $P$ by transferring it out of its slot, and insert
   $C$ in that slot. Apply $U^\dagger$. By (2) this yields exactly
   $|b_{\lambda,C,Q}\rangle$ with clean input ancillas.
2. Invert the permutation label by sorting. Reality and orthogonality
   transpose the two indices. Apply $U$ again, giving
   $|\lambda,Q\rangle |L_\lambda(C)\rangle$.
3. The remaining state $|L_\lambda(C)\rangle$ depends on the shape
   alone. The circuit (3) followed by $U$ prepares
   $|\lambda,R\rangle |L_\lambda(C)\rangle$. Supply the fixed shape
   and $R$ from the retained label, run that preparation backwards
   and clear all its work. The saved index and newly exposed one
   are exactly $P,Q$.

No stage estimates a small representation weight or postselects the
trivial isotypic component. Replacing a tableau index is safe in step 1
because the range of (2) contains every carrier vector with the same
spectator. Each inverse is used on its ideal image. If an implementing
unitary agrees on the specified input subspace to error $\delta$, its
adjoint has the same error on the corresponding ideal image by unitarity.
Thus a clean hybrid argument includes leakage on arbitrary superpositions.

## 4. Binary labels and a fixed Kronecker pair

Let $k=\lfloor n/2\rfloor$, $b=\lceil\log_2 n\rceil$, and let
$M$ be the permutation module on $k$-subsets of $[n]$. Give the $n$
labels distinct $b$-bit codes. Use $n/2$ complementary pairs when
$n$ is even. For odd $n$ reserve the zero string and use $k$
complementary pairs avoiding zero and the all-ones string. There
are enough pairs in either case. Denote the one sets of the $b$
bit positions by $A_1,\ldots,A_b$. Each has size $k$. The map
$$
         |g\rangle \mapsto |g(A_1),\ldots,g(A_b)\rangle
$$
intertwines the left action with the simultaneous position action
on $M^{\otimes b}$. It is reversible onto its image since the code
at position $x$ identifies $g^{-1}(x)$. Sorting and bit transposition
cost $\widetilde O(n)$, including erasure of the input.

Start with the trivial shape $(n)$ and its only tableau. At each
bit combine the current carrier with one $M$, exposing a new Young
carrier by (1) and leaving every previous spectator untouched.
Composition preserves intertwining. For the subset factor the
two-symbol positive [word transform](../growth/hook-recursion.md#1-the-signed-word-transform)
has cost $\widetilde O(n)$ and gives precisely the multiplicity-free
sum of $[\beta]$ with $\beta=(n-j,j)$, $0\le j\le k$, by Pieri.
Indeed each left chain is determined by the shape and histogram.
The whole length-$b$ procedure gives a map satisfying (2) regardless
of the multiplicity gauge chosen at any step.

There is no need for a different coupling circuit for each pair
of intermediate shapes $\lambda,\beta$. Since $i\lambda_i\le n$,
$\lambda\subseteq\Lambda$, and $\beta\subseteq B$. Extend each
tableau to its respective fixed shape by adding the missing boxes
in row order, smallest row first. Every extension is standard,
and the prefix recovers the old shape and both the old word and
its extension rule. Keeping a copy of a previous shape as an extra
spectator is also harmless. The adjacent generators of $S_n$ act on
the original tableau exactly as before, since their two box contents
are unchanged. Apply (1) **once** for the diagonal $S_N$ action on
the prescribed pair. On its output, extract the standard prefix of
length $n$ and its shape. Keep the large shape, suffix and all other
fields as spectators. The same adjacent-generator rule proves (1)
for this $S_n$ action, even if suffixes are in superposition and even
though the padded inputs need only be stable under $S_n$. This is
why there is no need for the embedding to respect $S_N$.

All tableau changes use cell lists, ranks, prefix sums and sorted
joins on at most $N$ cells. The same proof works with $\Lambda$ in
place of $B$ since it contains every $\beta$. The fixed-pair module
at size $N$ may be exponentially larger in dimension than the used
subspace. Its shape padding and its physical register lengths,
rather than the dimensions, are charged. The four applications
of the one-sided transform require $4b$ fixed-pair calls in total.
A common inverse-polynomial share of the target error suffices for
the elementary operations. No amplitude amplification encloses any
coupling call.

## 5. Converse and exact remaining task

Given the full Young QFT on $S_N$, controlled action of $g$ on
$[\Lambda]$ costs one inverse and one forward transform plus
a sorted permutation composition. Attach a fixed second tableau,
apply the inverse transform, left-multiply by $g$, transform back
and clear the fixed tableau. Do the same on $[B]$. Now use ordinary
coherent extraction
$$
  v\mapsto (F_N\otimes I)\,\frac{1}{\sqrt{N!}}
             \sum_{g\in S_N}|g\rangle D(g)v,
       \qquad D(g)=\rho_\Lambda(g)\otimes\rho_B(g).
$$
Schur orthogonality on a copy $J$ of $[\sigma]$ gives, up to reordering,
$|\sigma,i\rangle\otimes\sum_j |j\rangle J|j\rangle/\sqrt{d_\sigma}$
on $J|i\rangle$. The second factor is an allowed coherent encoding.
This gives the converse with a constant number of full transforms.
It does not solve the fixed-pair primitive independently.

Consequently, for any fixed $\rho\ge1$ a
$\widetilde O(N^\rho)$ one-sided Kronecker circuit for this
family is equivalent, up to logarithms, to the unrestricted
$\widetilde O(n^\rho)$ Young QFT. The [generator lower bounds](../recoupling/generator-barrier.md)
address more limited access models. This reduction permits use of
both actual tableaux as data, with coherent mixing of their coordinates.
The missing operation is a fast **intertwining** circuit, even when
the coupling has many copies. Neither their enumeration nor a fixed
output convention for their indices is required.

The [dense checks](../../../tests/test_one_sided.py) independently compare
(3) to direct Fourier matrices through $S_6$, test padded generators
and validate the whole four-call decoder with random complex copy
gauges. The [reference](../../../experiments/one_sided.py) constructs small
intertwiners by joint JM eigenspaces. It checks the bit-slice
composition through $S_5$ and the actual enlarged fixed-pair coupling
through original size three. Dense diagonalization is solely a numerical
check of the reduction.
