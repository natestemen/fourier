# A binary phase specified by two product identities

The [prime cyclic variant](one-sided-clock.md) uses only one
accessible Young index and a second, inequivalent action.

The [Majorana commutator](spin-phase.md#2-the-phase-commutator-and-the-scope-of-the-factorization)
produces a binary phase. Here one can search for a reflection directly
in ordinary Young coordinates, without specifying any of its matrix
elements in the hidden permutation basis. Two product identities and
stabilizer symmetry force the right phase up to one scalar per shape
in the choice of Fourier basis. The construction of a fast reflection
satisfying these identities is open.

## 1. The two tests

Use $N=4t+1$ for **odd** $t\ge1$, $k=2t$, $E=\{2,4,\ldots,4t\}$
with one-based indexing. Work on the standard two-index Young space
of $G=S_N$ with its commuting left and right actions $L,R$.
On hidden labels these send $g$ to $ag$ and $gb^{-1}$ respectively.
Let $\psi$ be the unit vector of the trivial shape, fixed on both sides.

Suppose a Hermitian involution $D$ commutes with $L(K)$ and $R(K)$
for $K=S_E\times S_{E^c}$. For $k$-sets $A,B$ define
$$
 D_{A,B}=L(a)R(b) D R(b)^\dagger L(a)^\dagger,
 \qquad aE=A,\quad bE=B .
$$
These are well defined. Require $D\psi\ne\psi$ and, for **one** $C$
with $|C\cap E|=t$, require
$$
 D_{E,E}D_{C,E}=D_{E\triangle C,E},\qquad
 D_{E,E}D_{E,C}=D_{E,E\triangle C}.                       \tag{1}
$$
For example take $C$ by swapping the first two positions of each
successive block of four. In each block the three masks are
$\{2,4\},\{1,4\},\{1,2\}$ in local coordinates, leaving the
last singleton unused. Thus all conjugations in (1) use a constant
number of adjacent layers. Stabilizer invariance is also generated
by transpositions at distance two, on either side. There is no
commutation assumption on different translates of $D$. In particular
$D$ need not commute with arbitrary right shifts.

**Conclusion.** There is a unitary $Z$ scalar on each two-index
shape summand such that for every $A,B$,
$$
 D_{A,B}=Z\left(\sum_g (-1)^{|A\cap gB|}
       |\widehat g\rangle\langle\widehat g|\right) Z^\dagger,
 \qquad |\widehat g\rangle=F_N|g\rangle .                   \tag{2}
$$
Conversely all these choices satisfy the tests. Such a $D$ suffices
for the unrestricted two-index QFT with $16\lceil\log_2 N\rceil$
calls and quasilinear additional work. Section 5 also permits
inverse-polynomial defects in the defining relations.

## 2. Commutativity from half-overlap

By conjugation, (1) holds on either axis whenever the two varying
masks meet in $t$ positions. Every such pair of operators commutes
because their product is an involution. If $|A\cap C|=|B\cap F|=t$,
expand $D_{A\triangle C,B\triangle F}$ in the two orders. This gives
$$
 D_{A,B}D_{C,B}D_{A,F}D_{C,F}
   = D_{A,B}D_{A,F}D_{C,B}D_{C,F}.
$$
Canceling the outer factors gives commutation across the diagonal.

For a fixed $A$, every mask $C$ can be generated from masks meeting
$A$ in $t$ places by taking symmetric differences of pairs meeting
each other in $t$ places. To see this put $p=|A\cap C|$,
$u=\lfloor p/2\rfloor$. Choose $X$ with counts
$$
            (u,t-u,t-u,u)
$$
on the regions $(A\cap C,A\setminus C,C\setminus A,(A\cup C)^c)$.
Their capacities are $(p,2t-p,2t-p,p+1)$, so this is possible.
Then $X$ meets $A,C$ in $t$ positions each, and $X\triangle C$
meets $A$ in $t+(p\bmod2)$. For even $p$ the decomposition
$C=X\triangle(X\triangle C)$ is enough. For odd $p$ the second mask
has even overlap since $t$ is odd, and one more decomposition suffices.
Applying the product identities on both axes expresses every
$D_{C,F}$ as a product of operators commuting with $D_{A,B}$ by
the diagonal calculation. Thus the full family commutes.

## 3. The joint spectrum

On a simultaneous eigenvector write $(-1)^{f(A,B)}$ for the sign.
For fixed $B$ put $h(A)=f(A,B)$ over $\mathbb F_2$. We first prove
$h(A)=x\cdot A$ for a unique **even** binary vector $x$ using
incidence vectors for sets.

For $i\in A,j\notin A$ consider $h(A)+h(A-i+j)$. It agrees for
any two eligible $A,C$ meeting in $t$ places, since both before
and after exchanging $i,j$ their symmetric difference is the same.
The graph on eligible sets under such steps is connected. Removing
$i$ leaves $(2t-1)$-subsets of $4t-1$ sites, with moves at intersection
$t-1$. Two sets differing by one exchange have a common neighbor
formed from $t-1$ shared sites and $t$ sites outside their union.
There are enough since their union has size $2t$. Single exchanges
connect all the sets.

The difference is thus a constant $r_{ij}=r_{ji}$. Replacing $i$ by
$j$ then $j$ by $l$ when $j,l$ start absent gives
$r_{ij}+r_{jl}=r_{il}$. Hence $r_{ij}=x_i+x_j$ and $h(A)+x\cdot A$
is constant by single exchanges. The constant vanishes by (1).
Complementing $x$ preserves the form since $k$ is even, and exactly
one choice has even weight since $N$ is odd.

The even $k$-set vectors span the even space (differences realize all
pairs). The identical argument on the other axis and uniqueness give
$$
              f(A,B)= A^T M B
$$
for a unique binary matrix $M$ with every row sum and column sum zero.
Indeed, pair the first-axis vector $x(B)$ with each even vector
$\mathbf1+e_i$ to recover its $i$th coordinate. This is a sum of
second-axis linear forms, giving the desired even row of $M$.
Their sum is zero by uniqueness.

Let $P_M$ be the corresponding joint spectral projector. The nonzero
vectors $P_M\psi$ are orthogonal and permuted by independent row and
column permutations, with no phases. Left translations alone have
a one-dimensional invariant space in the regular representation.
Summing the vectors on each left orbit therefore proves that the
support is **a single left orbit**. In particular every permutation
of columns preserves the multiset of rows.

There are only $N$ rows. A nonconstant row of even weight has at
least $\binom N2>N$ possible rearrangements unless its weight is
$N-1$. Constant rows can only be zero. Thus the matrix is zero or
the complement of a permutation matrix. The zero orbit would give
$D\psi=\psi$. The other orbit has exactly $N!$ elements and exhausts
the full dimension, with each vector of norm $1/\sqrt{N!}$. Label
the normalized vectors $v_g$ by the corresponding permutation $g$.
The all-ones matrix contributes zero to $A^T M B$. It follows that
the unitary sending $|\widehat g\rangle$ to $v_g$ gives (2).
It commutes with both group actions, so it is scalar on every
shape summand by Schur's lemma. Conversely (2) implies (1) by binary
linearity, and some $g$ has odd intersection, proving nontriviality.

## 4. Gate implications

Use the [two-layer decoder](../reductions/exchange-phase.md#2-fewer-calls-to-the-fixed-alternating-phase)
on $v_g$ instead of $|\widehat g\rangle$. The decoder only uses
the left and right actions, $D$, and the trivial seed, which equals
$\sum_g v_g/\sqrt{N!}$. All transform consistently under (2).
Each point-code column is reachable by a right adjacent layer. A
Walsh query uses two left adjacent layers, one for each parity of
path edge, costing two unconditional calls to $D$ per column.
Only the public layers need controls. Read, replace the explicit
input $h$ by $g^{-1}\bar h$, then unread. This leaves
$$
       \frac1{\sqrt{N!}}\sum_g v_g |g^{-1}\bar h\rangle
$$
for $\bar h$ fixing the padding. It intertwines left translation on
the first $n$ positions. Extract the first $n$ entries of the first
tableau, retaining all other data as opaque multiplicities. The
[four-use construction](../reductions/one-sided.md#3-four-uses-remove-all-opaque-multiplicities)
removes these and the unknown shape phases. Choose the next
$N\ge n$ congruent to five modulo eight, so $N-n\le7$.
Together this takes $16\lceil\log_2 N\rceil$ uses of $D$ or its
adjoint. Give each clean implementation error $O(\epsilon/\log N)$
with a sufficiently small constant and split the remaining error
among the elementary gates. A unitary hybrid on the ideal images
then gives clean error at most $\epsilon$.

The [finite checks](../../../tests/test_binary_clock.py) exercise
the overlap decompositions, solve the binary constraint system at
small size and test the two products on a shape-twisted phase. These
identities give a search criterion, not an implementation of $D$.

## 5. Stability in operator norm

In fact local relations can be approximate. Suppose $D$ is a Hermitian
involution, its commutator with each distance-two stabilizer generator
has norm at most $\delta$, and (1) has norm defects at most $\delta$
using the specified blockwise choices of conjugations. Require
 $\|(D-I)\psi\|\ge 1/2$. Then for sufficiently small $N^8\delta$
the operator $D$ lies within $O(N^8\delta)$ of (2) for some $Z$.
The exponent in this precision bound is deliberately loose. There
is no need to implement the correction in the proof.

Every nontrivial exact solution has $\|(D-I)\psi\|\ge1$. For a uniform $g$
the set $gE$ contains exactly one of the first two positions with
probability $2k(N-k)/(N(N-1))>1/2$. On that event exchanging the two
positions reverses intersection parity, so the minus sign occurs
with probability at least $1/4$. The scalar gauge on $\psi$ cancels.

Choose one conjugator for each mask pair, using identity for the
reference mask. Stabilizer words have length $O(N^2)$ in the specified
generators, so all choices agree within $\eta=O(N^2\delta)$.
Consequently the entire family has covariance and both product
identities at all half-overlaps to $O(\eta)$. Since the decompositions
in §2 have constant length and depth, any two family members commute
to $O(\eta)$. Each substitution or commuting interchange in a product
of unitaries costs only its individual norm error.

For clarity put $b_i=e_i+e_N$ for $i<N$, a basis of the even binary
space. We first expand one axis at fixed $B$. Define $r_{ij}$ as
the product of the two operators corresponding to any one exchange
$i\to j$. Changing the eligible set costs $O(N\eta)$, since the
path of single exchanges has length at most $N$ and the common
neighbor proof of §3 replaces each with two half-overlap steps.
Each such step uses two product identities and a constant number
of interchanges. Reversing an exchange costs $O(\eta)$ by commutation.
The triangle relation $r_{ij}r_{jl}\simeq r_{il}$ therefore holds
to $O(N\eta)$ by choosing a common intermediate set. Put
$X_i=r_{iN}$, $X_N=I$ and $X(A)=\prod_{i\in A}X_i$ in a fixed order.
Then $D_{A,B}X(A)$ is independent of $A$ to $O(N^2\eta)$.
Indeed each exchange substitutes the two relevant $X$ factors by
the corresponding ratio and moves them through $O(N)$ other factors.
There are at most $N$ exchanges. The common value is within
$O(N^2\eta)$ of identity by substituting $D_{A,B}\simeq C_B X(A)$
in any half-overlap identity, reordering $O(N)$ factors at
$O(N^2\eta)$ cost and cancelling. This gives the expansion on the
first axis, and the same argument works on the second.

Take fixed $k$-sets $U_i,U_i'$ with symmetric difference $b_i$.
For each $i,j<N$ let $Z_{ij}$ be the product of four $D$'s at
$\{U_i,U_i'\}\times\{U_j,U_j'\}$. For a tensor $w$ of two even
binary spaces write $T(w)$ for the ordered product of $Z_{ij}$
over its nonzero $b_i\otimes b_j$ coefficients. We have
$$
 \|D_{A,B}-T(A\otimes B)\|=O(N^4\eta),\qquad
 \|T(u)T(v)-T(u+v)\|=O(N^4\eta).
$$
For the first estimate choose the fixed $U_i,U_i'$ exchanges in
the two one-axis expansions. The second axis is used $O(N)$ times
and the final $O(N^2)$ factors need $O(N^4)$ interchanges. For
the second estimate reorder and cancel matching involutions.
Conjugating any $T(w)$ by an element $a$ of $G\times G$ now gives
$T(aw)$ to $O(N^6\eta)$. Use covariance on $O(N^2)$ individual
$D$ factors, then apply the two displayed estimates once per factor.
In particular the four tensors for a conjugated $Z_{ij}$ sum to
$a(b_i\otimes b_j)$.

Write $H$ for the semidirect product of this additive tensor group by
$G\times G$ and $S(a)$ for the given left-right representation.
The unitaries $U_{w,a}=T(w)S(a)$ thus have multiplication defect at
most $\Delta=O(N^6\eta)$ uniformly in $H$. This already fits the
stated $O(N^8\delta)$ bound. The following finite-dimensional
argument makes them an exact representation close in operator norm.

Form the isometry
$Wv=|H|^{-1/2}\sum_{x\in H}|x\rangle\otimes U_x^\dagger v$.
The left regular action $L_h$ on the first register satisfies
$\|L_hW-WU_h\|\le\Delta$ by orthogonality of the labels. Average
$WW^\dagger$ over conjugation by $L_h$. The resulting operator is
within $2\Delta$ of that projection. Rounding its spectrum at $1/2$
gives an invariant projection $P$ within $4\Delta$ of $WW^\dagger$,
since every eigenvalue is within $2\Delta$ of zero or one.
For small $\Delta$ it has the same rank. The polar isometry
$W'=PW(W^\dagger PW)^{-1/2}$ onto $P$ is within $O(\Delta)$ of $W$.
Hence $V_h=W'^\dagger L_h W'$ is an exact representation within
$O(\Delta)$ of $U_h$. On the subgroup $G\times G$ the average
of $S(a)V_{0,a}^\dagger$ is an intertwiner within $O(\Delta)$ of
identity. Its unitary polar factor intertwines too. Conjugating
$V$ by this factor restores the original $S$ exactly while keeping
the uniform $O(\Delta)$ error.

The corrected image of the order-two tensor $E\otimes E$ now
satisfies every identity exactly and is nontrivial on $\psi$ by
the assumed gap. Sections 1–3 give (2). This stability argument
uses norm bounds on complete operators, not success probabilities
on individual test inputs.
