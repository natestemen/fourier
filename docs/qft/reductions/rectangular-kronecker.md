# A binary tree of rectangular Kronecker squares suffices

15 December 2026. This reduction concerns the **unrestricted**
Young QFT on $S_n$. It uses one-sided Clebsch–Gordan transforms
for the diagonal action on $[R]\otimes[R]$ with $R$ a rectangle
of area $O(n)$. The two identical factors are Specht modules of
the same symmetric group. The implementation can use an arbitrary
coherent encoding of the multiplicities. The hypotheses are different
from a [rectangular LR crossing](../recoupling/crossed-hahn.md).

**Conditional gate bound.** Suppose these one-sided isometries, as
defined in [the one-sided reduction](one-sided.md#1-the-precise-one-sided-condition),
cost $C(M,\delta)$ through area $M$, with their adjoints. Only a
public list of $O(\log n)$ input rectangles is needed at size $n$.
Then the full transform costs
$$
  \widetilde O(n+C(64n,\delta)),\qquad
             \log(1/\delta)=O(\log(2n/\epsilon)).
$$
A quasilinear bound would transfer without a change in exponent.
There is no Bell-state preparation hypothesis, no inverse on a
specified copy, and no growth of the areas with accuracy. The
[separate square reduction](square-mask.md) addresses a single
square shape at the expense of auxiliary preparations.

## 1. A uniform bound on the width of a partial word

Give the $n$ labels their distinct binary codes of length
$b=\lceil\log_2 n\rceil$. Work for $n\ge3$, treating smaller
sizes directly. Store the code of $g^{-1}(x)$ at position $x$.
This is an isometric encoding $E$ of the left regular action by
joint position permutations. Fix a subset of $l$ bits. These bits
form one word on $d=2^l$ letters. Let $B=2^{b-l}$.

Condition temporarily on a computational basis string of the other
bits. Positions with a common complementary label give one block.
There are at most $B$ blocks and the selected letters in each
block are **distinct** with a specified set. This holds because
all original labels occur once. Thus the conditional state lies in a
tensor product of fixed distinct-letter spaces, with arbitrary
entanglement across blocks. There is no uniformity assumption on
the amplitudes. An operator on the selected bits alone does not
see interference between different complementary strings.

For a unit vector $v\in\mathbb C^d$ write $P_v=|v\rangle\langle v|$.
On a block of letters $I$ let
$$
 A_h(v)=\sum_{|J|=h}\prod_{j\in J}P_v^{(j)} .
$$
Its compression to the orders of $I$ has norm at most one. In
fact on a fixed order the nonzero terms keep the letters outside
$J$ fixed and permute those inside. Their entries are all
$\prod_{i\in I_J}|v_i|^2$, since the same multiset occurs on
both sides. The row sum is $h!e_h((|v_i|^2)_{i\in I})\le1$.
This includes $h=0$ and empty blocks. The compressed operator
$\prod_j(I+zP_v^{(j)})$ on the whole word therefore has norm
at most $(1-z)^{-B}$ for $0<z<1$, by tensor multiplication.

Let $S_J$ be the orthogonal symmetrizer on $J$. Averaging the
rank-one powers of $P_v$ over unit vectors gives
$S_J/\binom{d+h-1}h$ by unitary invariance and trace. This is
a proof device only. For $0<x<1/2$, the positive central operator
$$
      L_x=\sum_{h=0}^n x^h\sum_{|J|=h} S_J
$$
has compression to our input of norm at most
$2^d(1-2x)^{-B}$, using $\binom{d+h-1}h\le 2^{d+h}$ in the
averaged expansion. On a constituent $[\lambda]$ of the word
representation it is scalar. Test it on the row-reading vector.
All subsets of the first row act symmetrically and the remaining
terms are positive. Thus the scalar is at least $(1+x)^{\lambda_1}$.
Taking $x=1/4$ proves the **operator** estimate
$$
 \left\|E^\dagger\Pi_{\lambda_1\ge w}E\right\|
                   \le 2^{d+B}(4/5)^w.                         \tag{1}
$$
Here $\lambda$ is the position type on the selected bits.
Schur–Weyl gives the deterministic height bound $\ell(\lambda)\le d$.
The proof holds with any reference system. Bounding only diagonal
matrix elements of this projection on permutations would be inadequate.

## 2. The actual rectangles

Use a balanced binary tree on the $b$ bit positions, halving
the number of leaves to floor and ceiling at each split. Run the
ordinary two-letter Schur transform at the leaves, keeping each
histogram. It costs $\widetilde O(n)$ per leaf by the
[signed-word construction](../growth/hook-recursion.md#1-the-signed-word-transform).
The one- and two-bit cases can also be handled by these same rules.

At an internal node let its two children have alphabet sizes $d_1,d_2$
and put $d=\max(d_1,d_2)$, $B_*=\max(2^b/d_1,2^b/d_2)$. Require
both child shapes to fit the fixed rectangle
$$
                   R=(w^d),\qquad w=8(d+B_*).
$$
Indeed $d_1/d_2$ lies between $1/2$ and $2$, and
$d\le2^{\lceil b/2\rceil}$. Thus $d^2\le2^{b+1}$ and
$dB_*\le2^{b+1}$, giving $n\le dw\le64n$. There is no size
loop. A child with width exceeding $w$ flags failure, and otherwise
each tableau is extended to $R$ in row order. The hidden child
shape is recovered from the first $n$ boxes. Retain all prior
spectators. Apply the prescribed diagonal Kronecker isometry and
use its first $n$ tableau entries and their shape as the new
carrier. The suffix, large shape and copy registers become
additional spectators. Restriction of the Young generator matrices
to the first $n$ letters proves the required intertwining exactly.
A failed branch can use identity padding, with its flag kept
separately. No extrapolation of a promised circuit is used on
a good branch.

In the initial word coordinates the child width tests are commuting
projections. For disjoint subtrees they act on disjoint factors.
For nested subtrees the smaller test commutes with the joint
position action on the larger subtree, and hence with its central
projectors. The intertwining property pulls every actual test back
to that central projector on earlier successful branches. Write $P$
for the product. Equation (1) gives, for each child, failure norm
squared at most
$$
 (2(4/5)^8)^{d_i+2^b/d_i}< 2^{-(d_i+2^b/d_i)} .
$$
There are $2b-2$ tested children and $d_i+2^b/d_i\ge 2^{1+b/2}$.
For $b\ge2$ the product of the count with $2^{-2^{1+b/2}}$
is at most $1/4$ (check $b=2,3$, then the bound decreases).
In particular the complete successful block $K$ satisfies
$$
         K^\dagger K=E^\dagger P E\succeq 3I/4.                \tag{2}
$$
No test is introduced at the root output. In particular an arbitrary
long first row or column of the desired answer is permitted.

## 3. Why the truncation introduces no Fourier bias

A successful block alone need not preserve norms. It is an
intertwiner, so $K^\dagger K$ commutes with the left regular
representation. Its isometric polar
$K(K^\dagger K)^{-1/2}$ is an exact one-sided extractor on **all**
permutations. Implement it to error $\epsilon/4$ by
[singular vector transformation, Theorem 26](https://arxiv.org/pdf/1806.01838#page=27)
using (2), a constant cutoff and $O(\log(2/\epsilon))$ uses of
the whole flagged circuit or inverse. Reflect on the legal
permutation input with zero work and on success flags at output.
Use squared error for a clean implementation including leakage.
This is a single outer correction. There is no amplification around
each node.

Now use [the four-call decoder](one-sided.md#3-four-uses-remove-all-opaque-multiplicities).
It supplies the second Young index and clears all spectators with
one explicitly prepared signed permutation orbit per shape. Input
coding, legal membership, padding and sorted transfers have
quasilinear cost per node. All subroutine errors can be charged
by one hybrid over the physical calls. More explicitly, one can
replace each approximate isometry by a full unitary agreeing
exactly on the promised subspace within $O(\delta)$ of the
physical unitary. Align the two almost equal image frames by
the canonical rotation of their ranges followed by the unitary
within the range. This also bounds the reverse calls inside the
polar procedure, including states outside the promise. With the
stated accuracies the total extra error can be made at most
$\epsilon/2$. The converse follows by [regular extraction](one-sided.md)
using a full QFT and the action of a controlled permutation, the
latter implementable by conjugating regular multiplication with
that QFT on a fixed irrep and a fixed spectator tableau.

The [reference](../../../experiments/rectangular_kronecker.py) checks the
occupation moments and the compressed central bound. The
[tests](../../../tests/test_rectangular_kronecker.py) also deliberately
cut off real components on small instances, test the singular
values, and compare the polar-corrected decoder on every
permutation with the direct Young transform. These calculations
use dense small matrices and do not synthesize a fast rectangular
Kronecker circuit.
