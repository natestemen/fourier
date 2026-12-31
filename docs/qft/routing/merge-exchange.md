# A single balanced cell must exchange hidden indices

Take the [replacement gate](merge-telescope.md) $A$ on $2n$ letters
with both cuts at $n$, for any consistent choice of copy bases.
Let $I|x,y\rangle=|x\oplus y\rangle$ and let $L_h$ exchange the
two halves of the **values**. Write $b^\lambda_{ij}$ for an ordinary
real Young Fourier basis vector in the physical permutation register.
Define $S_\lambda$ to exchange the two **left** indices on the pair
of sectors $\lambda,\lambda$, extended by zero elsewhere.

Then
$$
           \boxed{I^\dagger A^\dagger L_h A I
                        =\sum_{\lambda\vdash n} S_\lambda.}      \tag{1}
$$
On equal shapes the output returns to the direct-sum support
with certainty. Thus a single physical cell and its adjoint
give the hidden exchange, with no RSK or other grid gates.
There is also a weaker sufficient test for this exchange below.

## 1. Direct sums force a unique coupling

On $I(b^\lambda_{ij}\otimes b^\mu_{kl})$ the off-diagonal
corners are empty. The [incoming frame](merge-six.md#2-comparing-the-frames-of-a-square)
simply displays the four carrier indices. All four incoming
joins with empty factors are trivial. The classical arrow has
total $T=\lambda+\mu$ rowwise, since insertion of a direct sum
appends the second tableau on the right in each row. Its two
couplings are both unique. In the LR rule for $T/\lambda$
with content $\mu$ the maximal shape forces each row $r$
to use only $r$, by the lattice condition and induction on rows.

Let $C:[\lambda]\otimes[\mu]\to[T]$ be the ordinary isometric
restriction embedding. In ordinary Fourier coordinates, the cell
therefore outputs
$$
       F_{2n} A I(b^\lambda_{ij}\otimes b^\mu_{kl})
          =z_{\lambda,\mu}\,
                 |T,C(i\otimes k),C(j\otimes l)\rangle,          \tag{2}
$$
where $z_{\lambda,\mu}$ is a phase independent of the four indices.
It includes any real line conventions, the arrow sign and both
copy changes. This even permits an arbitrary phase on this arrow.

The half exchange on the left interchanges its two restricted types.
For unequal shapes these now disagree with the right types, so
the result is orthogonal to the full image of $A I$. For equal
shapes $T=2\lambda$ and $\rho_T(h)C=C\,\mathrm{SWAP}$, including
the **positive** sign. Indeed, realize the restriction by ordinary
Schur–Weyl duality in dimension at least $2n$. In the tensor square
of the two general-linear-group representations of highest weight
$\lambda$, the highest vector for $2\lambda$ is the tensor square
of a highest vector. Interchanging factors fixes that vector.
On the two Specht factors the same tensor-block interchange is
the ordinary swap. Projecting to the highest-weight space proves
the formula in any line convention. The scalar in (2) cancels
in the adjoint, proving (1).

## 2. One real number per shape suffices

Let $B$ be any physical trial isometry with output work retained.
Use a valid permutation register, with a flagged reversible fallback
for invalid outputs. Put $U_\lambda=B I$ restricted to the sector
$\lambda,\lambda$, let $d=d_\lambda$ and write
$H=L_h\otimes I_{\rm work}$. Define
$$
 t_\lambda=d^{-4}\operatorname{Tr}
              (S_\lambda U_\lambda^\dagger H U_\lambda)
       =1-\frac{\|H U_\lambda-U_\lambda S_\lambda\|_F^2}{2d^4}.
                                                                    \tag{3}
$$
The trace is real by Hermiticity. Suppose $|t_\lambda|\ge\alpha$
uniformly, with no common sign required. Average the clean block
$I^\dagger B^\dagger H B I$ over four independent translations
on the two original permutations, undoing the two left keys in
swapped order and the two right keys in their original order.
By [four-key orthogonality](frame-resource.md#2-why-four-independent-random-translations-suffice)
this is exactly $\sum_\lambda t_\lambda S_\lambda$. The clean
test checks all the keys, direct-sum support and trial work.
It never reads a shape.

Take the sign of this Hermitian block on its promised gapped
spectrum by [the two-reflection circuit](frame-resource.md#4-an-encoder-with-no-tableau-readout).
It implements $\operatorname{sgn}(t_\lambda)S_\lambda$ to clean error
$\epsilon$ using $O(\alpha^{-1}\log(2/\epsilon))$ trial calls.
Remove the unknown sign by splitting the first result via
$|g\rangle\mapsto (n!)^{-1/2}\sum_y|yg^{-1},y\rangle$.
On $b^\lambda_{ij}$ this gives
$d^{-1/2}\sum_k b^\lambda_{ki}\otimes b^\lambda_{kj}$, fixed by
the exchange. Apply the same signed exchange on this pair and
reverse the split. The signs cancel coherently. Translations,
keys and the split have quasilinear overhead per use. Thus an
inverse-polylogarithmic lower bound suffices at quasilinear trial
cost. [Separate calibration](word-roof.md#6-a-different-pair-of-targets-for-the-full-transform)
would still be needed to obtain ordinary Young coordinates.

For another sufficient test, project $U_\lambda$ onto the
normalized operator direction (2) with any fixed unit work vector.
Let $c_\lambda$ be their normalized Hilbert–Schmidt overlap, using
$d^{-4}$ times the trace for these two isometries. Then
$t_\lambda\ge 2|c_\lambda|^2-1$. In fact $U\mapsto H U S_\lambda$
is a self-adjoint involution on the operator space, (2) lies in
its positive eigenspace, and (3) is its expectation. A constant
overlap above $1/\sqrt2$ with a fixed margin is enough. The direct
test (3) permits an entire eigenspace.

## 3. How many letters must cross?

Let $K(w)$ count positions in the first half receiving values
from the second half. Let $p_j$ be its output distribution on
the maximally mixed $\lambda,\lambda$ input through $U_\lambda$.
Then
$$
 \boxed{
   |t_\lambda|\le\sum_{j=0}^n\sqrt{p_jp_{n-j}},
   \qquad t_\lambda^2+(1-2\mathbb E K/n)^2\le1.}                \tag{4}
$$
Indeed form the normalized vectorization of $U_\lambda$.
Here $H\otimes S_\lambda^{\mathsf T}$ has expectation $t_\lambda$
and interchanges $j$ and $n-j$. Cauchy–Schwarz gives the first
bound. This involution anticommutes with the contraction $1-2K/n$,
so any real linear combination with unit coefficient vector has
norm at most one, proving the second bound. In particular a trial
supported entirely below $n/2$ scores zero. Changing at most $b$
cross-half pairs per layer for $l$ layers requires $bl\ge n/2$
even for a nonzero score. This is a bound on this routing model.

**A sharper obstruction for approximating the cell itself.**
On the sign shape $\lambda=(1^n)$ the exact output has
$p_j=1/(n+1)$ for every $j$. In contrast the trivial shape has
$p_j=\binom nj^2/\binom{2n}n$ by direct counting. For the sign
case transpose $T=(2^n)$ by twisting with the full sign.
Absolute values are unchanged, and (2) becomes the matrix
coefficient of the two-half invariant line in $[(n,n)]$.
The coefficient normalized to one at the identity is a radial
function $f_j$ on $n$-subsets. Summing over all supersets of
an $(n-1)$-subset annihilates it because this is an equivariant map
to a module missing $(n,n)$ by the two-row Pieri rule.
For an $(n-1)$-subset with $j$ elements in the second half this gives
$$
                (j+1) f_j+(n-j) f_{j+1}=0,
                \qquad f_j=(-1)^j/\binom nj.
$$
There are $\binom nj^2$ subsets at distance $j$, with equal
numbers of permutations per subset. The squared weights cancel.
Consequently a trial confined to $K\le b$ has squared overlap
at most $(b+1)/(n+1)$ with this column. For clean vector error
$\epsilon$ one needs $n-b\le(n+1)\epsilon^2$ by the omitted tail.
This last obstruction concerns faithful implementation of $A$,
while (3) asks only for the exchange.

The [tests](../../../tests/test_merge_exchange.py) check these
identities on small physical and representation spaces.
