# Uniform cost of the dense rectangular carry

The [compact alternative](shifted-readout.md) achieves polynomial
dependence on height by changing the internal representation. The
bound here prices the original dense matrices.

The [local carry](higher-carry.md) can be compiled with gate bound
$$
 \boxed{\displaystyle
   m\,2^{O(p^2)}\operatorname{polylog}((m+2)/\epsilon)}
$$
for $R=(q^p)$, $q\ge p$, $m=pq$ even. The power of the logarithm
is absolute. The workspace beyond the path and spin is at most
$2^{O(p^2)}\operatorname{polylog}((m+2)/\epsilon)$ for the stream.
For even $p$ the [full physical swap](triangular-gauge.md) has the
same gate bound and needs an additional $\widetilde O(m)$ qubits.

Consequently **growing** height $p=O(\sqrt{\log\log(m+4)})$
is allowed at quasilinear cost. This is a thin family. At the
square $p=\sqrt m$ the estimate is exponential. In particular the
bound does not improve the unrestricted QFT exponent.

Here are details ensuring that the degree of an algebraic extension
from diagonalizing large matrices, or an unpriced indexed memory
operation, does not enter the bound.

## 1. Count ordered words by total height

Keep all the [local construction](higher-carry.md#5-the-complete-one-letter-algorithm)
including the legal partial-isometry convention. Use **sorted**
Poincaré–Birkhoff–Witt words in its spanning lists. Lie brackets
allow this since swapping out-of-order letters introduces only
shorter words. An odd repeat reduces by its anticommutator.
Take as budgets for length and absolute height
$K=O((p+1)^3)$, choosing a large enough absolute constant. Height
counts $|a-b|$ for either $E_{ab}$ or $Q_{ab}$. Single lowering
lists have height at most $\binom{p+1}3+p$ by the carry proof.
Their products with a full odd subset, an extra generator, and
their adjoint pairings still fit these budgets. Every commutator
term preserves or decreases absolute height by the triangle
inequality. These bounds apply to the intermediate words used
in evaluating all inner products.

The sorted diagonal part has at most $(K+1)^{2p}$ possibilities.
For $0<z<1$, allowing even the odd letters to repeat, the number
of sorted off-diagonal parts is at most
$$
              z^{-K}\prod_{d=1}^{p-1}(1-z^d)^{-4(p-d)} .
$$
At $z=e^{-1/p}$ its logarithm is at most
$K/p+4p\sum_{d=1}^{p-1}\log(2p/d)=O(p^2)$ by the factorial
bound. Including the diagonal letters, one color, the carry masks
and the regular matrix representation of the selected Clifford
axes still gives $N=2^{O(p^2)}$ as an upper bound for every list
length and matrix order. Enumerate by successively choosing
exponents within the two remaining budgets, with at most a
polynomial in $N$ nodes.

For computation, tabulate insertion of one generator at the left
of a sorted word. If the first two letters are out of order, insert
the new letter into the suffix, then reinsert the displaced letter
on the left. A full-length term after the second insertion needs
no further exchanges since the displaced letter precedes the
entire original suffix and the inserted letter. All correction
terms there are shorter. Bracket terms from the first exchange
also have smaller length. This gives a dynamic program ordered by
length, using polynomially many operations in $N$. In an expanded
sorting tree a branch has at most $O(K^3)$ nodes since at each
length swaps decrease inversions until a bracket shortens the
word. Each node branches at most three ways with bounded integer
coefficients. Thus accumulated integer coefficients need only
polynomially many bits in $K$. This also bounds sorting a general
product by successive insertions. All lookup tables can be scanned
in full at polynomial overhead in $N$.

## 2. Only the final two frames need a numerical polar factor

At fixed old shifted counts $\sigma$ and new ordinary counts $\mu$
construct raw frames $A_0,B_0$ in the common enlarged tensor,
represented by combinations of the formal columns.

* For incoming row $j$ use the unnormalized old columns (6) of
  the carry proof at $\mu-e_j$, append color $j$, and project to
  ordinary highest at $\mu$. For each $j$ the last append and
  projection on the old highest space are a positive scalar
  times an isometry by ordinary branching. Images for distinct
  $j$ are orthogonal. Thus $\operatorname{polar}(A_0)=A$ exactly,
  even for deficient old frames.
* For outgoing row $t$ use the unnormalized highest projection (5)
  with the rotor replaced at $x=\sigma_t>0$ by
  $(\sqrt{x+1}+\sqrt x)I+ZX$, and identity at zero. The omitted
  normalization is a positive scalar on each present branch.
  Apply the odd subsets, spin signs and ordinary highest projection
  (6) at $\mu$. Distinct $t$ have orthogonal images by the last
  JM square. Thus $\operatorname{polar}(B_0)=B$. Absent branches
  have zero columns.

Form the three Gram matrices $G_A=A_0^\dagger A_0$,
$G_B=B_0^\dagger B_0$ and $D=B_0^\dagger A_0$. They are computable
with a constant number of stages of rational matrix operations
on the initial Gram entries. In particular no chain of nested
eigenvector field extensions occurs. The legal gate is
$$
              U=(G_B^+)^{1/2}\,D\,(G_A^+)^{1/2}.
$$
Use the two support projectors in the unitary completion of the
carry proof. The products are evaluated in a faithful matrix
realization of the small Clifford algebra. One can equivalently
implement the selected even Pauli algebra on compressed qubits as
in that proof, using its physical representation throughout.

## 3. Size and conditioning of the rational calculations

Write $B=\operatorname{poly}(N,\log(m+2))$, allowing the fixed
polynomial to enlarge a constant number of times. The initial
entries after sorting are sums of integer multiples of monomials
in $\mathrm i,\sqrt{\sigma_a},\sqrt{\sigma_a+1}$, with coefficient
bit lengths bounded by $B$. The rotor and Cartan substitutions use
only these numbers, with the Pauli phases in the same ring.
One may also include $\sqrt2$ for a fixed basis normalization.

Store a common denominator and numerator vectors in the formal
ring with the indicated quadratic relations. Its rank over the
integers is $2^{O(p)}$. No independence of the square roots or
integer factorization is needed. Use only addition and multiplication
there. Every denominator is tested in the embedding with positive
real square roots before forming a quotient.

Specifically for a projected-away span $W$ put $G=W^\dagger W$
and write its characteristic polynomial as $t^e Q(t)$ with
$Q(0)\ne0$, including $Q=1$ for the zero matrix. Then
$$
 h(t)=\frac{Q(0)-Q(t)}{t Q(0)},\qquad
                   W h(G)W^\dagger
$$
gives precisely the orthogonal projection onto the span. The
quotient by $t$ is polynomial division by a monomial. On nonzero
eigenvalues $h$ is reciprocal, and the zero eigenspace disappears
between the outer factors. For the characteristic polynomial one
can use traces of the first $N$ powers and Newton identities,
clearing integer factorial denominators. With a common input
denominator each coefficient is a sum of products of polynomial
degree in $N$ and has at most polynomial bit length in $B,N$.
Indeed matrix multiplication of $k$ factors sums at most $N^k$
index choices per entry, reducing radical products adds
$O(kp\log(m+2))$ bits besides the input sizes, and determinant
expansion adds at most $O(N\log N)$ bits. Use the corresponding
common powers of the denominator rather than multiplying
denominators afresh at each addition. Clearing a polynomial
number of distinct scalar denominators per stage is still within
the bound. The constant number of stages in §2 therefore preserves
a bound of the form $B$.

An evaluated integer numerator is an algebraic integer in a field
of degree at most $2^{O(p)}$. Every conjugate has magnitude at
most $2^B$ by the same bounds. If nonzero, its field norm has
absolute value at least one, giving a lower bound $2^{-B}$ after
enlarging the polynomial. This applies also to nonzero denominators
and to the coefficients used to decide $e$. Thus interval evaluation
to polynomial precision in $B$ distinguishes exact zeros, even
with repeated or dependent radicands. The formal ring itself need
never be a field. Finally all nonzero eigenvalues of either Gram
are in $[2^{-B},2^B]$, by the operator norm bound and the product
of the nonzero eigenvalues $|Q(0)|$. No separation between distinct
positive eigenvalues is required.

## 4. Numerical functions, compilation and reversibility

One explicit inverse-root procedure scales the Gram by a known
power of two to $0\preceq G\preceq I$ with positive spectrum at
least $2^{-O(B)}$. Starting at $X_0=I$ iterate
$$
               X_{k+1}=X_k(3I-G X_k^2)/2 .
$$
On each positive eigenvalue $\lambda$, $y=\sqrt\lambda X_k(\lambda)$
stays in $(0,1]$. It grows by at least $11/8$ while below $1/2$,
then its deficit contracts by a fixed factor since
$1-y(3-y^2)/2=(1-y)^2(2+y)/2$. Thus
$O(B+\log(1/\eta))$ steps give absolute error $\eta$ on the
positive spectrum, allowing for rescaling. On the kernel $X_k$
grows as $(3/2)^k$. This causes no ideal contribution because
$D$ kills the right kernel and its adjoint kills the left kernel.
Alternatively multiply by the exact support $I-Q(G)/Q(0)$ from
§3 before forming $U$. Use this projector for the completion as
well. Scaling factors are undone in the inverse roots.

All ideal intermediate norms are at most $2^{\operatorname{poly}(B,
\log(1/\eta))}$. A polynomial number of fixed-point operations
suffice. In propagating rounding errors, each matrix multiplication
on that norm ball enlarged by one has Lipschitz constant at most
twice its radius in the maximum input operator error, with a
quadratic remainder absorbed by enlarging the ball. Accounting for
dimension in entrywise rounding therefore costs only polynomially
many guard bits even over the whole iteration. Choose the internal
error smaller than the desired local unitary error by a factor
$2^{O(B)}$ to cover the Gram norms and the two final multiplications.

For clarity, compiling a numerical unitary of order $d\le N$ does
not require symbolic Givens coefficients. Triangularize columns
with two-level row rotations to absolute tolerance $\tau$ per
operation. If a pivot pair has computed norm below $2\tau$, skip
it, otherwise form its complex plane rotation with enough guard
bits for the division by that norm. At each operation update the
stored matrix to within $\tau$ of applying the chosen exact unitary
and zero the eliminated entry, charging $O(\tau)$ extra perturbation.
Rotations later in the column use the pivot and a fresh row.
Earlier columns have zeros in both participating rows. Therefore
the resulting upper triangular matrix differs from a product of
unitaries by $O(d^2\tau)$ plus the starting error, since left
multiplication has norm one. If this bound is $\delta<1/4$, all
leading triangular blocks have least singular value at least
$1-\delta$ by restriction to their input coordinates. In each
column the entries above the diagonal consequently have norm
$O(\delta)$ by the off-diagonal block of the Gram error against
preceding columns. Diagonal magnitudes are within $O(\delta)$ of
one. Keeping their phases gives a unitary approximation with
$O(\sqrt d\,\delta)$ error. An inverse polynomial share in $N$
of the local budget suffices.

All loops have public polynomial bounds in $N,\log((m+2)/\epsilon)$.
Reversible arithmetic on unchanged counts computes the rotation
controls, applies synthesized two-level gates and erases the
controls. Use the [parked diagonal axes](higher-carry.md#precision-and-circuit-implementation)
and give each of $m$ steps error $O(\epsilon/m)$. Ancillas are
reused after reversal. This proves the claimed bound, including
on coherent input superpositions. The [small checks](../../../tests/test_carry_cost.py)
exercise the flattened polar calculation, null spaces and the
weighted word count. They do not constitute an end-to-end synthesis.
