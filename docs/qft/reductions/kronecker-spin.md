# Two-block Kronecker coupling of identical rectangles by exterior spin

15 December 2026. Take $A=(r^p)$, $N=pr$, and the diagonal $S_N$
action on $\mathcal V=[A]\otimes[A]$. In this note
$$
 H_k=S_{[1,k]}\times S_{[k+1,N]},\qquad
 \mathcal B=\sum_{k=0}^N\mathcal V^{H_k}.
$$
The sum is an ordinary span inside the **same physical carriers**.
The summands overlap. No label $k$ is supplied.

**Restricted circuit claim.** On $\mathcal B$ the ordinary Kronecker
change of basis, with the output Young index in the standard convention
and a coherent encoding of the copies, has a candidate clean
$\widetilde O(N)$ implementation. Its inverse on the described image
has the same bound. This handles repeated copies of every occurring
two-row type, with one copy convention across all cuts. It uses the
[conditional tableau preparation bound](../growth/tableau-characteristics.md)
for physical input and the [two-symbol word transform](../growth/hook-recursion.md)
for spin coupling. For a specified cut in the compressed input of §1,
the spin construction is independent of tableau preparation.

There is a strict limitation. For $\tau_j=(N-j,j)$ with $j>0$ this
gives $N-2j+1$ particular Young directions per copy, against
$d_{\tau_j}=\binom Nj-\binom N{j-1}$ in the whole carrier. It supplies
no three-row or higher type. The fixed square in the
[unrestricted reduction](square-mask.md) uses other inputs.
Even its inverse bit encoding asks for arbitrary padded Young
tableaux of a two-row shape.

## 1. The elementary overlap

In the real Young convention put
$$
 v_{k,\mu}=\frac{1}{\sqrt{d_\mu d_{\mu^c}}}
       \sum_{T:\ {\rm shape}(T_{\le k})=\mu}|T,T\rangle ,
 \qquad \mu\subseteq A,\quad |\mu|=k.
$$
Here $\mu^c$ is the rotated complement. These are an orthonormal
basis of $\mathcal V^{H_k}$. Indeed $[A]$ restricts under $H_k$
as the multiplicity-free sum of $[\mu]\otimes[\mu^c]$ by rectangle
duality. The prefix splits these spaces, and the real invariant
in each paired tensor is the identity tensor. This argument does
not require the individual skew suffix matrices to equal those of
a straight shape in the same order.

Let $V_k$ send the compact label $\mu$ to $v_{k,\mu}$. In the
orthonormal basis of equal-tableau pairs conditioned on both shapes
$\mu\nearrow\nu$ at the neighboring cuts, the two embeddings are
$$
 E_k|\mu\rangle=\sum_{\nu\searrow\mu}
       \sqrt{d_{\nu^c}/d_{\mu^c}}\,|\mu,\nu\rangle,\qquad
 B_k|\nu\rangle=\sum_{\mu\nearrow\nu}
       \sqrt{d_\mu/d_\nu}\,|\mu,\nu\rangle .                  \tag{1}
$$
The directions of the two sums mean that $\nu$ adds one cell to
$\mu$. Both weights are down probabilities for straight shapes.
In particular $V_{k+1}^\dagger V_k=B_k^\dagger E_k$. For an added
cell of content $c$ the dimension formula gives
$$
  \sqrt{(k+1)(N-k)}\,(B_k^\dagger E_k)_{\nu,\mu}
             =\sqrt{(p+c)(r-c)},                              \tag{2}
$$
and all nonedges vanish. To verify (2), the complementary particle
coordinates are the reflected coordinates in reverse order.
Their Vandermonde factors in $d_\mu/d_\nu$ and
$d_{\nu^c}/d_{\mu^c}$ cancel, leaving the product of the two
factorial ratios divided by $(k+1)(N-k)$.

## 2. All cuts form one spin representation

Set $M=p+r-1$. Identify $\mu$ with the increasing wedge of its
$p$ sites $x_i=\mu_i+p-i$ in $\{0,\ldots,M\}$. These labels over
all levels are exactly the standard basis of
$$
                  \bigwedge^p {\rm Sym}^{M}(\mathbb C^2).
$$
A spin $M/2$ raises $x$ to $x+1$ with coefficient
$\sqrt{(x+1)(M-x)}$. In the exterior power a collision vanishes.
An allowed move does not exchange any particles. Here $x+1=p+c$,
so (2) is precisely the raising operator. The weight is
$\sum_i(x_i-M/2)=k-N/2$.

To see why this spin transform implements **the correct physical
copies**, decompose $\mathcal V$ abstractly into real Young
carriers with multiplicities. By Pieri only $\tau_j$ with
$j\le\min(k,N-k)$ have $H_k$-invariants, each a single line in
the Young factor. Let $u_{j,k}$ denote its positive unit vector,
with the first $k$ entries in row one and a positive horizontal
strip on the remaining positions. The overlap of two consecutive
such vectors is
$$
  a_{j,k}=\langle u_{j,k+1},u_{j,k}\rangle
       =\sqrt{\frac{(k+1-j)(N-k-j)}{(k+1)(N-k)}} .             \tag{3}
$$
Use zero for a missing next line. This is the normalized inclusion
matrix between consecutive subset modules, as in
[the incidence calculation](square-mask.md#6-obtaining-the-two-states-with-completely-opaque-copies).
It also follows directly from the first-box probability for the
horizontal strip. With first row contents $k,\ldots,N-j-1$ and
second row contents $-1,\ldots,j-2$, the product for choosing
$k$ first telescopes to (3) squared. All phases are positive.

In this physical decomposition the scaled overlap (2) is thus
$\sqrt{(k+1-j)(N-k-j)}$ times the **identity on copies**. This
is spin $J=N/2-j$ at magnetic weight $m=k-N/2$. Consequently any
spin intertwiner gives one common isometry on the copies of
$\tau_j$ at every $k$. Indeed the matrices relating two such
choices commute with raising and lowering. Equating their entries
on successive weights forces equality along the whole string.
In particular $g(A,A,\tau_j)$ is the difference between the
numbers of partitions in the box at sizes $j$ and $j-1$. For
$A=(4^4)$ and $j=4$ it is two. No ordered copy list is needed.

### Circuit for the spin transform

Transpose the rectangle if necessary to take $p\le r$. On the two
carriers transposition applies the sign twist twice. Explicitly,
transpose the tableaux and use the parity of their label order
relative to a fixed reading of the cells on each factor. This
changes every adjacent matrix to its negative under the basis
conversion and preserves the paired tensors. Prepare the sorted
sites antisymmetrically by a signed uniform permutation, using
sorting to erase its rank against the distinct sites. Convert each
site $x$ to the weight-$x$ normalized symmetric qubit vector on
$M$ qubits by the inverse qubit Schur transform with maximal spin.
Apply the ordinary qubit Schur transform to all $pM\le2N$ qubits.
The output spin and weight determine $j,k$. The remaining qubit
path is the common copy encoding just proved. The input has fixed
weight at a given $k$, and $k$ may be coherent. An explicit qubit
Schur convention takes an up spin to have weight $1/2$, with positive
raising on each irreducible string. Sequential addition of a
spin-$1/2$ uses one two-term rotation from the running spin and weight
per qubit, with squared coefficients $(J\pm m+1)/(2J+1)$ on the
higher spin and complementary probabilities on the lower, with
the usual orthogonal completion. This gives $\widetilde O(N)$
gates including the embedded smaller spin transforms.

## 3. Recovering the boundary with no input tag

In the $\tau_j$ carrier, for $j>0$ and $j\le k\le N-j$, write
$$
  s_{j,k}=\frac{u_{j,k}-a_{j,k}u_{j,k+1}}{b_{j,k}},\qquad
  b_{j,k}^2=1-a_{j,k}^2=\frac{j(N+1-j)}{(k+1)(N-k)}.          \tag{4}
$$
Omit the next term at the upper endpoint. Projection of $u_{j,k}$
onto the trivial first $k+1$ letters preserves invariance on the
last $N-k-1$, hence gives the term subtracted here. In Young
coordinates $s_{j,k}$ is simply the positive strip conditioned
to have entry $k+1$ in row two. It has first break from row one
at exactly that position. These vectors are orthonormal across
$k$ and span the original lines by triangular elimination.
For $j=0$ keep just the trivial vector at $k=N$.

Let $P_h$ project onto invariance under the first $h$ letters
of the diagonal action. These projectors are nested. Each vector
in (4) is in the range of $P_h$ for $h\le k$ and in its kernel
otherwise. Thus a coherent binary search reads $k$, including
the all-trivial case. It computes the last invariant prefix of
an orthogonal component. It never tries to distinguish the
nonorthogonal $v_{k,\mu}$ at different cuts.

A query for $P_h$ in the two physical carriers is particularly
simple. The prefix shapes must agree. For equal shape $\alpha$
the projector on the two prefix tableaux is the rank-one paired
state $\Phi_\alpha$, acting as identity on the suffixes. Run the
[controlled subshape preparation](../growth/tableau-characteristics.md)
backwards, copy the zero-work test, and restore the preparation.
A valid tableau split into prefix and suffix can be represented
by its shape and two row lists. Reversible ranks and sorted joins
perform the split with padded arrays. Each query costs
$\widetilde O(N)$ for the public box, including superpositions
of $h$. Binary search records are deterministic given the answer
and can be uncomputed. For $k=N$ the physical state is just
$\Phi_A$ and can be removed directly.

For $k<N$ the remaining physical state lies in the adjacent-edge
space of (1), since each vector (4) comes from the two consecutive
cuts. Read both shapes and remove the paired prefix and paired
suffix by inverse preparation, leaving the compact edge records.
The suffix beyond $k+1$ rotates to $\nu^c$ on reversing label
order. The middle cell is determined by the edge. No tests on
these preparations occur inside the amplification in §4.

## 4. The polar operation fits the gate budget

On compact records form the contraction
$$
      K_k=E_k^\dagger(I-B_k B_k^\dagger).
$$
In the physical line coordinates it maps each normalized difference
$s_{j,k}$ to $b_{j,k}$ times the compact input for $u_{j,k}$, with
the copy unchanged. This follows from (3) and (4) or by applying
$K_kK_k^\dagger=I-E_k^\dagger B_k B_k^\dagger E_k$. Its entire
nonzero spectrum of singular values is bounded below by $1/\sqrt N$,
since $j(N+1-j)\ge N$ and $(k+1)(N-k)\le N^2$. The trivial
string is in the zero sector. The promised edge state is in the
right support of $K_k$.

Keep the zero and nonzero sectors distinct by using
[positive singular vector transformation, Theorem 26](https://arxiv.org/pdf/1806.01838#page=27)
at cutoff $1/\sqrt N$ with squared compressed tolerance for
clean error. This takes $O(\sqrt N\log(2/\epsilon))$ calls. The
projector complementary to $B_k$ is a flag test after inverse
$B_k$ preparation followed by restoration. The $E_k^\dagger$
block tests for zero work after its inverse preparation. Copying
these two flags into separate ancillas implements the product
block and gives its adjoint by reversal.

Each call costs $\widetilde O(p)$, **including** computation of
the branching weights. A shape has $p$ padded row lengths in
either orientation used in (1). At sites $x_i$ the down weights
are
$$
          \frac{x_i}{|\mu|}\prod_{\ell\ne i}
              \frac{x_i-1-x_\ell}{x_i-x_\ell}.
$$
Mask blocked moves and zero sites exactly. For the rest the two
sums of log distances with self terms omitted cost
$\widetilde O(p)$ by the [dyadic log-potential construction](../compiler/exterior-resources.md#3-integer-moments-for-the-residue-masses).
Concretely, group pairs at the coarsest dyadic scale with box
separation at least two. Each box has a constant number of
interacting boxes at each scale. Taylor expansion about their
centers has ratio at most $1/2$ and logarithmically many terms
suffice including the sum over $p$ sources. Moment sums and
distribution of their values to target sites use sorting, with
unit distances and coincidences handled directly. The self term
at a shifted target has distance one and contributes zero.
Exponentiation to relative precision, a tree of probability
sums and binary conditional rotations prepare a positive corner
choice. Its index is recovered from the pair of shapes. These
are ordinary full scans of $p$ records per circuit, with no indexed
memory assumption. At a fixed tree depth each angle can be
controlled by an active path flag propagated down the tree.
Computing both shapes and clearing redundant labels also fits
$\widetilde O(p)$. Hence the polar stage costs
$\widetilde O(p\sqrt N)\subseteq\widetilde O(N)$.

Finally apply the spin circuit of §2. From $j,k$ restore the
explicit Young vector $s_{j,k}$ by fixing the first $k+1$ rows
of the word to $1^k2$ and preparing the remaining positive
horizontal strip. Its first-cell probabilities are the
[telescoping products](../induction/batched-induction.md#2-a-signed-strip-of-arbitrary-size)
on at most two intervals of contents. Compute each product by
its endpoints, then advance one endpoint per chosen cell, in
$\widetilde O(N)$ gates overall. The output word gives back $k$
at its first break, allowing the old weight, search label and
temporary records to clear. The sole retained spectator is the
common spin copy state, besides the usual shape and Young index.
Thus on $\mathcal B$ this is the restriction of an actual
one-sided Kronecker isometry. The inverse is valid on its image.

All positive preparations, reversible arithmetic and synthesized
rotations can take inverse-polynomial shares of the target error
in the padded circuit length. The prefix projector calls use
unitaries close on the prepared line, which suffices for norm
closeness of their rank-one projections on the whole prefix
space. Tests for zero include every preparation ancilla. For the
compact polar stage replace approximate orthogonal input columns
by the ideal frames using a near-identity rotation of their ranges,
as in [the rectangular reduction](rectangular-kronecker.md#3-why-the-truncation-introduces-no-fourier-bias).
A hybrid over all physical calls then bounds leakage as well as
output error. Only polylogarithmic factors in $N/\epsilon$ are
suppressed.

The [finite model](../../../experiments/kronecker_spin.py) and
[tests](../../../tests/test_kronecker_spin.py) check the ladders and
edge polar action through a $5$-square, with repeated copies.
They compare all matrix elements on the untagged span for selected
permutations through a $3$-square, using the physical Young matrices
on both factors and separately constructed output lines. These
checks do not compile the whole circuit or extend its domain.
